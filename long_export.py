"""閉じたGOPごとにシーンを別プロセスで書き出し、映像を再圧縮せずに結合する。"""

import contextlib
import fcntl
import hashlib
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path

from frame_cache import FrameCache, fingerprint, renderer_version
from scene import frame_digest, open_project
from scene_output import staged_outputs
from mastering import audio_context, encoder_args


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_chunk(directory, start, end):
    movie = directory / f"{start:09}.mp4"
    record = directory / f"{start:09}.json"
    try:
        data = json.loads(record.read_bytes())
        hashes = data["hashes"]
        if (
            data["start"] == start
            and data["end"] == end
            and len(hashes) == end - start
            and data["digest"] == fingerprint([start, end, hashes, data["movie"]])
            and all(isinstance(x, str) and len(x) == 64 for x in hashes)
            and digest_file(movie) == data["movie"]
        ):
            return hashes
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def encode_chunk(project, cache, directory, start, end, *, ffmpeg_threads=2):
    lock = directory / f"{start:09}.lock"
    with lock.open("a+b") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        if verified_chunk(directory, start, end) is not None:
            return True
        rate = Fraction(str(project.fps))
        movie = directory / f"{start:09}.mp4"
        meta = directory / f"{start:09}.json"
        # 失敗・SIGKILL後の不完全な断片は公開名にならない。次回の同じ区間で上書きする。
        staged = movie.with_suffix(".part.mp4")
        record = meta.with_suffix(".part.json")
        command = [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-video_size",
            f"{project.w}x{project.h}",
            "-framerate",
            str(rate),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-preset",
            "fast",
            "-threads",
            str(ffmpeg_threads),
            "-bf",
            "0",
            "-sc_threshold",
            "0",
            "-flags",
            "+cgop",
            "-g",
            str(end - start),
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            str(rate.numerator),
            str(staged),
        ]
        command[-1:-1] = encoder_args(project, chunk_frames=end-start)
        hashes = []
        write_q = queue.Queue(maxsize=4)
        write_err = []
        stop_event = threading.Event()

        with subprocess.Popen(command, stdin=subprocess.PIPE) as ff:
            def pipe_writer():
                try:
                    while True:
                        try:
                            item = write_q.get(timeout=0.05)
                        except queue.Empty:
                            if stop_event.is_set():
                                return
                            continue
                        if item is None:
                            return
                        hashes.append(hashlib.sha256(item).hexdigest())
                        ff.stdin.write(memoryview(item).cast("B"))
                except Exception as exc:
                    write_err.append(exc)
                    stop_event.set()

            def enqueue(item):
                while True:
                    if write_err:
                        raise write_err[0]
                    if not wt.is_alive():
                        raise RuntimeError("FFmpeg 書き込みスレッドが予期せず終了しました")
                    try:
                        write_q.put(item, timeout=0.05)
                        return
                    except queue.Full:
                        continue

            wt = threading.Thread(target=pipe_writer, daemon=True)
            wt.start()
            try:
                for frame in range(start, end):
                    if write_err:
                        raise write_err[0]
                    rgb = cache.fetch(frame) if cache else project.frame(frame)
                    enqueue(rgb)
                enqueue(None)
                wt.join()
            finally:
                stop_event.set()
                while wt.is_alive():
                    try:
                        write_q.get_nowait()
                    except queue.Empty:
                        pass
                    with contextlib.suppress(queue.Full):
                        write_q.put_nowait(None)
                    wt.join(timeout=0.05)
                ff.stdin.close()
            if write_err:
                raise write_err[0]
            if ff.wait():
                raise ValueError(f"区間 {start}:{end} のFFmpegエンコードに失敗しました")
        project.verify_assets()
        checksum = digest_file(staged)
        data = {
            "start": start,
            "end": end,
            "hashes": hashes,
            "movie": checksum,
            "digest": fingerprint([start, end, hashes, checksum]),
        }
        record.write_text(json.dumps(data, separators=(",", ":")))
        staged.replace(movie)
        record.replace(meta)
    return False


def worker(config_path):
    # 親のSIGKILLでも専用プロセスグループのFFmpegを残さない。
    def watch_parent():
        if not os.read(0, 1):
            os.killpg(os.getpgrp(), signal.SIGTERM)

    threading.Thread(target=watch_parent, daemon=True).start()
    config = json.loads(Path(config_path).read_bytes())
    project = open_project(
        Path(config["input"]),
        Path(config["bakes"]) if config["bakes"] else None,
        profile=config.get("profile"),
        shading=config.get("shading"),
    )
    if [project.scene_hash, project.hashes] != config["source"]:
        raise ValueError("分割開始時とワーカーで読み込んだ素材が異なります")
    store = Path(config["directory"])
    cache = (
        FrameCache(Path(config["cache"]), project, external=config["external"])
        if config["cache"]
        else contextlib.nullcontext(None)
    )
    ff_threads = int(config.get("ffmpeg_threads", 2))
    with cache as db:
        for start, end in config["ranges"]:
            reused = encode_chunk(project, db, store, start, end, ffmpeg_threads=ff_threads)
            print(
                json.dumps({"start": start, "end": end, "reused": reused}), flush=True
            )


def process_rss():
    # Darwin/Linux共にpsのRSSはKiB。FFmpegと全ワーカーを含む現在値の和を測る。
    listing = subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss="], text=True)
    children = {}
    rss = {}
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) == 3:
            pid, parent, kib = map(int, fields)
            children.setdefault(parent, []).append(pid)
            rss[pid] = kib
    pending = [os.getpid()]
    total = 0
    while pending:
        node = pending.pop()
        total += rss.get(node, 0)
        pending.extend(children.get(node, ()))
    return total * 1024


class Progress:
    def __init__(self, frames, mib, output):
        self.start = time.monotonic()
        self.frames = frames
        self.maximum = mib * 1024**2 if mib else None
        self.output = output
        self.done = self.reused = self.peak = 0
        self.last = 0.0

    def sample(self, *, force=False):
        now = time.monotonic()
        interval = 0.12 if (self.maximum or self.output) else 1.0
        if not force and now - self.last < interval:
            return
        current = process_rss()
        self.peak = max(self.peak, current)
        self.last = now
        if self.maximum and current > self.maximum:
            raise MemoryError(
                f"子プロセスを含む実測RSS {current // 2**20} MiB が予算 {self.maximum // 2**20} MiB を超えました"
            )

    def report(self):
        if self.output:
            elapsed = time.monotonic() - self.start
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "frames": self.frames,
                        "completed": self.done,
                        "percent": 100 * self.done / self.frames,
                        "elapsedSeconds": round(elapsed, 3),
                        "etaSeconds": round(
                            elapsed * (self.frames - self.done) / self.done, 3
                        )
                        if self.done
                        else None,
                        "peakRssBytes": self.peak,
                        "reusedFrames": self.reused,
                    }
                ),
                file=sys.stderr,
                flush=True,
            )


def stop_group(proc):
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def run_workers(config, ranges, workers, progress, scratch):
    events = queue.Queue()

    def read(pipe):
        try:
            for line in pipe:
                events.put(json.loads(line))
        except (OSError, ValueError) as exc:
            events.put(exc)
        finally:
            events.put(None)

    processes = []
    readers = []
    env = os.environ.copy()
    # 多ワーカー時に各プロセスが GCD 全コアを起動すると L2/SLC 競合で減速するため、
    # 6プロセス以上ではワーカー内をシリアル化してプロセス間並列に振り切る。
    if workers >= 6 and "CPU_RENDER_SERIAL" not in env:
        env["CPU_RENDER_SERIAL"] = "1"
    try:
        for n in range(min(workers, len(ranges))):
            path = scratch / f"worker-{n}.json"
            path.write_text(json.dumps(config | {"ranges": ranges[n::workers]}))
            proc = subprocess.Popen(
                [sys.executable, __file__, str(path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                env=env,
                start_new_session=True,
            )
            processes.append(proc)
            thread = threading.Thread(target=read, args=(proc.stdout,), daemon=True)
            thread.start()
            readers.append(thread)
        active = len(processes)
        while active:
            progress.sample()
            try:
                event = events.get(timeout=0.15)
            except queue.Empty:
                continue
            if event is None:
                active -= 1
                if any(p.poll() not in (None, 0) for p in processes):
                    raise ValueError("分割レンダーのワーカーが異常終了しました")
            elif isinstance(event, Exception):
                raise event
            else:
                count = event["end"] - event["start"]
                progress.done += count
                progress.reused += count if event["reused"] else 0
                progress.report()
        for proc in processes:
            if proc.wait():
                raise ValueError("分割レンダーのワーカーが異常終了しました")
    finally:
        for proc in processes:
            stop_group(proc)
            proc.stdin.close()
        for reader in readers:
            reader.join()
        for proc in processes:
            proc.stdout.close()


def run(args):
    for opt, val in (
        ("workers", args.workers),
        ("chunk-frames", args.chunk_frames),
        ("memory-mib", args.memory_mib),
    ):
        if val is not None and val <= 0:
            raise ValueError(f"--{opt} は正の整数で指定してください")
    if args.external_blobs and not args.cache:
        raise ValueError("--external-blobs には --cache が必要です")
    if args.out.suffix.lower() != ".mp4":
        raise ValueError("動画には.mp4の出力先が必要です")
    if args.workers is not None:
        workers = args.workers
    elif args.memory_mib is None and (os.cpu_count() or 1) >= 8:
        # マルチコアCPUでは2ワーカー構成がPython/同期バリア中の空きコアを埋め、かつGCD競合を避けられる。
        workers = 2
    else:
        workers = 1
    if workers > 64:
        raise ValueError("ワーカー数は64以下で指定してください")
    profile = getattr(args, "profile", None)
    shading = getattr(args, "shading", None)
    project = open_project(args.input, args.bakes, profile=profile, shading=shading)
    destinations = [args.out] + ([args.manifest] if args.manifest else [])
    io_paths = destinations + ([args.cache] if args.cache else [])
    protected = {
        project.path,
        *[(project.path.parent / n).resolve() for n in project.hashes],
    }
    resolved = {p.resolve() for p in io_paths}
    if len(resolved) != len(io_paths) or protected & resolved:
        raise ValueError("入力・キャッシュ・動画・マニフェストには別々のパスが必要です")
    chunk = args.chunk_frames or 120
    progress = Progress(project.frames, args.memory_mib, args.progress)
    progress.sample(force=True)
    progress.report()
    identity = [project.scene_hash, project.hashes]
    ffmpeg = subprocess.check_output(["ffmpeg", "-version"]).splitlines()[0].decode()
    sig_parts = [identity, renderer_version(), ffmpeg, chunk, profile]
    if shading is not None:
        sig_parts.append(shading)
    signature = fingerprint(sig_parts)
    store = (
        args.chunk_dir or (args.out.parent / ".cpu-render" / "exports")
    ).resolve() / signature
    store.mkdir(parents=True, exist_ok=True)
    ranges = [
        (i, min(i + chunk, project.frames)) for i in range(0, project.frames, chunk)
    ]
    active_workers = min(workers, len(ranges))
    ff_threads = min(4, max(2, (os.cpu_count() or 4) // max(1, active_workers)))
    config = {
        "source": identity,
        "profile": profile,
        "shading": shading,
        "input": str(project.path),
        "directory": str(store),
        "bakes": str(args.bakes.resolve()) if args.bakes else None,
        "external": args.external_blobs,
        "cache": str(args.cache.resolve()) if args.cache else None,
        "ffmpeg_threads": ff_threads,
    }
    started = time.monotonic()
    with audio_context(project) as (audio_args, audio_report), tempfile.TemporaryDirectory() as tmp, staged_outputs(destinations) as staged:
        scratch = Path(tmp)
        run_workers(config, ranges, workers, progress, scratch)
        hashes = []
        listing = []
        rate = Fraction(str(project.fps))
        for start, end in ranges:
            progress.sample()
            part = verified_chunk(store, start, end)
            if part is None:
                raise ValueError(f"保存済み区間の照合に失敗しました: {start}:{end}")
            hashes.extend(part)
            # concatの時刻精度はマイクロ秒。境界を丸めてから差を取り、長尺の累積誤差を防ぐ。
            micros = round(end * 1_000_000 / rate) - round(start * 1_000_000 / rate)
            listing.extend([f"file '{start:09}.mp4'", f"duration {micros / 1e6:.6f}"])
        with tempfile.NamedTemporaryFile(
            mode="w", dir=store, suffix=".ffconcat"
        ) as playlist:
            playlist.write("\n".join(listing) + "\n")
            playlist.flush()
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                playlist.name,
                *audio_args,
                "-c:v",
                "copy",
                "-video_track_timescale",
                str(rate.numerator),
                "-movflags",
                "+faststart",
                str(staged[0]),
            ]
            with subprocess.Popen(cmd, start_new_session=True) as mux:
                try:
                    while mux.poll() is None:
                        progress.sample()
                        time.sleep(0.1)
                    if mux.returncode:
                        raise ValueError("GOP結合と音声の書き出しに失敗しました")
                finally:
                    stop_group(mux)
        project.verify_assets()
        progress.sample(force=True)
        report = {
            "ok": True,
            "fps": project.fps,
            "frames": project.frames,
            "resolution": [project.w, project.h],
            "shots": project.shots,
            "frames_sha256": frame_digest(hashes),
            "peakRssBytes": progress.peak,
            "reusedFrames": progress.reused,
            "elapsedSeconds": time.monotonic() - started,
        }
        if audio_report is not None:
            report["audioMaster"] = audio_report
        if args.manifest:
            info = report | {
                "scene_sha256": project.scene_hash,
                "assets": project.hashes,
                "rgb_sha256": hashes,
                "mp4_sha256": digest_file(staged[0]),
            }
            staged[1].write_text(json.dumps(info, ensure_ascii=False) + "\n")
    progress.report()
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    worker(sys.argv[1])
