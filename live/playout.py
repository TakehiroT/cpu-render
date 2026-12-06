"""単一クロック(30.000fps / 48kHz / 1コマ=1600サンプル対投入)のライブ送出プレイアウト。

- 映像(yuv420p)と音声(s16le 48kHz stereo)を別スレッドの2パイプで常駐 FFmpeg 1本(h264_videotoolbox)へ投入しデッドロックを防ぐ。
- 曲(.mov/.mp4)・固定アウトロ(.mov)・動的MC(.mov)をすべて同一の「中間ファイル→デコード→対投入」経路で連結する。
"""

import errno
import os
import queue
import subprocess
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path

from mc_ir import FPS, SAMPLE_RATE, SAMPLES_PER_FRAME


@lru_cache(maxsize=1)
def _has_videotoolbox():
    """実機 Apple Silicon 等で h264_videotoolbox が動作するか1コマ実測で確認する（仮想CI環境では libx264 へフォールバック）。"""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=0.05",
            "-frames:v",
            "1",
            "-c:v",
            "h264_videotoolbox",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def _video_encoder_args(bitrate, *, gop=30):
    if _has_videotoolbox():
        return ["-c:v", "h264_videotoolbox", "-b:v", str(bitrate), "-g", str(gop), "-bf", "0"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-b:v", str(bitrate), "-g", str(gop), "-bf", "0"]


def render_scene_to_mov(scene, audio_wav, out_mov, *, bitrate="18M"):
    """常駐 Scene から MC 中間ファイル(.mov: h264_videotoolbox + PCM 48kHz)を書き出す。"""
    out_mov = Path(out_mov)
    out_mov.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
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
        f"{scene.w}x{scene.h}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-i",
        str(audio_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        *_video_encoder_args(bitrate, gop=30),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "pcm_s16le",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "2",
        "-shortest",
        str(out_mov),
    ]
    write_q = queue.Queue(maxsize=4)
    err = []
    cancel = threading.Event()

    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        def writer():
            try:
                while not cancel.is_set():
                    try:
                        item = write_q.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if item is None:
                        return
                    ff.stdin.write(memoryview(item).cast("B"))
            except Exception as exc:
                if not cancel.is_set():
                    err.append(exc)

        wt = threading.Thread(target=writer, daemon=True)
        wt.start()

        def put_checked(item):
            while True:
                if err:
                    raise err[0]
                if ff.poll() is not None:
                    raise RuntimeError(f"FFmpegが途中で終了しました (rc={ff.returncode}): {out_mov}")
                try:
                    write_q.put(item, timeout=0.2)
                    return
                except queue.Full:
                    continue

        try:
            scene.prepare_parallel()
            for f in range(scene.frames):
                put_checked(scene.frame(f))
            put_checked(None)
            wt.join()
        except Exception:
            cancel.set()
            if ff.poll() is None:
                ff.terminate()
            raise
        finally:
            cancel.set()
            try:
                ff.stdin.close()
            except Exception:
                pass
            wt.join(timeout=2.0)
        if err:
            raise err[0]
        if ff.wait():
            raise RuntimeError(f"MC中間ファイルの書き出しに失敗しました: {out_mov}")
    return out_mov


def _decode_segment_pairs(mov_path, width, height):
    """中間ファイルから (yuv420p_frame_bytes, pcm_1600_stereo_bytes) の厳密ペアを順に生成する。"""
    frame_bytes = width * height * 3 // 2
    audio_bytes = SAMPLES_PER_FRAME * 2 * 2  # 1600 samples * 2ch * 2bytes(s16le)

    v_cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(mov_path),
        "-an", "-vf", f"scale={width}:{height},fps={FPS}",
        "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1",
    ]
    a_cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(mov_path),
        "-vn", "-ac", "2", "-ar", str(SAMPLE_RATE),
        "-f", "s16le", "pipe:1",
    ]
    with (
        subprocess.Popen(v_cmd, stdout=subprocess.PIPE) as vp,
        subprocess.Popen(a_cmd, stdout=subprocess.PIPE) as ap,
    ):
        ap_terminated = False
        ap_eof = False
        try:
            while True:
                v_chunk = _read_exact(vp.stdout, frame_bytes)
                if not v_chunk:
                    break
                a_chunk = _read_exact(ap.stdout, audio_bytes)
                if len(a_chunk) < audio_bytes:
                    ap_eof = True
                    a_chunk = a_chunk + b"\x00" * (audio_bytes - len(a_chunk))
                yield v_chunk, a_chunk
        finally:
            # 映像EOF時点で音声に未読が残っている場合のみ意図的打ち切りとして終了する
            if vp.stdout:
                vp.stdout.close()
            if ap.stdout:
                ap.stdout.close()
            if not ap_eof and ap.poll() is None:
                ap_terminated = True
                ap.terminate()
            v_rc = vp.wait()
            a_rc = ap.wait()
        if v_rc != 0:
            raise RuntimeError(f"映像デコードに失敗しました (rc={v_rc}): {mov_path}")
        if a_rc != 0 and not ap_terminated:
            raise RuntimeError(f"音声デコードに失敗しました (rc={a_rc}): {mov_path}")


def _read_exact(stream, size):
    buf = bytearray()
    while len(buf) < size:
        chunk = stream.read(size - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf) if len(buf) == size else b""


def stream_segments(
    segment_paths,
    output_target,
    *,
    width=1920,
    height=1080,
    video_bitrate="6M",
    realtime_pacing=False,
    rtmp=False,
):
    """複数の中間ファイルを単一クロック(30.000fps/48kHz)で常駐FFmpeg 1本へ対投入して連結出力する。"""
    with tempfile.TemporaryDirectory(prefix="cpu_render_playout_") as tmp:
        v_fifo = Path(tmp) / "video.yuv"
        a_fifo = Path(tmp) / "audio.pcm"
        os.mkfifo(v_fifo)
        os.mkfifo(a_fifo)

        cmd = [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(FPS),
            "-i",
            str(v_fifo),
            "-f",
            "s16le",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            "-i",
            str(a_fifo),
            *_video_encoder_args(video_bitrate, gop=60),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
        ]
        if rtmp:
            cmd += ["-f", "flv", str(output_target)]
        else:
            Path(output_target).parent.mkdir(parents=True, exist_ok=True)
            cmd += ["-movflags", "+faststart", str(output_target)]

        v_q = queue.Queue(maxsize=8)
        a_q = queue.Queue(maxsize=8)
        errors = []
        cancel = threading.Event()
        ff = subprocess.Popen(cmd)

        def feed_fifo(fifo_path, q):
            fd = None
            try:
                # 読み手(FFmpeg)が接続するまで非ブロッキングで再試行し、キャンセル時は即終了
                while not cancel.is_set() and ff.poll() is None:
                    try:
                        fd = os.open(str(fifo_path), os.O_WRONLY | os.O_NONBLOCK)
                        break
                    except OSError as exc:
                        if exc.errno == errno.ENXIO:
                            time.sleep(0.02)
                            continue
                        raise
                if fd is None:
                    return
                os.set_blocking(fd, True)
                with os.fdopen(fd, "wb", buffering=0) as fp:
                    fd = None
                    while not cancel.is_set():
                        try:
                            data = q.get(timeout=0.2)
                        except queue.Empty:
                            continue
                        if data is None:
                            return
                        fp.write(data)
            except Exception as exc:
                if not cancel.is_set():
                    errors.append(exc)
            finally:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass

        vt = threading.Thread(target=feed_fifo, args=(v_fifo, v_q), daemon=True)
        at = threading.Thread(target=feed_fifo, args=(a_fifo, a_q), daemon=True)
        vt.start()
        at.start()

        total_frames = 0
        t0 = time.monotonic()
        stall_timeout = 30.0

        def put_fifo_checked(q, payload):
            wait_start = time.monotonic()
            while True:
                if errors:
                    raise errors[0]
                if ff.poll() is not None:
                    raise RuntimeError(f"常駐FFmpeg送出が途中で終了しました (rc={ff.returncode})")
                try:
                    q.put(payload, timeout=0.2)
                    return
                except queue.Full:
                    if time.monotonic() - wait_start > stall_timeout:
                        raise TimeoutError(f"常駐FFmpeg送出が {stall_timeout:.0f}秒以上停止しました")
                    continue

        try:
            for seg in segment_paths:
                for v_bytes, a_bytes in _decode_segment_pairs(seg, width, height):
                    if realtime_pacing:
                        target_t = t0 + total_frames / FPS
                        wait = target_t - time.monotonic()
                        if wait > 0:
                            time.sleep(wait)
                    put_fifo_checked(v_q, v_bytes)
                    put_fifo_checked(a_q, a_bytes)
                    total_frames += 1
        except Exception:
            cancel.set()
            if ff.poll() is None:
                ff.terminate()
            raise
        finally:
            if not cancel.is_set():
                for q in (v_q, a_q):
                    wait_s = time.monotonic()
                    while not cancel.is_set():
                        try:
                            q.put(None, timeout=0.2)
                            break
                        except queue.Full:
                            if errors or ff.poll() is not None or (time.monotonic() - wait_s) > stall_timeout:
                                cancel.set()
                                if ff.poll() is None:
                                    ff.terminate()
                                break
            join_t = 5.0 if cancel.is_set() else stall_timeout
            vt.join(timeout=join_t)
            at.join(timeout=join_t)
            if ff.poll() is None and cancel.is_set():
                ff.terminate()
            rc = ff.wait()
        if errors:
            raise errors[0]
        if rc != 0:
            raise RuntimeError(f"常駐FFmpeg送出が終了コード {rc} で失敗しました")
        return {
            "output": str(output_target),
            "total_frames": total_frames,
            "total_samples": total_frames * SAMPLES_PER_FRAME,
            "wall_seconds": round(time.monotonic() - t0, 3),
        }
