"""配信向けの映像フェード・量子化・符号化と音声完パケの接続。"""

import contextlib
import tempfile
from pathlib import Path

from scene_io import require


def configuration(project):
    return getattr(project, "doc", {}).get("mastering")


class Mastering:
    def __init__(self, scene):
        self.spec = scene.doc["mastering"]
        self.frames, self.fps = scene.frames, scene.fps
        require(self.spec.get("preset", "youtube") in ("youtube", "tiktok"), "$.mastering.preset", "youtube または tiktok を指定してください")
        allowed = {"preset", "dither", "seed", "fadeInFrames", "fadeOutFrames", "audio"}
        require(not set(self.spec) - allowed, "$.mastering", "未知のマスタリング項目です")
        self.dither = self.spec.get("dither", True)
        self.seed = self.spec.get("seed", 0)
        require(type(self.dither) is bool, "$.mastering.dither", "真偽値が必要です")
        require(type(self.seed) is int and 0 <= self.seed <= 0xffffffff, "$.mastering.seed", "32bit非負整数が必要です")
        self.fade_in = self.spec.get("fadeInFrames", 0)
        self.fade_out = self.spec.get("fadeOutFrames", 0)
        for name, value in (("fadeInFrames", self.fade_in), ("fadeOutFrames", self.fade_out)):
            require(type(value) is int and 0 <= value <= self.frames, "$.mastering." + name, "尺以内の非負整数が必要です")
        if "audio" in self.spec:
            from audio_master import validate
            validate(self.spec["audio"], self.frames / self.fps)

    def dependencies(self, frame):
        # 音声ゲイン・フェード・末尾無音は映像のキャッシュを無効化しない。
        return [{k: v for k, v in self.spec.items() if k != "audio"},
                frame if self.dither else None, self.factor(frame)]

    def factor(self, frame):
        value = 1.
        if self.fade_in:
            value = min(value, frame / max(1, self.fade_in - 1))
        if self.fade_out:
            value = min(value, (self.frames - 1 - frame) / max(1, self.fade_out - 1))
        return max(0., min(1., value))

    def apply_hdr(self, hdr, frame):
        factor = self.factor(frame)
        if factor != 1:
            hdr *= factor


def encoder_args(project, *, chunk_frames=None):
    """入力マップより後、出力パスより前に置く動画引数。無指定の既存経路は呼び出し側が保持する。"""
    if configuration(project) is None:
        return []
    gop = chunk_frames or max(1, round(float(project.fps) * 2))
    return ["-c:v", "libx264", "-crf", "17", "-preset", "fast", "-profile:v", "high",
            "-pix_fmt", "yuv420p", "-vf", "scale=in_range=full:out_range=pc:out_color_matrix=bt709,format=yuv444p12le,colorspace=ispace=bt709:iprimaries=bt709:itrc=srgb:irange=pc:space=bt709:primaries=bt709:trc=bt709:range=tv:format=yuv420p",
            "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0",
            "-movflags", "+faststart", "-fflags", "+bitexact", "-flags:v", "+bitexact+cgop"]


@contextlib.contextmanager
def audio_context(project):
    """音声マスターは一度生成して検証し、動画符号化ではAACをそのままmuxする。"""
    settings = configuration(project)
    if settings is None or "audio" not in settings:
        yield project.audio_args(), None
        return
    from audio_master import master_project
    with tempfile.TemporaryDirectory(prefix="cpu-render-audio-") as folder:
        path = Path(folder) / "master.m4a"
        report = master_project(project, path, settings["audio"])
        yield ["-i", str(path), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy",
               "-t", f"{project.frames / project.fps:.12f}"], report
