"""履歴を持たないサブフレームHDR蓄積と、高周波輝度の時間品質測定。"""
import argparse
import json
import math
import sys
import subprocess
from pathlib import Path

import numpy as np

from scene_io import require


class CapturePost:
    """ラスタライザのリニアHDRと深度を量子化せず受け取る。"""
    def __init__(self, post):
        self.karis = post.karis
        self.needs_depth = post.needs_depth
        self.hdr = self.depth = self.mvp = None

    def apply(self, lib, hdr, rgb, frame, depth=None, mvp=None):
        self.hdr, self.depth, self.mvp = hdr, depth, mvp


def boundaries_for(scene):
    boundaries = {scene.frames,*(s["start"] for s in scene.shots)}
    for clips in scene.clips.values():
        for spec,_ in clips:
            boundaries.update((spec["start"],spec["end"]))
    for choreo in scene.choreos.values():
        boundaries.update(choreo.resets)
    for spring in scene.springs.values():
        boundaries.update(spring.resets)
    return sorted(boundaries)


class MotionBlur:
    def __init__(self, scene):
        spec = scene.doc["motionBlur"]
        spec = {} if spec is True else spec
        require(isinstance(spec, dict) and not set(spec)-{"samples","shutter"}, "$.motionBlur", "samples と shutter を指定してください")
        self.samples = spec.get("samples",8)
        self.shutter = spec.get("shutter",.5)
        require(type(self.samples) is int and self.samples in (2,4,8,16), "$.motionBlur.samples", "2・4・8・16のいずれかです")
        require(type(self.shutter) in (int,float) and math.isfinite(self.shutter) and 0<=self.shutter<=1, "$.motionBlur.shutter", "0〜1フレームの有限値が必要です")
        self.scene = scene
        self.boundaries = boundaries_for(scene)

    def times(self, frame):
        # 右側の姿勢が別カットに属するときは、カット直前の姿勢を保持する。
        boundary = next(x for x in self.boundaries if x > frame)
        stop = boundary-1
        return [float(min(frame+(i+.5)*self.shutter/self.samples, stop)) for i in range(self.samples)]

    def dependencies(self, frame):
        from frame_cache import FrameKeys
        keys = FrameKeys(self.scene,"subframe")
        return [self.samples,self.shutter,[[t,keys.components(t)] for t in self.times(frame)]]

    def render(self, frame, finishing=None):
        from post import PostStack
        from render import get_lib
        from scene_draw import draw_scene
        scene = self.scene
        require(type(frame) is int and 0<=frame<scene.frames, "$.frame", "整数の出力フレーム番号が必要です")
        post = scene.post_at(frame) or PostStack([],scene)
        if finishing is not None:
            post = post.for_master(*finishing)
        capture = CapturePost(post)
        accumulated = np.zeros((scene.h,scene.w,3),np.float32)
        visible = set()
        depth = mvp = None
        sample_times = self.times(frame)
        acc_mattes = None
        for index,time in enumerate(sample_times):
            cam_state = {}
            shot_index,shot,light,background,batches,projection,subjects = scene.frame_geometry(time, out_camera_state=cam_state)
            cam_eval = cam_state.get("camera")
            eye_override = cam_state.get("eye")
            sample_m = {} if scene.aov_mattes_spec else None
            env, strength = scene._get_environment(time, batches, light)
            caps, ao = scene._resolve_capsule_ao()
            tier = "draft" if (scene.profile and scene.profile.get("name") == "draft") or (scene.samples == 1 and scene.h <= 540) else "scene"
            _,seen = draw_scene(batches,projection,scene.w,scene.h,scene.samples,background,light,subjects,
                                post=capture,frame=time,
                                environment=env, environment_strength=strength,
                                ao_capsules=caps, ao_strength=ao, gtao=scene.gtao_spec, tier=tier,
                                pixel_shading=scene.pixel_shading,
                                aov_mattes_spec=scene.aov_mattes_spec,
                                out_mattes=sample_m,
                                volume_v3=scene._resolve_volume_v3(time, cam_eval, eye_override=eye_override))
            accumulated += capture.hdr
            visible.update(seen)
            if sample_m:
                if acc_mattes is None:
                    acc_mattes = {k: v.astype(np.float32, copy=True) for k, v in sample_m.items()}
                else:
                    for k, v in sample_m.items():
                        acc_mattes[k] += v
            if index == self.samples//2:
                depth,mvp = capture.depth,projection
        accumulated *= np.float32(1/self.samples)
        if acc_mattes is not None:
            inv_s = np.float32(1.0 / self.samples)
            for k in acc_mattes:
                acc_mattes[k] *= inv_s
        if post.needs_depth:
            central = scene.post_at(sample_times[self.samples//2])
            stages = [stage | {"_focusPoint": central.stages[i]["_focusPoint"]}
                      if stage["op"] == "dof" and "_focusPoint" in central.stages[i]
                      else stage for i, stage in enumerate(post.stages)]
            post = post.with_stages(stages)
        rgb = np.empty(accumulated.shape,np.uint8)
        if acc_mattes is not None:
            post.apply(get_lib(),accumulated,rgb,frame,depth,mvp,aov_mattes=acc_mattes)
        else:
            post.apply(get_lib(),accumulated,rgb,frame,depth,mvp)
        for node in reversed(scene.order):
            if node in visible and "parent" in scene.nodes[node]:
                visible.add(scene.nodes[node]["parent"])
        missing = set(shot.get("subjects",()))-visible
        require(not missing,f"$.shots[{shot_index}].subjects@{frame}",f"画面に見えない被写体: {sorted(missing)}")
        return rgb


class FlickerMeter:
    """空間ハイパス輝度の2階時間差分をRMSで測り、宣言したカットで履歴を切る。"""
    def __init__(self, threshold=.08):
        require(math.isfinite(threshold) and threshold>0,"$.threshold","正の閾値が必要です")
        self.threshold = threshold
        self.previous = self.difference = None
        self.maximum = 0.
        self.flagged = []
        self.frames = 0

    def update(self, rgb, frame, *, cut=False):
        rgb = np.asarray(rgb,dtype=np.float32)
        require(rgb.ndim==3 and rgb.shape[2]==3,"$.frame","RGB画像が必要です")
        luminance = rgb @ np.array([.2126,.7152,.0722],np.float32) / 255
        padded = np.pad(luminance,1,mode="edge")
        mean = sum(padded[y:y+luminance.shape[0],x:x+luminance.shape[1]] for y in range(3) for x in range(3))/9
        high = luminance-mean
        if cut:
            self.previous = self.difference = None
        score = None
        if self.previous is not None:
            require(high.shape == self.previous.shape,"$.frame","動画内の解像度が変わっています")
            difference = high-self.previous
            if self.difference is not None:
                residual = difference-self.difference
                score = float(np.sqrt(np.mean(residual*residual)))
                self.maximum = max(self.maximum,score)
                if score > self.threshold:
                    self.flagged.append(frame)
            self.difference = difference
        self.previous = high
        self.frames += 1
        return score

    def report(self):
        return {"frames":self.frames,"maxEdgeResidual":self.maximum,"threshold":self.threshold,"flaggedFrames":self.flagged,"ok":not self.flagged}


def flicker_report(path, *, cuts=(), threshold=.08):
    from review import Input
    source = Input(Path(path))
    meter = FlickerMeter(threshold)
    size = source.w*source.h*4*2
    with source.decode() as stream:
        for frame in range(source.frames):
            parts=[]
            remaining=size
            while remaining:
                block=stream.read(remaining)
                require(bool(block),"$.input","動画の途中で画素が途切れました")
                parts.append(block)
                remaining-=len(block)
            rgba=np.frombuffer(b"".join(parts),"<u2").reshape(source.h,source.w,4)
            meter.update(rgba[:,:,:3].astype(np.float32)/257,frame,cut=frame in cuts)
    return meter.report()


def configure_parser(parser):
    parser.add_argument("input",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--threshold",type=float,default=.08)
    parser.add_argument("--cut",type=int,action="append",default=[])


def run(args):
    from scene_output import staged_outputs
    report = flicker_report(args.input,cuts=args.cut,threshold=args.threshold)
    if args.out:
        require(args.out.resolve()!=args.input.resolve(),"$.out","入力と出力には異なるパスが必要です")
        with staged_outputs([args.out]) as paths:
            paths[0].write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False))
    return 0 if report["ok"] else 3


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    return run(parser.parse_args(argv))


if __name__=="__main__":
    try:
        sys.exit(main())
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as exc:
        print(json.dumps({"ok":False,"error":str(exc)},ensure_ascii=False),file=sys.stderr)
        sys.exit(2)
