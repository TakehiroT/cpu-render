#!/usr/bin/env python3
"""cpu-render 統合CLI。既存の描画・検査・レビューツールを1つの入口から呼び出す。"""

import argparse
import fcntl
import json
import os
import shutil
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

CLI_VERSION = "1.0.0"

NATIVE_LIB = REPO_DIR / "libraster.so"
NATIVE_SOURCES = (
    REPO_DIR / "raster.cpp",
    REPO_DIR / "volume.hpp",
    REPO_DIR / "volume_v3.hpp",
    REPO_DIR / "skin.hpp",
    REPO_DIR / "cloth_xpbd.hpp",
    REPO_DIR / "meshopt_decode.hpp",
    REPO_DIR / "mtoon.hpp",
    REPO_DIR / "v4.hpp",
    REPO_DIR / "v4_types.hpp",
    REPO_DIR / "v4_post.hpp",
    REPO_DIR / "face_look.hpp",
    REPO_DIR / "tangent.hpp",
    REPO_DIR / "third_party/mikktspace/mikktspace.c",
    REPO_DIR / "third_party/mikktspace/mikktspace.h",
    REPO_DIR / "spring_bone.hpp",
    REPO_DIR / "tiled_raster.hpp",
    REPO_DIR / "lighting.hpp",
    REPO_DIR / "pbr.hpp",
    REPO_DIR / "reflection.hpp",
    REPO_DIR / "fast_png.hpp",
    REPO_DIR / "audit_video.hpp",
    REPO_DIR / "parallel.hpp",
    REPO_DIR / "post.hpp",
    REPO_DIR / "dof.hpp",
    REPO_DIR / "srgb_encode.hpp",
    REPO_DIR / "grading.hpp",
    REPO_DIR / "blue_noise.hpp",
    REPO_DIR / "Makefile",
)

SUPPORTED_FEATURES = frozenset(
    {
        "vrm",
        "glb",
        "bvh",
        "morph_targets",
        "skinning",
        "mtoon_basic",
        "mtoon_1_0",
        "v4", "toon_gi", "probe_blending", "lightmap", "temporal_aa", "anisotropic_filtering",
        "face_normals", "eye_catchlight", "hair_shadow",
        "unlit",
        "diffuse",
        "opaque",
        "alpha_mask",
        "alpha_blend",
        "directional_shadow",
        "fixed_shadow_bounds",
        "homogeneous_fog",
        "light_shafts",
        "light_shaft_shadows",
        "point_light",
        "spot_light",
        "tube_light",
        "spot_shadow",
        "planar_reflection",
        "multi_camera",
        "sequence",
        "audio_mix",
        "h264_mp4",
        "fast_png",
        "hdr_post",
        "bloom",
        "hdr_flare",
        "auto_rim",
        "color_grading",
        "lut_3d",
        "sqlite_frame_cache",
        "chunked_export",
        "auto_camera",
        "spring_bone_bake", "spring_body_colliders",
        "vrm_expressions",
        "look_at",
        "auto_blink",
        "timeline",
        "dof",
        "pbr_specular",
        "ibl",
        "camera_rail",
        "mipmap",
        "lipsync",
        "performance_ir",
        "live_replay_log",
        "replay_highlights",
        "aesthetic_critic",
        "thousand_take_director",
        "parallel_director",
        "two_stage_director",
        "auto_director",
        "aov_sequence",
        "motion_vector_aov",
        "aov_warp",
        "compositing_bridge",
        "song_structure_ir",
        "stage_choreography",
        "pse_audit",
        "preview", "studio", "studio_edit", "aov", "pixel_inspect", "contact_sheet", "cache_diagnostics",
        "quality_review", "look_presets",
        "choreography", "bone_mask", "foot_lock", "text_overlays", "kinetic_lyrics",
        "video_mastering", "audio_mastering", "output_profiles", "master_check",
        "procedural_motion", "pose_library", "score", "authored_choreography", "video_phrase", "motion_blur", "flicker_check",
        "led_screen", "led_bounce", "particles", "contact_shadow", "take_tournament", "vlm_take_advice",
        "formation", "actor_gaze", "audience_instancing",
    }
)


class CLIArgumentParser(argparse.ArgumentParser):
    """引数エラーを機械可読JSONでstderrへ出し、終了コード2で止める。"""

    def error(self, message):
        print(
            json.dumps({"ok": False, "path": "$", "error": message}, ensure_ascii=False),
            file=sys.stderr,
        )
        self.exit(2)


def _needs_native_build():
    if not NATIVE_LIB.exists():
        return True
    lib_mtime = NATIVE_LIB.stat().st_mtime
    return any(src.exists() and src.stat().st_mtime > lib_mtime for src in NATIVE_SOURCES)


def ensure_native_lib(*, no_build=False, force=False):
    if not force and not _needs_native_build():
        return False
    if no_build:
        if not NATIVE_LIB.exists():
            raise RuntimeError(
                "libraster.so が未ビルドです（make を実行するか --no-build を外してください）"
            )
        return False
    lock_path = REPO_DIR / ".build.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            if not force and not _needs_native_build():
                return False
            proc = subprocess.run(
                ["make", "-C", str(REPO_DIR), "libraster.so"],
                stdout=sys.stderr,
                stderr=sys.stderr,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError("libraster.so のビルドに失敗しました")
            return True
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def emit_unsupported(unsupported, *, reason=None):
    payload = {
        "ok": False,
        "code": "unsupported_engine_feature",
        "unsupported": list(unsupported),
        "recommended_engine": "blender",
        "recommended_skill": "/blender-fast-video-render",
    }
    if reason:
        payload["reason"] = reason
    print(json.dumps(payload, ensure_ascii=False))
    sys.exit(4)


def parse_required_features(raw_values):
    features = []
    for item in raw_values:
        for token in item.split(","):
            name = token.strip().lower()
            if name:
                features.append(name)
    return features


def detect_input_kind(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".blend":
        return "blend"
    if suffix in (".vrm", ".glb"):
        return "model"
    if suffix == ".bvh":
        return "bvh"
    if suffix == ".json":
        if not path.exists():
            raise FileNotFoundError(f"ファイルが見つかりません: {path}")
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSONの構文が不正です: {exc}") from exc
        if not isinstance(doc, dict):
            raise ValueError("入力JSONのトップレベルはオブジェクトにしてください")
        if "sequence" in doc:
            return "sequence"
        if "nodes" in doc or "cameras" in doc:
            return "scene"
        if {"source_start_frame", "assets", "camera"} <= doc.keys():
            return "take"
        raise ValueError(
            "入力JSONの種別（scene / sequence / take）を判別できません"
        )
    raise ValueError(f"未対応の入力ファイル形式です: {path}")


def reject_flags(args, pairs, context_label):
    bad = [
        flag
        for flag, attr in pairs
        if getattr(args, attr, None) is not None and getattr(args, attr) is not False
    ]
    if bad:
        raise ValueError(
            f"{context_label}では使用できないオプションです: {', '.join(bad)}"
        )


def bakes_argv(args):
    return [] if args.bakes is None else ["--bakes", str(args.bakes)]


def invoke_module_main(module, argv):
    prev = sys.argv
    sys.argv = argv
    try:
        rc = module.main()
        if isinstance(rc, int) and rc != 0:
            sys.exit(rc)
    finally:
        sys.argv = prev


def _ffmpeg_has_libx264(ffmpeg_bin):
    if not ffmpeg_bin:
        return False
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and "libx264" in proc.stdout


def cmd_doctor(args):
    built = False
    if args.build and not args.no_build:
        built = ensure_native_lib(no_build=False, force=False)
    needs_build = _needs_native_build()
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    has_x264 = _ffmpeg_has_libx264(ffmpeg_bin)
    claude_bin = shutil.which("claude")
    deps = {}
    for mod in ("numpy", "PIL", "jsonschema", "aiohttp"):
        try:
            __import__(mod)
            deps[mod] = True
        except ImportError:
            deps[mod] = False
    from frame_cache import renderer_version

    cli_target = (REPO_DIR / "cli.py").resolve()
    which_bin = shutil.which("cpu-render")
    default_symlink = Path.home() / ".local" / "bin" / "cpu-render"
    if which_bin is not None:
        cmd_path = Path(which_bin)
        installed = cmd_path.resolve() == cli_target
        on_path = True
    else:
        cmd_path = default_symlink
        installed = default_symlink.exists() and default_symlink.resolve() == cli_target
        on_path = False
    ok = (
        all(deps.values())
        and bool(ffmpeg_bin)
        and bool(ffprobe_bin)
        and has_x264
        and (NATIVE_LIB.exists() and not needs_build)
    )
    report = {
        "ok": ok,
        "cli_version": CLI_VERSION,
        "repo": str(REPO_DIR),
        "python": sys.executable,
        "native_lib": {
            "path": str(NATIVE_LIB),
            "exists": NATIVE_LIB.exists(),
            "needs_build": needs_build,
            "built_now": built,
            "renderer_version": renderer_version() if NATIVE_LIB.exists() else None,
        },
        "tools": {
            "ffmpeg": ffmpeg_bin,
            "libx264": has_x264,
            "ffprobe": ffprobe_bin,
            "claude": claude_bin,
        },
        "python_packages": deps,
        "global_command": {
            "path": str(cmd_path),
            "installed": installed,
            "on_path": on_path,
        },
        "supported_features": sorted(SUPPORTED_FEATURES),
    }
    print(json.dumps(report, ensure_ascii=False))
    if not ok:
        sys.exit(2)


def cmd_preview(args):
    ensure_native_lib(no_build=args.no_build)
    try:
        import preview
    except ModuleNotFoundError as exc:
        if exc.name != "aiohttp":
            raise
        raise RuntimeError("プレビューには aiohttp が必要です。python3 -m pip install -r requirements.txt を実行してください") from exc
    preview.run(args)


def cmd_studio(args):
    ensure_native_lib(no_build=args.no_build)
    try:
        import studio
    except ModuleNotFoundError as exc:
        if exc.name != "aiohttp":
            raise
        raise RuntimeError("スタジオには aiohttp が必要です。python3 -m pip install -r requirements.txt を実行してください") from exc
    studio.run(args)


def cmd_studio_propose(args):
    import studio
    studio.run_propose(args)


def cmd_studio_mcp(args):
    import studio_mcp

    argv = []
    if args.url:
        argv.extend(["--url", args.url])
    if args.lock_file:
        argv.extend(["--lock-file", str(args.lock_file)])
    studio_mcp.main(argv)


def cmd_studio_wizard(args):
    import studio_wizard

    result = studio_wizard.run_zero_to_mv(
        args.audio,
        args.vrm,
        args.out,
        lyrics_path=args.lyrics,
        style=args.style,
        look=args.look,
        fps=args.fps,
        max_seconds=args.max_seconds,
        take_count=args.take_count,
        seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_diagnostic(args):
    ensure_native_lib(no_build=args.no_build)
    import diagnostics
    {"contact-sheet": diagnostics.contact_sheet, "explain-cache": diagnostics.explain}[args.command](args)


def cmd_inspect(args):
    if args.pixel is not None or args.frame is not None:
        ensure_native_lib(no_build=args.no_build)
        import diagnostics
        return diagnostics.inspect(args)
    if args.asset.suffix.lower() == ".blend":
        emit_unsupported(
            ["blender_file"],
            reason=".blend ファイルは cpu-render 非対応です。Blender EEVEE 側で処理してください",
        )
    import scene

    invoke_module_main(scene, ["scene.py", "inspect", str(args.asset)])


def cmd_check(args):
    required = parse_required_features(args.require)
    if required:
        unsupported = [f for f in required if f not in SUPPORTED_FEATURES]
        if unsupported:
            emit_unsupported(
                unsupported,
                reason="要求された機能は cpu-render の対応範囲外です",
            )
        if args.input is None:
            print(
                json.dumps(
                    {"ok": True, "supported": required, "unsupported": []},
                    ensure_ascii=False,
                )
            )
            return

    if args.input is None:
        raise ValueError("入力ファイルまたは --require を指定してください")

    kind = detect_input_kind(args.input)
    if args.profile and kind != "scene":
        raise ValueError("--profile はプロファイルを定義したシーンに指定してください")
    if kind == "blend":
        emit_unsupported(
            ["blender_file"],
            reason=".blend ファイルは cpu-render 非対応です",
        )
    if kind in ("scene", "sequence"):
        ensure_native_lib(no_build=args.no_build)
        import scene

        argv = ["scene.py", "check", str(args.input)]
        if args.cache is not None:
            argv.extend(["--cache", str(args.cache)])
        if args.profile:
            argv.extend(["--profile",args.profile])
        if getattr(args, "shading", None):
            argv.extend(["--shading", args.shading])
        argv.extend(bakes_argv(args))
        invoke_module_main(scene, argv)
        return
    if kind == "take":
        reject_flags(
            args, [("--cache", "cache"), ("--bakes", "bakes")], "take JSON の check "
        )
        import dance_take
        from scene_io import read_json

        doc = read_json(args.input)
        take = dance_take.Take(doc, args.input.resolve().parent)
        take.check_assets()
        print(
            json.dumps(
                {
                    "ok": True,
                    "kind": "take",
                    "frames": take.frames,
                    "fps": take.fps,
                    "resolution": [take.w, take.h],
                    "shots": len(take.shots),
                },
                ensure_ascii=False,
            )
        )
        return
    raise ValueError(
        "単体アセットの検査には `cpu-render inspect <asset>` を使用してください"
    )


def cmd_plan(args):
    kind = detect_input_kind(args.input)
    if args.profile and kind != "scene":
        raise ValueError("--profile はプロファイルを定義したシーンに指定してください")
    if kind == "blend":
        emit_unsupported(
            ["blender_file"],
            reason=".blend ファイルは cpu-render 非対応です",
        )
    ensure_native_lib(no_build=args.no_build)
    if kind in ("scene", "sequence"):
        reject_flags(
            args,
            [("--range", "range"), ("--memory-mib", "memory_mib")],
            "scene/sequence JSON の plan ",
        )
        import scene

        invoke_module_main(
            scene,
            ["scene.py", "plan", str(args.input), "--cache", str(args.cache)]
            + bakes_argv(args) + (["--profile", args.profile] if args.profile else []),
        )
        return
    if kind == "take":
        import dance_take

        argv = ["dance_take.py", "plan", str(args.input), "--cache", str(args.cache)]
        if args.range is not None:
            argv.extend(["--range", args.range])
        if args.memory_mib is not None:
            argv.extend(["--memory-mib", str(args.memory_mib)])
        argv.extend(bakes_argv(args))
        invoke_module_main(dance_take, argv)
        return
    raise ValueError("plan に指定できるのは scene / sequence / take の JSON のみです")


def cmd_frame(args):
    kind = detect_input_kind(args.input)
    if args.profile and kind != "scene":
        raise ValueError("--profile はプロファイルを定義したシーンに指定してください")
    if kind == "blend":
        emit_unsupported(
            ["blender_file"],
            reason=".blend ファイルは cpu-render 非対応です",
        )
    ensure_native_lib(no_build=args.no_build)
    if kind in ("scene", "sequence"):
        reject_flags(
            args,
            [
                ("--width", "width"),
                ("--height", "height"),
                ("--samples", "samples"),
                ("--yaw", "yaw"),
                ("--face", "face"),
                ("--buffers", "buffers"),
            ],
            "scene/sequence JSON の frame ",
        )
        if args.aov:
            import diagnostics
            return diagnostics.aovs(args)
        import scene

        frame_idx = 0 if args.frame is None else args.frame
        argv = [
            "scene.py",
            "frame",
            str(args.input),
            "--frame",
            str(frame_idx),
            "--out",
            str(args.out),
        ]
        if args.cache is not None:
            argv.extend(["--cache", str(args.cache)])
        if args.profile:
            argv.extend(["--profile",args.profile])
        if getattr(args, "shading", None):
            argv.extend(["--shading", args.shading])
        argv.extend(bakes_argv(args))
        invoke_module_main(scene, argv)
        return
    if args.aov:
        raise ValueError("--aov はシーンJSONまたは編集シーケンスで指定してください")
    if kind == "model":
        reject_flags(
            args,
            [("--frame", "frame"), ("--cache", "cache"), ("--bakes", "bakes")],
            "単体モデルの frame ",
        )
        import render as render_mod

        ns = argparse.Namespace(
            model=args.input,
            out=args.out,
            width=1000 if args.width is None else args.width,
            height=1100 if args.height is None else args.height,
            samples=2 if args.samples is None else args.samples,
            yaw=4.0 if args.yaw is None else args.yaw,
            face=bool(args.face),
            buffers=args.buffers,
        )
        result = render_mod.run(ns)
        print(json.dumps({"ok": True, **result}, ensure_ascii=False))
        return
    raise ValueError(
        "frame に指定できるのは scene / sequence JSON または VRM / GLB モデルです"
    )


def cmd_render(args):
    kind = detect_input_kind(args.input)
    if args.profile and kind != "scene":
        raise ValueError("--profile はプロファイルを定義したシーンに指定してください")
    if kind == "blend":
        emit_unsupported(
            ["blender_file"],
            reason=".blend ファイルは cpu-render 非対応です",
        )
    ensure_native_lib(no_build=args.no_build)
    long_options = (args.workers is not None or args.chunk_frames is not None or args.chunk_dir is not None
                    or args.external_blobs or args.progress)
    if long_options and kind not in ("scene","sequence"):
        raise ValueError("区間分割書き出しにはsceneまたはsequenceを指定してください")
    if kind in ("scene", "sequence"):
        reject_flags(
            args,
            [
                ("--motion", "motion"),
                ("--start-frame", "start_frame"),
                ("--frames", "frames"),
                ("--width", "width"),
                ("--height", "height"),
                ("--samples", "samples"),
                ("--yaw", "yaw"),
                ("--auto-camera", "auto_camera"),
                ("--range", "range"),
                ("--loop-html", "loop_html"),
            ],
            "scene/sequence JSON の render ",
        )
        if long_options or args.memory_mib is not None:
            from long_export import run
            return run(args)
        import scene

        argv = ["scene.py", "render", str(args.input), "--out", str(args.out)]
        if args.cache is not None:
            argv.extend(["--cache", str(args.cache)])
        if args.manifest is not None:
            argv.extend(["--manifest", str(args.manifest)])
        if args.profile:
            argv.extend(["--profile",args.profile])
        if getattr(args, "shading", None):
            argv.extend(["--shading", args.shading])
        argv.extend(bakes_argv(args))
        invoke_module_main(scene, argv)
        return
    if kind == "take":
        reject_flags(
            args,
            [
                ("--motion", "motion"),
                ("--start-frame", "start_frame"),
                ("--frames", "frames"),
                ("--width", "width"),
                ("--height", "height"),
                ("--samples", "samples"),
                ("--yaw", "yaw"),
                ("--auto-camera", "auto_camera"),
            ],
            "take JSON の render ",
        )
        if args.cache is None:
            raise ValueError("take JSON の render には --cache の指定が必要です")
        import dance_take

        argv = [
            "dance_take.py",
            "render",
            str(args.input),
            "--cache",
            str(args.cache),
            "--out",
            str(args.out),
        ]
        if args.range is not None:
            argv.extend(["--range", args.range])
        if args.memory_mib is not None:
            argv.extend(["--memory-mib", str(args.memory_mib)])
        if args.manifest is not None:
            argv.extend(["--manifest", str(args.manifest)])
        if args.loop_html is not None:
            argv.extend(["--loop-html", str(args.loop_html)])
        argv.extend(bakes_argv(args))
        invoke_module_main(dance_take, argv)
        return
    if kind == "model":
        reject_flags(
            args,
            [
                ("--cache", "cache"),
                ("--manifest", "manifest"),
                ("--range", "range"),
                ("--memory-mib", "memory_mib"),
                ("--loop-html", "loop_html"),
                ("--bakes", "bakes"),
            ],
            "VRM/GLB + BVH ダンスの render ",
        )
        if args.motion is None:
            raise ValueError(
                "モデルから動画を生成するには --motion <bvh> を指定してください（静止画なら cpu-render frame）"
            )
        import dance

        ns = argparse.Namespace(
            model=args.input,
            bvh=args.motion,
            out=args.out,
            start_frame=2040 if args.start_frame is None else args.start_frame,
            frames=90 if args.frames is None else args.frames,
            width=720 if args.width is None else args.width,
            height=960 if args.height is None else args.height,
            samples=2 if args.samples is None else args.samples,
            yaw=4.0 if args.yaw is None else args.yaw,
            auto_camera=bool(args.auto_camera),
        )
        result = dance.run(ns)
        print(json.dumps({"ok": True, **result}, ensure_ascii=False))
        return
    raise ValueError(
        "render に指定できるのは scene / sequence / take JSON または VRM/GLB (--motion 付き) です"
    )


def cmd_cache(args):
    from frame_cache import FrameCache,collect
    if args.keep_scene is None:
        result=collect(args.cache)
    else:
        from scene import open_project
        project=open_project(args.keep_scene,args.bakes)
        with FrameCache(args.cache,project,readonly=True) as cache:
            result=collect(args.cache,(cache.key(i) for i in range(project.frames)))
    print(json.dumps({"ok":True,**result},ensure_ascii=False))


def cmd_bake(args):
    kind = detect_input_kind(args.input)
    if kind == "blend":
        emit_unsupported(
            ["blender_file"],
            reason=".blend ファイルは cpu-render 非対応です",
        )
    if kind not in ("scene", "sequence", "take"):
        raise ValueError("bake に指定できるのは scene / sequence / take の JSON のみです")
    ensure_native_lib(no_build=args.no_build)
    import bake

    argv = [
        "bake.py",
        str(args.input),
        "--checkpoint-frames",
        str(args.checkpoint_frames),
    ]
    if args.max_frames is not None:
        argv.extend(["--max-frames", str(args.max_frames)])
    argv.extend(bakes_argv(args))
    invoke_module_main(bake, argv)


def cmd_take(args):
    if args.take_command in ("prepare",):
        ensure_native_lib(no_build=args.no_build)
    import dance_take

    argv = ["dance_take.py", args.take_command]
    if args.take_command == "prepare":
        argv.extend([str(args.model), str(args.bvh), "--out", str(args.out)])
        if args.edit is not None:
            argv.extend(["--edit", str(args.edit)])
        if args.auto_camera:
            argv.append("--auto-camera")
        argv.extend(
            [
                "--start-frame",
                str(args.start_frame),
                "--frames",
                str(args.frames),
                "--width",
                str(args.width),
                "--height",
                str(args.height),
                "--samples",
                str(args.samples),
                "--yaw",
                str(args.yaw),
            ]
        )
        if args.memory_mib is not None:
            argv.extend(["--memory-mib", str(args.memory_mib)])
        if args.spring_bone:
            argv.append("--spring-bone")
    elif args.take_command == "revise":
        argv.extend(
            [
                str(args.take),
                "--shot",
                str(args.shot),
                "--scale",
                str(args.scale),
                "--out",
                str(args.out),
            ]
        )
    elif args.take_command == "audit":
        argv.extend([str(args.take), str(args.video)])
        if args.html is not None:
            argv.extend(["--html", str(args.html)])
    invoke_module_main(dance_take, argv)


def cmd_framing(args):
    from scene import open_project, Scene
    from profiles import ProfileView
    ensure_native_lib(no_build=args.no_build)
    project = open_project(args.input,args.bakes,profile=args.profile)
    if not isinstance(project, (Scene, ProfileView)):
        raise ValueError("framingにはショットを含む単一のシーンを指定してください")
    end = project.frames if args.end is None else args.end
    if not 0 <= args.start < end <= project.frames:
        raise ValueError("検査区間がフレーム範囲外です")
    failed = 0
    for frame in range(args.start,end):
        subjects = project.bounds(frame,args.node)
        ok = all(item["inside"] for item in subjects.values())
        print(json.dumps({"frame":frame,"ok":ok,"subjects":subjects},ensure_ascii=False))
        failed += not ok
    if failed:
        raise SystemExit(1)


def cmd_lipsync(args):
    from lipsync import run
    run(args)


def cmd_lipsync_audit(args):
    from lipsync import run_audit
    run_audit(args)


def cmd_blink(args):
    import blink

    argv = ["blink.py", "--seed", str(args.seed), "--out", str(args.out)]
    argv.extend(["--expression", args.expression])
    for flag, value in (
        ("--scene", args.scene),
        ("--node", args.node),
        ("--frames", args.frames),
        ("--fps", args.fps),
        ("--mean-interval", args.mean_interval),
        ("--min-interval", args.min_interval),
        ("--max-interval", args.max_interval),
        ("--double-rate", args.double_rate),
    ):
        if value is not None:
            argv.extend([flag, str(value)])
    invoke_module_main(blink, argv)


def cmd_review(args):
    import review
    if args.after is None:
        ensure_native_lib(no_build=args.no_build)
        argv = ["review.py","quality",str(args.before),"--out",str(args.out)]
        for frame in args.frame or []:
            argv.extend(["--frame",str(frame)])
        return invoke_module_main(review, [*argv,*bakes_argv(args)])
    if args.frame or args.bakes:
        raise ValueError("--frame と --bakes はシーンの品質診断で指定してください")

    argv = [
        "review.py",
        str(args.before),
        str(args.after),
        "--out",
        str(args.out),
        "--threshold",
        str(args.threshold),
        "--min-pixels",
        str(args.min_pixels),
    ]
    if args.html is not None:
        argv.extend(["--html", str(args.html)])
    for r in args.allow:
        argv.extend(["--allow", r])
    if args.shots is not None:
        argv.extend(["--shots", str(args.shots)])
    if args.allow_audio:
        argv.append("--allow-audio")
    if args.review_only:
        argv.append("--review-only")
    invoke_module_main(review, argv)


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--no-build",
        action="store_true",
        default=argparse.SUPPRESS,
        help="libraster.so の自動ビルドを抑止する",
    )

    parser = CLIArgumentParser(
        prog="cpu-render",
        description="自作高速CPUラスタライザの統合CLI（JSONシーン・単体モデル・ダンス・差分レビュー）",
        parents=[common],
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="CLIバージョンとレンダラービルドハッシュをJSONで表示",
    )
    subs = parser.add_subparsers(dest="command")
    import aov_export
    import lyrics
    import master_check
    import motion_blur
    import performance
    import replay_log
    import song_structure
    import stage_choreo
    import take_tournament
    import score
    import video_phrase
    song_structure.configure_parser(
        subs.add_parser(
            "song",
            parents=[common],
            help="楽曲音声から拍グリッド・セクション・帯域エネルギー(Song Structure IR)を解析・検証",
        ),
        parents=[common],
    )
    stage_choreo.configure_parser(
        subs.add_parser(
            "stage",
            parents=[common],
            help="音楽連動ステージ照明演出の自動編成および実フレーム PSE 光過敏性監査",
        ),
        parents=[common],
    )
    aov_export.configure_parser(
        subs.add_parser(
            "aov",
            parents=[common],
            help="Depth/Normal/Albedo/ID/2D Motion Vector の連番AOV書き出しと検証",
        ),
        parents=[common],
    )
    performance.configure_parser(subs.add_parser("performance", help="ボーカルから歌唱演技レイヤー(Performance IR)を生成・適用・監査"))
    replay_log.configure_parser(subs.add_parser("replay", help="ライブ決定論リプレイログ(JSONL)の検証と4Kアーカイブ・縦Shorts再コンパイル"))
    video_phrase.configure_parser(subs.add_parser("phrase", help="短尺動画から手指付き振付語彙を採取・登録"))
    score.configure_parser(subs.add_parser("score", help="自前振付スコアの検証・コンパイル・候補生成"))
    take_tournament.configure_parser(subs.add_parser("direct", help="カットの候補比較、採用、再生成"))
    motion_blur.configure_parser(subs.add_parser("flicker", help="時間方向のちらつきを検査"))
    master_check.configure_parser(subs.add_parser("master-check", help="完パケ動画とシーンを監査"))
    lyrics.configure_parser(subs.add_parser("lyrics", help="歌詞の読み込み、書き出し、検査"))
    bakes_help = (
        "SpringBoneのベイク置き場（既定: 入力と同じフォルダの .cpu-render/bakes）"
    )

    p_doc = subs.add_parser(
        "doctor", parents=[common], help="ビルド状態・FFmpeg・依存パッケージを確認"
    )
    p_doc.add_argument(
        "--build", action="store_true", help="未ビルドまたは古い libraster.so をビルドする"
    )

    p_preview = subs.add_parser("preview", parents=[common], help="ローカルブラウザで本番シーンを再生")
    p_preview.add_argument("input", type=Path)
    p_preview.add_argument("--port", type=int, default=0, help="待受ポート（0は自動割当）")
    p_preview.add_argument("--no-open", action="store_true", help="ブラウザを自動で開かない")
    p_preview.add_argument("--bakes", type=Path, help=bakes_help)

    p_studio = subs.add_parser("studio", parents=[common], help="本番コアのライブ撮影スタジオ")
    p_studio.add_argument("input", type=Path)
    p_studio.add_argument("--port", type=int, default=0, help="待受ポート（0は自動割当）")
    p_studio.add_argument("--no-open", action="store_true", help="ブラウザを自動で開かない")
    p_studio.add_argument("--bakes", type=Path, help=bakes_help)
    p_studio.add_argument("--cache", type=Path, help="永続フレームキャッシュ（SQLite）")
    p_studio.add_argument("--profile", help="出力プロファイル")

    p_prop = subs.add_parser(
        "studio-propose",
        parents=[common],
        help="稼働中のローカル Studio へ AI 修正パッチを自動 A 固定付きで安全試着する",
    )
    p_prop.add_argument("--url", default="http://127.0.0.1:8765", help="稼働中 Studio の URL")
    p_prop.add_argument("--title", default="AI 提案パッチ", help="試着バーに表示するタイトル")
    p_prop_src = p_prop.add_mutually_exclusive_group(required=True)
    p_prop_src.add_argument("--patch", help="RFC6902 JSON Patch 配列文字列")
    p_prop_src.add_argument("--patch-file", type=Path, help="RFC6902 JSON Patch JSON ファイル")
    p_prop.add_argument("--frame", type=int, default=None, help="試着後にフォーカスするフレーム番号")
    p_prop.add_argument("--note-id", action="append", default=[], help="紐づける赤入れメモ ID（複数可）")
    p_prop.add_argument("--base-generation", type=int, default=None, help="パッチ作成元のシーン世代（未指定時は現在世代）")
    p_prop.add_argument("--no-pin", action="store_true", help="試着前の現在状態を自動で A に固定しない")

    p_mcp = subs.add_parser(
        "studio-mcp",
        parents=[common],
        help="稼働中 Studio の HTTP API を包むステートレス MCP サーバー（stdio JSON-RPC）を起動",
    )
    p_mcp.add_argument("--url", default=None, help="稼働中 Studio の URL（未指定時は studio.lock.json を自動検出）")
    p_mcp.add_argument("--lock-file", type=Path, default=None, help="studio.lock.json の明示パス")

    p_wiz = subs.add_parser(
        "studio-wizard",
        parents=[common],
        help="音声と VRM から Zero-to-MV プロジェクト（stage.json + 候補テイク）を一括生成",
    )
    p_wiz.add_argument("--audio", type=Path, required=True, help="楽曲音声ファイル（WAV 等）")
    p_wiz.add_argument("--vrm", type=Path, required=True, help="キャラクター VRM ファイル")
    p_wiz.add_argument("--out", type=Path, required=True, help="出力プロジェクトディレクトリ")
    p_wiz.add_argument("--lyrics", type=Path, default=None, help="歌詞ファイル（JSON / SRT）")
    p_wiz.add_argument("--style", default="idol", help="演出スタイル（idol / cyber / ballad 等）")
    p_wiz.add_argument("--look", default="idol_sparkle", help="組み込みルックプリセット名")
    p_wiz.add_argument("--fps", type=int, default=30, help="フレームレート（既定: 30）")
    p_wiz.add_argument("--max-seconds", type=float, default=None, help="最大生成秒数（未指定時は楽曲全体）")
    p_wiz.add_argument("--take-count", type=int, default=3, help="生成する候補テイク数（既定: 3）")
    p_wiz.add_argument("--seed", type=int, default=0, help="決定論乱数シード（既定: 0）")

    p_insp = subs.add_parser(
        "inspect", parents=[common], help="VRM / GLB / BVH アセットの中身を検査"
    )
    p_insp.add_argument("asset", type=Path)
    p_insp.add_argument("--frame", type=int)
    p_insp.add_argument("--pixel", help="左上を原点とする x,y")
    p_insp.add_argument("--bakes", type=Path, help=bakes_help)
    p_sheet = subs.add_parser("contact-sheet", parents=[common], help="全ショットの代表コマ一覧を生成")
    p_sheet.add_argument("input", type=Path)
    p_sheet.add_argument("--columns", type=int, default=4)
    p_sheet.add_argument("--out", type=Path, required=True)
    p_sheet.add_argument("--bakes", type=Path, help=bakes_help)
    p_explain = subs.add_parser("explain-cache", parents=[common], help="保存済み描画キーとの違いを表示")
    p_explain.add_argument("input", type=Path)
    p_explain.add_argument("--frame", type=int, required=True)
    p_explain.add_argument("--cache", type=Path, required=True)
    p_explain.add_argument("--bakes", type=Path, help=bakes_help)

    p_chk = subs.add_parser(
        "check",
        parents=[common],
        help="シーン/テイク検証・可視性チェック・対応機能判定（非対応機能あり=終了コード4）",
    )
    p_chk.add_argument("input", nargs="?", type=Path)
    p_chk.add_argument(
        "--require",
        action="append",
        default=[],
        metavar="FEATURES",
        help="必要な機能名（カンマ区切り可。非対応機能があれば終了コード4）",
    )
    p_chk.add_argument("--cache", type=Path, help="再利用するフレームデータベース")
    p_chk.add_argument("--bakes", type=Path, help=bakes_help)

    framing = subs.add_parser("framing", parents=[common], help="指定被写体が画面内に収まるかを各コマで検査")
    framing.add_argument("input",type=Path)
    framing.add_argument("--node",action="append",help="対象ノード。省略時は各ショットのsubjects")
    framing.add_argument("--start",type=int,default=0)
    framing.add_argument("--end",type=int)
    framing.add_argument("--bakes",type=Path,help=bakes_help)

    p_plan = subs.add_parser(
        "plan", parents=[common], help="SQLiteキャッシュの再描画区間を事前確認"
    )
    p_plan.add_argument("input", type=Path)
    p_plan.add_argument("--cache", type=Path, required=True)
    p_plan.add_argument("--range", help="take JSON 用: start:end")
    p_plan.add_argument("--memory-mib", type=int, help="take JSON 用: メモリ上限(MiB)")
    p_plan.add_argument("--bakes", type=Path, help=bakes_help)

    p_bake = subs.add_parser(
        "bake",
        parents=[common],
        help="SpringBoneをモーションテイク単位で積分して保存する（描画前に1回）",
    )
    p_bake.add_argument("input", type=Path, help="scene / sequence / take のJSON")
    p_bake.add_argument("--bakes", type=Path, help=bakes_help)
    p_bake.add_argument(
        "--checkpoint-frames",
        type=int,
        default=1000,
        help="途中経過を保存する間隔（コマ）",
    )
    p_bake.add_argument(
        "--max-frames",
        type=int,
        help="今回進めるコマ数の上限。残りは次回の実行で続きから積分する",
    )

    p_frame = subs.add_parser(
        "frame",
        parents=[common],
        help="1コマPNGを書き出す（シーンJSON / 単体VRM・GLB 共通）",
    )
    p_frame.add_argument("input", type=Path)
    p_frame.add_argument("--aov", action="append", help="depth,normal,albedo,objectId,materialId または all")
    p_frame.add_argument("--out", type=Path, required=True)
    p_frame.add_argument("--frame", type=int, help="scene/sequence JSON 用（既定: 0）")
    p_frame.add_argument("--cache", type=Path, help="scene/sequence JSON 用キャッシュ")
    p_frame.add_argument("--bakes", type=Path, help=bakes_help)
    p_frame.add_argument("--width", type=int, help="単体モデル用: 幅（既定: 1000）")
    p_frame.add_argument("--height", type=int, help="単体モデル用: 高さ（既定: 1100）")
    p_frame.add_argument(
        "--samples", type=int, choices=(1, 2, 3, 4), help="単体モデル用: サブサンプル数"
    )
    p_frame.add_argument("--yaw", type=float, help="単体モデル用: 水平角（度）")
    p_frame.add_argument("--face", action="store_true", help="単体モデル用: 顔アップ")
    p_frame.add_argument(
        "--buffers", type=Path, help="単体モデル用: 三角形ID・深度をNPZ保存"
    )

    p_ren = subs.add_parser(
        "render",
        parents=[common],
        help="動画MP4を書き出す（scene / sequence / take JSON / VRM+--motion BVH）",
    )
    p_ren.add_argument("input", type=Path)
    p_ren.add_argument("--out", type=Path, required=True)
    p_ren.add_argument("--cache", type=Path, help="SQLiteフレームキャッシュ")
    p_ren.add_argument("--manifest", type=Path, help="ハッシュ付きマニフェストJSON")
    p_ren.add_argument("--motion", type=Path, help="モデル入力用: BVHファイル")
    p_ren.add_argument("--start-frame", type=int, help="モデル+BVH用: 開始フレーム(1始まり)")
    p_ren.add_argument("--frames", type=int, help="モデル+BVH用: 描画フレーム数")
    p_ren.add_argument("--width", type=int, help="モデル+BVH用: 幅")
    p_ren.add_argument("--height", type=int, help="モデル+BVH用: 高さ")
    p_ren.add_argument(
        "--samples", type=int, choices=(1, 2, 3, 4), help="モデル+BVH用: サブサンプル数"
    )
    p_ren.add_argument("--yaw", type=float, help="モデル+BVH用: 水平角（度）")
    p_ren.add_argument(
        "--auto-camera", action="store_true", help="モデル+BVH用: Fableによる自動カット割り"
    )
    p_ren.add_argument("--range", help="take JSON 用: start:end")
    p_ren.add_argument("--memory-mib", type=int, help="分割レンダーの実測RSS／takeのメモリ上限(MiB)")
    p_ren.add_argument("--loop-html", type=Path, help="take JSON 用: ループ確認HTML")
    p_ren.add_argument("--bakes", type=Path, help=bakes_help)

    p_ren.add_argument("--workers",type=int,help="シーンを分割描画するプロセス数")
    p_ren.add_argument("--chunk-frames",type=int,help="独立したGOPを構成するコマ数（既定120）")
    p_ren.add_argument("--chunk-dir",type=Path,help="検証済み映像区間の保存先")
    p_ren.add_argument("--external-blobs",action="store_true",help="圧縮RGBをSQLiteの隣に保存")
    p_ren.add_argument("--progress",action="store_true",help="進捗率・ETA・実測RSSをstderrにNDJSONで出力")
    p_ren.add_argument("--shading", choices=("sample", "pixel"), help="シェーディング粒度（sample: 既定SSAA、pixel: 2x2面内部共有MSAA相当）")

    cache_cmd = subs.add_parser("cache",help="フレームキャッシュを管理")
    gc = cache_cmd.add_subparsers(dest="cache_command",required=True).add_parser("gc",help="孤立したRGBを回収")
    gc.add_argument("cache",type=Path)
    gc.add_argument("--keep-scene",type=Path,help="このシーン・シーケンスで使うフレームだけを保持")
    gc.add_argument("--bakes",type=Path,help=bakes_help)

    p_take = subs.add_parser(
        "take", parents=[common], help="ダンステイクの固定・部分修正・黒コマ監査"
    )
    take_subs = p_take.add_subparsers(dest="take_command", required=True)

    p_tp = take_subs.add_parser("prepare", parents=[common], help="演出・カメラを固定")
    p_tp.add_argument("model", type=Path)
    p_tp.add_argument("bvh", type=Path)
    p_tp.add_argument("--out", required=True, type=Path)
    p_tp.add_argument("--edit", type=Path, help="既存編集表を再現")
    p_tp.add_argument("--auto-camera", action="store_true")
    p_tp.add_argument("--start-frame", type=int, default=2040)
    p_tp.add_argument("--frames", type=int, default=300)
    p_tp.add_argument("--width", type=int, default=720)
    p_tp.add_argument("--height", type=int, default=960)
    p_tp.add_argument("--samples", type=int, choices=(1, 2, 3, 4), default=2)
    p_tp.add_argument("--yaw", type=float, default=4)
    p_tp.add_argument("--memory-mib", type=int)
    p_tp.add_argument(
        "--spring-bone",
        action="store_true",
        help="SpringBoneを有効にする（描画前に cpu-render bake が必要）",
    )

    p_tr = take_subs.add_parser(
        "revise", parents=[common], help="指定カットの拡大率を変更したテイクを作る"
    )
    p_tr.add_argument("take", type=Path)
    p_tr.add_argument("--shot", required=True, type=int)
    p_tr.add_argument("--scale", required=True, type=float)
    p_tr.add_argument("--out", required=True, type=Path)

    p_ta = take_subs.add_parser(
        "audit", parents=[common], help="出力動画内の黒フレームと輝度変化を検査"
    )
    p_ta.add_argument("take", type=Path)
    p_ta.add_argument("video", type=Path)
    p_ta.add_argument("--html", type=Path)

    lip_parser = subs.add_parser("lipsync", parents=[common], help="ボーカルからVRM母音トラックを生成")
    lip_parser.add_argument("audio", type=Path)
    lip_parser.add_argument("--alignment", type=Path, help="時刻付き音素・単語JSON／歌詞SRT／HTKラベル")
    lip_parser.add_argument("--lyrics", type=Path, help="時刻のない歌詞テキスト。音声と強制整列")
    lip_parser.add_argument("--scene", type=Path)
    lip_parser.add_argument("--node")
    lip_parser.add_argument("--out", required=True, type=Path)
    lip_parser.add_argument("--fps", type=float)
    lip_parser.add_argument("--frames", type=int)
    lip_parser.add_argument("--attack", type=float, default=.035)
    lip_parser.add_argument("--release", type=float, default=.05)
    lip_parser.add_argument("--max-speed", type=float, default=12.)
    lip_parser = subs.add_parser("lipsync-audit", parents=[common], help="口の開閉とボーカルの同期を計測")
    lip_parser.add_argument("audio", type=Path)
    lip_parser.add_argument("track", type=Path)
    lip_parser.add_argument("--reference", type=Path, help="独立に付けた正解音素ラベル")
    lip_parser.add_argument("--node", help="トラックの代わりにシーンを監査する場合のノード")
    p_blink = subs.add_parser(
        "blink",
        parents=[common],
        help="seed付きの自動まばたきトラックを生成（単体JSON / シーンJSONへ書き込み）",
    )
    p_blink.add_argument("--seed", type=int, required=True)
    p_blink.add_argument("--out", type=Path, required=True)
    p_blink.add_argument("--scene", type=Path, help="トラックを書き込む元のシーンJSON")
    p_blink.add_argument("--node", help="--scene 用: まばたきさせるモデルノード")
    p_blink.add_argument("--expression", default="blink", help="書き込むExpression名")
    p_blink.add_argument("--frames", type=int, help="単体トラック用: フレーム数")
    p_blink.add_argument("--fps", type=float, help="単体トラック用: フレームレート")
    p_blink.add_argument("--mean-interval", type=float, help="平均間隔（秒）")
    p_blink.add_argument("--min-interval", type=float, help="最小間隔（秒）")
    p_blink.add_argument("--max-interval", type=float, help="最大間隔（秒）")
    p_blink.add_argument("--double-rate", type=float, help="二連まばたきの割合（0〜1）")

    p_rev = subs.add_parser(
        "review",
        parents=[common],
        help="PNG / PNG連番 / MP4 をフレーム単位で比較（Blender出力にも対応）",
    )
    p_rev.add_argument("before", type=Path)
    p_rev.add_argument("after", type=Path, nargs="?")
    p_rev.add_argument("--frame", action="append", type=int, help="シーン品質診断の対象コマ（既定は全コマ）")
    p_rev.add_argument("--bakes", type=Path, help=bakes_help)
    p_rev.add_argument("--out", type=Path, required=True)
    p_rev.add_argument("--html", type=Path)
    p_rev.add_argument("--threshold", type=float, default=0)
    p_rev.add_argument("--min-pixels", type=int, default=1)
    p_rev.add_argument("--allow", action="append", default=[], metavar="START:END")
    p_rev.add_argument("--shots", type=Path)
    p_rev.add_argument("--allow-audio", action="store_true")
    p_rev.add_argument("--review-only", action="store_true")

    p_mig_master = subs.add_parser(
        "migrate-master",
        parents=[common],
        help="Blenderマスター(.blend)から永続GLB・バインド・ゴールデン検証データを抽出",
    )
    p_mig_master.add_argument("blend", type=Path, help="入力 .blend ファイル")
    p_mig_master.add_argument("--out", type=Path, required=True, help="出力ディレクトリ")
    p_mig_master.add_argument("--blender", default=None, help="Blender 実行ファイルパス")

    p_mig_mot = subs.add_parser(
        "migrate-motions",
        parents=[common],
        help="光学ダンス .blend から .motion_bank.npz/.json を抽出",
    )
    p_mig_mot.add_argument("blend", type=Path, help="入力 .blend ファイル")
    p_mig_mot.add_argument("--out", type=Path, required=True, help="出力ディレクトリ")
    p_mig_mot.add_argument("--actions", nargs="*", default=None, help="抽出対象のAction名")
    p_mig_mot.add_argument("--blender", default=None, help="Blender 実行ファイルパス")

    for command in (p_chk, p_plan, p_frame, p_ren, framing):
        command.add_argument("--profile", help="シーンに定義した出力プロファイル")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "no_build"):
        args.no_build = False

    if args.version:
        from frame_cache import renderer_version

        print(
            json.dumps(
                {
                    "ok": True,
                    "cli_version": CLI_VERSION,
                    "renderer_version": renderer_version()
                    if NATIVE_LIB.exists()
                    else None,
                    "repo": str(REPO_DIR),
                },
                ensure_ascii=False,
            )
        )
        return

    if not args.command:
        parser.print_help(sys.stderr)
        sys.exit(2)

    import aov_export
    import lyrics
    import master_check
    import motion_blur
    import performance
    import replay_log
    import song_structure
    import stage_choreo
    import take_tournament
    import score
    import video_phrase

    def _run_aov(cli_args):
        if cli_args.aov_command == "export":
            ensure_native_lib(no_build=cli_args.no_build)
        return aov_export.run(cli_args)

    def _run_stage(cli_args):
        if cli_args.stage_command == "pse-audit":
            stage_choreo.validate_pse_audit_args(cli_args)
            if cli_args.scene is not None:
                ensure_native_lib(no_build=cli_args.no_build)
        return stage_choreo.run(cli_args)

    def _run_migrate_master(cli_args):
        import blender_migrate
        res = blender_migrate.migrate_sophia_master(
            cli_args.blend, cli_args.out, blender_bin=cli_args.blender
        )
        print(json.dumps({"ok": True, **res}, ensure_ascii=False, default=str))
        return 0

    def _run_migrate_motions(cli_args):
        import blender_migrate
        res = blender_migrate.migrate_motion_bank(
            cli_args.blend,
            cli_args.out,
            action_names=cli_args.actions,
            blender_bin=cli_args.blender,
        )
        print(json.dumps({"ok": True, **res}, ensure_ascii=False, default=str))
        return 0

    handlers = {
        "migrate-master": _run_migrate_master,
        "migrate-motions": _run_migrate_motions,
        "song": song_structure.run,
        "stage": _run_stage,
        "aov": _run_aov,
        "performance": performance.run,
        "replay": replay_log.run,
        "score": score.run,
        "phrase": video_phrase.run,
        "direct": take_tournament.run,
        "flicker": motion_blur.run,
        "master-check": master_check.run,
        "lyrics": lyrics.run,
        "lipsync": cmd_lipsync,
        "lipsync-audit": cmd_lipsync_audit,
        "doctor": cmd_doctor,
        "inspect": cmd_inspect,
        "contact-sheet": cmd_diagnostic,
        "explain-cache": cmd_diagnostic,
        "preview": cmd_preview,
        "studio": cmd_studio,
        "studio-propose": cmd_studio_propose,
        "studio-mcp": cmd_studio_mcp,
        "studio-wizard": cmd_studio_wizard,
        "check": cmd_check,
        "plan": cmd_plan,
        "framing": cmd_framing,
        "cache": cmd_cache,
        "bake": cmd_bake,
        "frame": cmd_frame,
        "render": cmd_render,
        "take": cmd_take,
        "blink": cmd_blink,
        "review": cmd_review,
    }
    try:
        status = handlers[args.command](args)
        if status:
            sys.exit(status)
    except (
        ValueError,
        KeyError,
        OSError,
        TypeError,
        RuntimeError,
        MemoryError,
        struct.error,
        sqlite3.Error,
        subprocess.SubprocessError,
    ) as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "path": getattr(exc, "path", "$"),
                    "error": str(exc),
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
