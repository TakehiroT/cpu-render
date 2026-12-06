"""Sophia ライブ MC 1ターンを一括生成・Opus PDCA監査・レンダリングする統合CLIツール。

使い方:
  python3 -m live.build_mc --base-scene <stage.json> --motion-bank <mc_motion_bank.json> \\
      --script <mc_script.json> --out-dir <output_dir> [--out-mp4 out.mp4] [--audit-crops <out_dir>]
"""

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from expression import ExpressionSet
from gltf import Model
from live.audio_mix import build_mc_master_wav
from live.mc_audit import audit_mc_scene, render_audit_crops
from live.playout import render_scene_to_mov, stream_segments
from live.replay import apply_mc_performance
from live.tts import synthesize_dummy, synthesize_elevenlabs
from mc_director import compile_mc_choreo, expand_mc, load_motion_bank
from mc_ir import FPS, SAMPLE_RATE, build_envelope
from scene import Scene


def _fmt_srt_ts(sec):
    ms = int(round(max(0.0, float(sec)) * 1000.0))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _build_lip_tracks(dry_wav, cue_sheet, out_dir):
    """ドライ発話WAVとキューシートからリップシンク母音トラックを生成する。"""
    import lip_audio
    import lipsync

    audio_16k = lip_audio.decode(dry_wav)
    level, costs = lip_audio.features(audio_16k)
    duration = len(audio_16k) / float(lip_audio.RATE)

    srt_blocks = []
    for idx, item in enumerate(cue_sheet["lines"], start=1):
        kana = item.get("kana") or item["text"]
        t0 = item["start_frame"] / float(FPS)
        t1 = item["end_frame"] / float(FPS)
        srt_blocks.append(f"{idx}\n{_fmt_srt_ts(t0)} --> {_fmt_srt_ts(t1)}\n{kana}\n")
    srt_path = Path(out_dir) / "mc_lines.srt"
    srt_path.write_text("\n".join(srt_blocks), encoding="utf-8")

    try:
        labels, _ = lipsync.labels_for(srt_path, None, level, costs, duration)
    except Exception:
        labels, _ = lipsync.labels_for(None, None, level, costs, duration)
    return lipsync.make_tracks(labels, level, cue_sheet["total_frames"], FPS, attack=0.06, release=0.09, speed=8.0)


def build_mc_turn(
    *,
    base_scene_path,
    motion_bank_path,
    script_doc,
    out_dir,
    node="sophia",
    tts_mode="reuse_or_elevenlabs",
    render_mp4=None,
    render_samples=None,
    audit_crops_dir=None,
    apply_pa=True,
):
    """MC 台本から最終シーン・監査レポート・（任意で）MP4 を一括生成する。"""
    t0 = time.perf_counter()
    base_scene_path = Path(base_scene_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "tts"
    wav_dir.mkdir(parents=True, exist_ok=True)

    from blink import rebase_scene

    base_scene = json.loads(base_scene_path.read_text(encoding="utf-8"))
    # ベースシーン内の全アセット相対パス(モデル/LUT/テクスチャ等)を出力ディレクトリ基準へ解決
    rebase_scene(base_scene, base_scene_path.parent, out_dir)

    bank = load_motion_bank(motion_bank_path) if motion_bank_path else None
    lines = script_doc["lines"]
    kana_list = [ln.get("kana") for ln in lines]
    clean_lines = [{k: v for k, v in ln.items() if k not in ("kana", "seconds")} for ln in lines]

    # 1. TTS 準備（既存 WAV 再利用 / ElevenLabs / dummy）
    dummy_dir = out_dir / "tts_dummy"
    tts_items = []
    for idx, ln in enumerate(clean_lines):
        if tts_mode == "dummy":
            # ダミー合成は再利用WAVディレクトリ(tts/)と分離した専用ディレクトリへ書き出す
            dummy_dir.mkdir(parents=True, exist_ok=True)
            wav_p = dummy_dir / f"line_{idx:02d}.wav"
            sec = float(lines[idx].get("seconds", 3.0))
            tts_items.append(synthesize_dummy(ln["text"], wav_p, seconds=sec))
            continue

        wav_p = (
            Path(script_doc["tts"][idx]["wav"]).resolve()
            if "tts" in script_doc and idx < len(script_doc["tts"])
            else (wav_dir / f"line_{idx:02d}.wav")
        )
        if wav_p.is_file():
            import wave

            with wave.open(str(wav_p), "rb") as wf:
                sr = wf.getframerate()
                sw = wf.getsampwidth()
                ch = wf.getnchannels()
                if sr != SAMPLE_RATE or sw != 2 or ch not in (1, 2):
                    raise ValueError(
                        f"再利用WAVの形式が未対応です ({wav_p}): rate={sr} (要{SAMPLE_RATE}), width={sw} (要2), ch={ch}"
                    )
                n_samp = wf.getnframes()
            tts_items.append({"wav": str(wav_p), "samples": n_samp})
        elif tts_mode == "reuse":
            raise FileNotFoundError(f"--tts-mode reuse で必須のWAVが見つかりません: {wav_p}")
        else:
            tts_items.append(synthesize_elevenlabs(ln["text"], wav_p))

    env = build_envelope(
        turn_id=str(script_doc.get("turn_id", "mc-01")),
        seed=int(script_doc.get("seed", 42)),
        next_song_id=str(script_doc.get("next_song_id", "song-02")),
        picked_comment=script_doc.get("picked_comment"),
        lines=clean_lines,
        tts=tts_items,
        render_tier=str(script_doc.get("render_tier", "live_1080p30_hq")),
    )

    # モデル利用可能表情を取得
    avail_exprs = None
    model_rel = base_scene.get("nodes", {}).get(node, {}).get("model")
    if model_rel:
        model_abs = (out_dir / model_rel).resolve()
        if model_abs.is_file():
            avail_exprs = sorted(ExpressionSet(Model(model_abs)).items.keys())

    # 2. 一旦仮展開してドライ音声を合成 -> リップシンク生成
    _, prelim_cue = expand_mc(base_scene, env, node=node, motion_bank=bank, available_expressions=avail_exprs)
    for item, kana in zip(prelim_cue["lines"], kana_list):
        if kana:
            item["kana"] = kana

    dry_wav = out_dir / "mc_dry.wav"
    build_mc_master_wav(prelim_cue, dry_wav, apply_pa=False, include_crowd=False)
    lip_tracks = _build_lip_tracks(dry_wav, prelim_cue, out_dir)

    master_wav = out_dir / "mc_master.wav"
    build_mc_master_wav(prelim_cue, master_wav, apply_pa=apply_pa, include_crowd=False)

    # 3. 本展開 + Opus フルチューニング choreo コンパイル
    scene_doc, cue_sheet = expand_mc(
        base_scene,
        env,
        node=node,
        lip_tracks=lip_tracks,
        audio_file=master_wav.name,
        motion_bank=bank,
        available_expressions=avail_exprs,
    )
    if render_samples is not None:
        scene_doc["samples"] = int(render_samples)

    choreo_doc = compile_mc_choreo(cue_sheet, out_dir)
    choreo_path = out_dir / "mc_choreo.json"
    choreo_path.write_text(json.dumps(choreo_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    scene_doc["nodes"][node]["choreo"] = choreo_path.name

    raw_scene_path = out_dir / "mc_scene_raw.json"
    raw_scene_path.write_text(json.dumps(scene_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 4. Performance IR（セグメント種別減衰＋発話前吸気＋口パク保護）適用
    applied = apply_mc_performance(
        dry_wav,
        raw_scene_path,
        cue_sheet,
        node=node,
        out_dir=out_dir / "perf",
    )
    final_scene_path = Path(applied["scene"]).resolve()

    # 5. Opus PDCA 自動監査
    audit = audit_mc_scene(final_scene_path, node=node)
    if audit_crops_dir is not None:
        audit["crops"] = render_audit_crops(final_scene_path, audit, audit_crops_dir)
    (out_dir / "mc_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    result = {
        "scene": str(final_scene_path),
        "choreo": str(choreo_path),
        "master_wav": str(master_wav),
        "audit": audit,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    # 6. 任意で最終 MP4 レンダリング
    if render_mp4 is not None:
        t_ren = time.perf_counter()
        scene = Scene(final_scene_path)
        scene.bake_springs_in_memory()
        seg_mov = out_dir / "mc_segment.mov"
        render_scene_to_mov(scene, master_wav, seg_mov, bitrate="6M")
        mp4_path = Path(render_mp4).resolve()
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        w, h = scene.doc["resolution"]
        stream_segments([seg_mov], mp4_path, width=w, height=h, video_bitrate="6M")
        result["mp4"] = str(mp4_path)
        result["render_sec"] = round(time.perf_counter() - t_ren, 2)

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-scene", type=Path, required=True)
    parser.add_argument("--motion-bank", type=Path, required=True)
    parser.add_argument("--script", type=Path, required=True, help="MC台本JSON (lines/picked_comment/seed等)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--node", default="sophia")
    parser.add_argument("--tts-mode", choices=("reuse_or_elevenlabs", "reuse", "dummy"), default="reuse_or_elevenlabs")
    parser.add_argument("--out-mp4", type=Path, default=None)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--audit-crops", type=Path, default=None)
    args = parser.parse_args()

    script_doc = json.loads(args.script.read_text(encoding="utf-8"))
    rep = build_mc_turn(
        base_scene_path=args.base_scene,
        motion_bank_path=args.motion_bank,
        script_doc=script_doc,
        out_dir=args.out_dir,
        node=args.node,
        tts_mode=args.tts_mode,
        render_mp4=args.out_mp4,
        render_samples=args.samples,
        audit_crops_dir=args.audit_crops,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
