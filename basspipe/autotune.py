"""自动调参: 用不同方法/threshold 分析同一首歌, 重建 bassline,
与提取的贝司轨比较, 自动保留最优方案并记录。

昂贵步骤 (分离/音高追踪/节拍) 只做一次, 只重跑轻量的
切分参数 → 量化 → 精修 → 对比, 因此扫描 12 组参数只需多花几秒。
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from . import separate, transcribe, quantize, midi_out, render, refine, compare, tab_out


def _dedup(notes):
    out = []
    for n in notes:
        if out and abs(n["onset"] - out[-1]["onset"]) < 1e-6 \
                and n["midi"] == out[-1]["midi"]:
            out[-1]["offset"] = max(out[-1]["offset"], n["offset"])
        else:
            out.append(n)
    return out


def tune(input_path, outdir="out_tuned", device="auto", model="htdemucs",
         fmin=40.0, fmax=400.0, note_min=24, note_max=80,
         min_note_s=0.06, separate_flag=True, tracker="pyin",
         bpm_override=None, snap_tols=(0.0, 0.3, 1.0),
         grids=(16, 32), refine_opts=(True, False)):
    """扫描参数组合, 返回 (best_variant, report_rows, paths)。"""
    t0 = time.time()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    inp = Path(input_path)

    def log(msg):
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    # ---- 1) 昂贵步骤只做一次 ----------------------------------------
    if separate_flag:
        log(f"分离音源 (Demucs/{model}) ...")
        stems = separate.separate(inp, outdir, device=device,
                                  model_name=model)
        bass_path = stems["bass"]
    else:
        bass_path = inp

    log(f"音高追踪 ({tracker}) ...")
    f0, conf, sr, hop = transcribe.track_pitch(
        str(bass_path), fmin=fmin, fmax=fmax, device=device,
        return_periodicity=True, tracker=tracker)
    audio, a_sr = transcribe.load_audio(str(bass_path))
    audio_np = np.asarray(audio).reshape(-1)
    rms = transcribe._frame_rms(audio_np, a_sr, hop)
    onsets, strengths = refine.detect_onsets(audio_np, a_sr, f0, hop)
    log(f"共 {len(onsets)} 个音头参照")

    # 基础音符 (与调参无关的步骤, 只算一次)
    base_notes = transcribe.segment_notes(
        f0, conf, audio_np, sr, hop, min_note_s=min_note_s)
    base_notes = [n for n in base_notes
                  if note_min <= n["midi"] <= note_max
                  and n["freq"] > fmin * 1.005]
    log(f"基础音符 {len(base_notes)} 个")

    # 节拍 (一次), 网格随 grid/swing 参数变化
    beat_times = None
    tempo = bpm_override or 120.0
    if not bpm_override:
        import librosa as _lb
        y, y_sr = _lb.load(str(inp), sr=22050, mono=True)
        tempo, beats = quantize.detect_beats(y, y_sr)
        if len(beats) >= 3:
            med_iv = float(np.median(np.diff(beats)))
            if 0.15 < med_iv < 1.5:
                tempo = 60.0 / med_iv
        beat_times = beats
        log(f"节拍: {tempo:.1f} BPM, {len(beats)} 拍")
    duration = len(audio_np) / a_sr

    # ---- 2) 扫描参数组合 --------------------------------------------
    report = []
    best = None
    n_combo = len(snap_tols) * len(grids) * len(refine_opts)
    for snap_tol in snap_tols:
        for grid in grids:
            for use_refine in refine_opts:
                variants = [dict(snap_tol=snap_tol, grid=grid,
                                 refine=use_refine, swing=0.0)]
                # 摇摆变体只在直线 16 分网格下添加
                if grid == 16 and snap_tol == 0.3:
                    variants.append(dict(snap_tol=snap_tol, grid=grid,
                                         refine=use_refine, swing=0.33))
                for v in variants:
                    grid_times = quantize.beat_grid(
                        beats, duration, tempo,
                        subdivisions=max(2, v["grid"] // 4),
                        swing=v["swing"]) if beat_times is not None else None
                    notes = [dict(n) for n in base_notes]
                    if grid_times is not None:
                        notes = quantize.quantize_notes(
                            notes, grid_times, snap_tol=v["snap_tol"])
                        notes = _dedup(notes)
                    if v["refine"]:
                        notes = refine.refine_notes(
                            notes, onsets, strengths, f0, rms, sr, hop)
                        notes = [n for n in notes
                                 if n["freq"] > fmin * 1.005]
                    metrics = compare.notes_vs_audio(
                        notes, audio_np, sr, f0, hop)
                    row = dict(v, **metrics, n_notes=len(notes))
                    report.append(row)
                    tag = (f"snap={v['snap_tol']} grid={v['grid']} "
                           f"refine={int(v['refine'])} swing={v['swing']}")
                    log(f"[{len(report):2d}/{n_combo + 2}] {tag} "
                        f"F1={metrics['onset_f1']:.3f} "
                        f"pitch={metrics['pitch_match']:.2f} "
                        f"corr={metrics['env_corr']:.2f} "
                        f"score={metrics['score']:.3f}")
                    if best is None or metrics["score"] > best[0]:
                        best = (metrics["score"], dict(v), notes)

    # ---- 3) 保留最优并输出 ------------------------------------------
    score, v, notes = best
    # 最优也要过一遍量化对齐 (若未量化)
    best_notes = notes
    best_notes = [n for n in best_notes
                  if note_min <= n["midi"] <= note_max
                  and n["freq"] > fmin * 1.005]
    for n in best_notes:
        sf_map = tab_out.midi_to_fret(n["midi"])
        n["string"] = sf_map[0] if sf_map else ""
        n["fret"] = sf_map[1] if sf_map else None
        n["note_name"] = tab_out.midi_name(n["midi"])

    notes_csv = outdir / "notes.csv"
    with open(notes_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "onset", "offset", "duration", "onset_raw", "offset_raw",
            "midi", "freq", "note_name", "velocity", "string", "fret"],
            extrasaction="ignore")
        w.writeheader()
        for n in best_notes:
            n.setdefault("duration", n["offset"] - n["onset"])
        w.writerows(best_notes)

    midi_path = midi_out.write_midi(
        best_notes, str(outdir / "bass.mid"), bpm=tempo,
        beat_times=(None if bpm_override else beat_times))
    r_path, _, _, _ = render.render_midi(
        str(midi_path), str(outdir / "bass_rendered.wav"))

    from . import tab_out as _to
    slot_dur = 60.0 / tempo / max(2, v["grid"] // 4)
    tab_text = _to.notes_to_tab(
        best_notes, slot_dur=slot_dur, slots_per_bar=v["grid"],
        title=f"Bass Tab (tuned) — {inp.name} ({tempo:.1f} BPM)")
    (outdir / "bass.tab.txt").write_text(tab_text, encoding="utf-8")

    # 调参报告
    rep_csv = outdir / "tuning_report.csv"
    fieldnames = ["snap_tol", "grid", "refine", "swing", "n_notes",
                  "onset_recall", "onset_precision", "onset_f1",
                  "onset_err_ms", "pitch_match", "env_corr", "score"]
    with open(rep_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(report, key=lambda r: -r["score"]))
    (outdir / "tuning_best.txt").write_text(
        f"BEST: snap_tol={v['snap_tol']} grid={v['grid']} "
        f"refine={v['refine']} swing={v['swing']}\n"
        f"score={score:.4f}\n", encoding="utf-8")

    log(f"最优方案: snap_tol={v['snap_tol']} grid={v['grid']} "
        f"refine={v['refine']} swing={v['swing']} score={score:.4f}")
    log(f"报告: {rep_csv}")
    return best, report, dict(
        midi=str(midi_path), notes_csv=str(notes_csv),
        render=str(r_path), tab=str(outdir / "bass.tab.txt"))
