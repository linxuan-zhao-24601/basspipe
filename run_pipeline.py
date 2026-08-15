"""basspipe CLI: 音频 → 贝司谱 / MIDI。

用法示例:
    python run_pipeline.py song.mp3 -o out
    python run_pipeline.py song.mp3 -o out --plot --keep-stems
    python run_pipeline.py bass.wav -o out --no-separate
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

from basspipe import (separate, transcribe, quantize, midi_out, tab_out,
                      render, refine, autotune)

# 无论从控制台、管道还是 R 调用, 都用 UTF-8 输出(避免中文日志在 cp1252 下崩溃)
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


CSV_FIELDS = ["onset", "offset", "duration", "onset_raw", "offset_raw",
              "midi", "freq", "note_name", "velocity", "string", "fret"]


def _dedup_quantized(notes):
    """合并量化后落在同一网格起点、且音高相同的重复音符
    (切分片段/重复检测产生两个碎片, 量化到同一格时应合并)。"""
    if not notes:
        return notes
    out = [dict(notes[0])]
    for n in notes[1:]:
        p = out[-1]
        if abs(n["onset"] - p["onset"]) < 1e-6 and n["midi"] == p["midi"]:
            p["offset"] = max(p["offset"], n["offset"])
            p["duration"] = p["offset"] - p["onset"]
        else:
            out.append(dict(n))
    return out


def load_audio_mono(path: str, sr: int = 22050):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y, sr


def run(input_path, outdir="out", device="auto", model="htdemucs",
        hop_ms=10.0, fmin=40.0, fmax=400.0, note_min=24, note_max=80,
        quantize_flag=True, grid=16, bpm_override=None, make_plot=False,
        keep_stems=False, min_note_s=0.06, separate_flag=True,
        tracker="pyin", render_flag=True, swing=0.0, snap_tol=0.3,
        refine_flag=True):
    t0 = time.time()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    inp = Path(input_path)
    if not inp.exists():
        raise FileNotFoundError(inp)

    def log(msg):
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    # ---- 1. 音源分离 -------------------------------------------------
    if separate_flag:
        log(f"分离音源 (Demucs/{model}) ...")
        stems = separate.separate(inp, outdir, device=device,
                                  model_name=model, keep_all=keep_stems)
        bass_path = stems.get("bass")
        drums_path = stems.get("drums")
        if bass_path is None:
            raise RuntimeError("分离结果中没有 bass 轨")
        log(f"贝司轨: {bass_path}")
    else:
        bass_path = inp
        drums_path = None

    # ---- 2. 转录 -----------------------------------------------------
    log(f"音高追踪 ({tracker}, hop={hop_ms}ms) ...")
    f0, conf, sr, hop = transcribe.track_pitch(
        str(bass_path), hop_ms=hop_ms, fmin=fmin, fmax=fmax,
        device=device, return_periodicity=True, tracker=tracker)
    audio, a_sr = transcribe.load_audio(str(bass_path))
    audio_np = np.asarray(audio).reshape(-1)

    log("音符切分 ...")
    notes = transcribe.segment_notes(
        f0, conf, audio_np, sr, hop, min_note_s=min_note_s)
    notes = [n for n in notes if note_min <= n["midi"] <= note_max]
    # 剔除卡在 fmin 下限的伪影 (安静段落 pYIN 会锁到 40.0Hz 输出假音符)
    notes = [n for n in notes if n["freq"] > fmin * 1.005]
    log(f"检测到 {len(notes)} 个音符")

    # ---- 3. 节奏量化 -------------------------------------------------
    tempo = bpm_override
    grid_times = None
    beat_times = None
    if quantize_flag:
        # 节拍追踪始终用完整混音 (Demucs 鼓轨在无鼓段落会相位偏移, 实测偏 21s)
        log("混音节拍追踪 ...")
        y, y_sr = load_audio_mono(str(inp))
        tempo, beats = quantize.detect_beats(y, y_sr)
        # 速度取拍间隔中位数 (比 beat_track 的估值更贴合实际网格)
        if len(beats) >= 3:
            med_iv = float(np.median(np.diff(beats)))
            if 0.15 < med_iv < 1.5:
                tempo = 60.0 / med_iv
        log(f"估计速度: {tempo:.1f} BPM, {len(beats)} 个拍点")
        duration = len(audio_np) / a_sr
        subdivisions = max(2, grid // 4)
        grid_times = quantize.beat_grid(beats, duration, tempo,
                                        subdivisions=subdivisions,
                                        swing=swing)
        notes = quantize.quantize_notes(notes, grid_times, snap_tol=snap_tol)
        notes = _dedup_quantized(notes)
        beat_times = beats
        log(f"量化完成 (网格={grid}分音符, BPM={tempo:.1f}, "
            f"吸附容差={snap_tol:.0%})")
    else:
        tempo = bpm_override or 120.0
        for n in notes:
            n["duration"] = n["offset"] - n["onset"]

    # ---- 3b. 音频参照精修 (对照分离出的贝司轨修正 MIDI) ------------
    if refine_flag:
        onsets, strengths = refine.detect_onsets(audio_np, a_sr, f0, hop)
        n_before = len(notes)
        notes = refine.refine_notes(
            notes, onsets, strengths, f0,
            transcribe._frame_rms(audio_np, a_sr, hop), a_sr, hop)
        # 精修补出的音符同样剔除 fmin 下限伪影
        notes = [n for n in notes if n["freq"] > fmin * 1.005]
        log(f"音频精修: {n_before} → {len(notes)} 音符 "
            f"(音头参照 {len(onsets)} 个)")

    # ---- 4. 标注弦/品位 + 输出 --------------------------------------
    for n in notes:
        sf = tab_out.midi_to_fret(n["midi"])
        n["string"] = sf[0] if sf else ""
        n["fret"] = sf[1] if sf else None
        n["note_name"] = tab_out.midi_name(n["midi"])

    notes_csv = outdir / "notes.csv"
    with open(notes_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(notes)
    log(f"音符表: {notes_csv}")

    midi_path = midi_out.write_midi(
        notes, str(outdir / "bass.mid"), bpm=tempo,
        beat_times=(None if bpm_override else beat_times))
    log(f"MIDI: {midi_path}")

    if render_flag:
        try:
            r_path, r_bpm, r_n, r_dur = render.render_midi(
                str(midi_path), str(outdir / "bass_rendered.wav"))
            log(f"MIDI 渲染: {r_path} ({r_n} 音符, {r_bpm:.1f} BPM, {r_dur:.1f}s)")
        except Exception as e:  # noqa: BLE001
            log(f"MIDI 渲染失败: {e}")

    if notes:
        slot_dur = (grid_times[1] - grid_times[0]) if (quantize_flag and grid_times is not None and len(grid_times) > 1) else None
        if slot_dur is None:
            slot_dur = tab_out.np_median_dur(notes)
        tab_text = tab_out.notes_to_tab(
            notes, slot_dur=slot_dur, title=f"Bass Tab — {inp.name} ({tempo:.1f} BPM)",
            slots_per_bar=grid if quantize_flag else None)
        tab_path = outdir / "bass.tab.txt"
        tab_path.write_text(tab_text, encoding="utf-8")
        log(f"贝司谱: {tab_path}")
    else:
        tab_path = outdir / "bass.tab.txt"
        tab_path.write_text("(没有音符)\n", encoding="utf-8")

    if make_plot:
        plot_path = outdir / "pitch_track.png"
        _make_plot(f0, conf, notes, sr, hop, grid_times, plot_path)
        log(f"音高图: {plot_path}")

    log(f"完成, 共耗时 {time.time() - t0:.1f}s")
    summary = {
        "input": str(inp), "bpm": tempo, "n_notes": len(notes),
        "midi": str(midi_path), "notes_csv": str(notes_csv),
        "tab": str(tab_path),
        "pitch_range": [min((n["midi"] for n in notes), default=0),
                        max((n["midi"] for n in notes), default=0)],
    }
    return summary


def _make_plot(f0, conf, notes, sr, hop, grid_times, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = transcribe._frame_times(len(f0), sr, hop)
    fig, ax = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    ax[0].plot(times, f0, lw=0.8, color="#888")
    ax[0].set_yscale("log")
    ax[0].set_ylim(30, 2000)
    ax[0].set_ylabel("f0 (Hz)")
    ax[0].set_title("Pitch track (CREPE)")
    for n in notes:
        ax[1].add_patch(plt.Rectangle(
            (n["onset"], n["midi"] - 0.4), n["offset"] - n["onset"], 0.8,
            color="#4c72b0", alpha=0.85))
    ax[1].set_ylabel("MIDI note")
    ax[1].set_xlabel("time (s)")
    if grid_times is not None:
        for g in grid_times[::4]:
            ax[1].axvline(g, color="#ddd", lw=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="音频 → 贝司谱 / MIDI (basspipe)")
    ap.add_argument("input", help="歌曲音频 (mp3/wav/... )")
    ap.add_argument("-o", "--outdir", default="out", help="输出目录")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--model", default="htdemucs", help="分离模型")
    ap.add_argument("--no-separate", action="store_true",
                    help="输入已是贝司轨, 跳过分离")
    ap.add_argument("--hop-ms", type=float, default=10.0, help="音高追踪帧长")
    ap.add_argument("--fmin", type=float, default=40.0)
    ap.add_argument("--fmax", type=float, default=400.0)
    ap.add_argument("--tracker", default="pyin", choices=["pyin", "crepe"],
                    help="音高追踪器: pyin(默认,低频准) / crepe(中高频准)")
    ap.add_argument("--note-min", type=int, default=24)
    ap.add_argument("--note-max", type=int, default=80)
    ap.add_argument("--no-quantize", action="store_true", help="不做节奏量化")
    ap.add_argument("--grid", type=int, default=16,
                    help="量化网格: 16=16分音符, 8=8分 ...")
    ap.add_argument("--bpm", type=float, default=None, help="手动指定速度")
    ap.add_argument("--snap-tol", type=float, default=0.3,
                    help="量化吸附容差: 离网格超过该比例的音符保留原始位置")
    ap.add_argument("--swing", type=float, default=0.0,
                    help="摇摆比例: 0=直线(默认), 0.33=经典 2:1 摇摆")
    ap.add_argument("--min-note-s", type=float, default=0.06)
    ap.add_argument("--plot", action="store_true", help="输出音高图 PNG")
    ap.add_argument("--keep-stems", action="store_true", help="保留全部音轨")
    ap.add_argument("--no-render", action="store_true",
                    help="跳过 MIDI→音频渲染 (默认渲染 bass_rendered.wav)")
    ap.add_argument("--no-refine", action="store_true",
                    help="跳过音频参照精修 (默认用分离贝司轨的音头修正 MIDI)")
    ap.add_argument("--tune", action="store_true",
                    help="自动调参: 扫描多组 量化/精修 参数, 重建 bassline, "
                         "与分离贝司轨对比, 自动保留最优方案 "
                         "(输出 tuning_report.csv + tuning_best.txt)")
    args = ap.parse_args(argv)

    if args.tune:
        import sys as _sys
        from basspipe import autotune as _auto
        best, report, paths = _auto.tune(
            args.input, outdir=args.outdir, device=args.device,
            model=args.model, fmin=args.fmin, fmax=args.fmax,
            note_min=args.note_min, note_max=args.note_max,
            min_note_s=args.min_note_s,
            separate_flag=not args.no_separate, tracker=args.tracker,
            bpm_override=args.bpm)
        print("\n=== 最优方案 ===")
        v = best[1]
        print(f"  snap_tol={v['snap_tol']} grid={v['grid']} "
              f"refine={v['refine']} swing={v['swing']} "
              f"score={best[0]:.4f}")
        print("  (完整对比见 outdir/tuning_report.csv, 最优说明见 "
              "outdir/tuning_best.txt)")
        return 0

    summary = run(
        args.input, outdir=args.outdir, device=args.device, model=args.model,
        hop_ms=args.hop_ms, fmin=args.fmin, fmax=args.fmax,
        note_min=args.note_min, note_max=args.note_max,
        quantize_flag=not args.no_quantize, grid=args.grid,
        bpm_override=args.bpm, make_plot=args.plot,
        keep_stems=args.keep_stems, min_note_s=args.min_note_s,
        separate_flag=not args.no_separate, tracker=args.tracker,
        render_flag=not args.no_render, swing=args.swing,
        snap_tol=args.snap_tol, refine_flag=not args.no_refine)
    print("\n=== 摘要 ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
