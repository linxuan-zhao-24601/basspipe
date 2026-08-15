"""重建 bassline 与分离贝司轨的相似度对比指标。

用于自动调参时评价"重建的 MIDI/音频"和"提取的 bass.wav"有多接近:
  - onset_f1: 音头匹配 F1 (节奏准确性)
  - pitch_match: 音符音高 vs 贝司轨 f0 的准确率
  - env_corr: 音头包络相关度 (你问的"相关度", Pearson 相关)
  - score: 综合得分 = 0.5*onset_f1 + 0.3*pitch_match + 0.2*env_corr
"""
from __future__ import annotations

import numpy as np
import librosa

from . import refine


def notes_vs_audio(notes, audio_np: np.ndarray, sr: int, f0: np.ndarray,
                   hop: int, tol: float = 0.09):
    """对比音符列表(将渲染) 与 贝司轨音频。

    notes: [{onset, offset, midi, ...}, ...] (渲染将使用的音符)
    audio_np: 贝司轨 16k 单声道; f0/hop: 该轨的 pYIN 结果。
    """
    hop_s = hop / sr
    note_onsets = np.asarray(sorted(float(n["onset"]) for n in notes),
                             dtype=float)

    # ---- 参照音头 (与精修同款: f0 有声性过滤) ----
    ref_onsets, _ = refine.detect_onsets(audio_np, sr, f0, hop)
    if len(ref_onsets) == 0 or len(note_onsets) == 0:
        return dict(onset_recall=0.0, onset_precision=0.0, onset_f1=0.0,
                    onset_err_ms=float("nan"), pitch_match=0.0,
                    env_corr=0.0, score=0.0)

    # ---- 音头匹配 ----
    matched = 0
    used = set()
    errs = []
    for ro in ref_onsets:
        d = np.abs(note_onsets - ro)
        j = int(np.argmin(d))
        if d[j] <= tol and j not in used:
            matched += 1
            used.add(j)
            errs.append(float(d[j]))
    recall = matched / len(ref_onsets)
    precision = matched / len(note_onsets)
    f1 = (2 * recall * precision / (recall + precision)
          if recall + precision else 0.0)
    mean_err = float(np.mean(errs)) if errs else float("nan")

    # ---- 音高准确率: 音符 midi vs 该时刻贝司轨 f0 ----
    ok = 0
    checked = 0
    for n in notes:
        k0 = int(n["onset"] / hop_s)
        k1 = min(len(f0), k0 + int(0.12 / hop_s))
        seg = f0[k0:k1]
        seg = seg[~np.isnan(seg)]
        if len(seg) < 2:
            continue
        checked += 1
        ref_midi = 12 * np.log2(float(np.median(seg)) / 440.0) + 69
        if abs(ref_midi - n["midi"]) <= 1.0:
            ok += 1
    pitch = ok / max(1, checked)

    # ---- onset 包络相关度 ----
    env = librosa.onset.onset_strength(
        y=audio_np.astype(np.float32), sr=sr, hop_length=hop,
        aggregate=np.median)
    imp = np.zeros_like(env)
    for n in notes:
        k = int(n["onset"] / hop_s)
        if 0 <= k < len(imp):
            imp[k] = 1.0
    imp = np.convolve(imp, np.ones(3) / 3, mode="same")
    if np.std(env) < 1e-9 or np.std(imp) < 1e-9:
        env_corr = 0.0
    else:
        env_corr = float(np.corrcoef(env, imp)[0, 1])

    # ---- 综合得分 ----
    err_penalty = 0.0 if np.isnan(mean_err) else min(1.0, mean_err / 0.15)
    score = (0.5 * f1 + 0.3 * pitch + 0.2 * max(0.0, env_corr)
             - 0.05 * err_penalty)
    return dict(onset_recall=recall, onset_precision=precision,
                onset_f1=f1, onset_err_ms=mean_err * 1000,
                pitch_match=pitch, env_corr=env_corr, score=score)
