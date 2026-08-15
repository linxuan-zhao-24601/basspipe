"""音频参照精修: 用分离出的贝司轨 (bass.wav) 作为地面真值修正转录音符。

这是"对照分离出的 bass 改 midi"的实现:
  1) 对齐: 音符起点对齐到 bass.wav 检测出的真实音头
  2) 切分: 音符内部若存在真实音头(如同音高的 3/16+1/16 被合并),
           在音头处切开
  3) 补漏: 音频有音头但转录缺音符时, 用当时的 f0 补出新音符
"""
from __future__ import annotations

import numpy as np
import librosa


def detect_onsets(audio_np: np.ndarray, sr: int, f0: np.ndarray, hop: int,
                  delta: float = 0.10, wait: int = 4, tol: float = 0.09):
    """检测贝司音头: onset 包络 + 峰选 + f0 有声性过滤。

    返回 (times, strengths): 音头时刻与谱通量强度
    (强度用于区分真实拨弦与弱串音/瞬态)。
    """
    env = librosa.onset.onset_strength(
        y=audio_np.astype(np.float32), sr=sr, hop_length=hop,
        aggregate=np.median)
    peaks = librosa.util.peak_pick(
        env, pre_max=3, post_max=3, pre_avg=3, post_avg=3,
        delta=delta, wait=wait)
    times = librosa.frames_to_time(peaks, sr=sr, hop_length=hop)
    good_t, good_s = [], []
    n_per_win = max(1, int(0.12 / (hop / sr)))  # 快速段 pYIN 锁音稍慢
    for i, t in enumerate(times):
        k0 = int(t / (hop / sr))
        win = f0[k0:k0 + n_per_win]
        if len(win) and np.any(~np.isnan(win)):
            good_t.append(t)
            good_s.append(float(env[peaks[i]]))
    return np.asarray(good_t, dtype=float), np.asarray(good_s, dtype=float)


def _is_strong_onset(t, strengths, onsets, frac: float = 0.3,
                     window_s: float = 0.6) -> bool:
    """音头 t 的谱通量强度是否达到局部峰值的一定比例 (真实拨弦特征)。"""
    if len(onsets) == 0:
        return True
    d = np.abs(onsets - t)
    local = onsets[d <= window_s]
    if len(local) == 0:
        return True
    j = int(np.argmin(d))
    s = strengths[j]
    return s >= frac * float(np.max(strengths[d <= window_s])) if len(strengths[d <= window_s]) else True


def refine_notes(notes, onsets, strengths, f0, rms, sr, hop,
                 tol: float = 0.09, min_dur: float = 0.07):
    """用音头修正音符: 切分内部音头 → 对齐起点 → 补漏 → 去重。"""
    if len(onsets) == 0:
        return notes
    hop_s = hop / sr

    # ---- 1) 内部音头切分 (仅强谱通量峰值才切) ----------------------
    out = []
    for n in notes:
        lo = n["onset"] + 0.03
        hi = n["offset"] - 0.03
        inside = onsets[(onsets > lo) & (onsets < hi)]
        inside = [t for t in inside if _is_strong_onset(t, strengths, onsets)]
        if len(inside) == 0:
            out.append(dict(n))
            continue
        bounds = [n["onset"]] + list(inside) + [n["offset"]]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < min_dur:
                continue
            k0 = max(0, int(a / hop_s))
            k1 = max(k0 + 1, min(len(f0), int(b / hop_s) + 1))
            fseg = f0[k0:k1]
            fseg = fseg[~np.isnan(fseg)]
            if len(fseg):
                freq = float(np.median(fseg))
                midi = int(round(12 * np.log2(freq / 440.0) + 69))
            else:
                freq, midi = n["freq"], n["midi"]
            out.append(dict(onset=a, offset=b, freq=freq, midi=midi,
                            velocity=n["velocity"]))

    # ---- 2) 起点对齐到最近音头 --------------------------------------
    for n in out:
        d = np.abs(onsets - n["onset"])
        j = int(np.argmin(d))
        if d[j] <= tol:
            n["onset"] = float(onsets[j])

    # ---- 3) 补漏 ----------------------------------------------------
    covered = [n["onset"] for n in out]
    for idx, t in enumerate(onsets):
        if any(abs(t - c) <= tol for c in covered):
            continue
        if not _is_strong_onset(t, strengths, onsets):
            continue
        k0 = int(t / hop_s)
        k1 = min(len(f0), k0 + int(0.12 / hop_s))
        fseg = f0[k0:k1]
        fseg = fseg[~np.isnan(fseg)]
        if len(fseg) < 3:
            continue
        freq = float(np.median(fseg))
        midi = int(round(12 * np.log2(freq / 440.0) + 69))
        if not (24 <= midi <= 80):
            continue
        # 时长: 到下一个音头, 且不超过 f0 有声段
        nxt = onsets[onsets > t + 0.02]
        end = float(nxt[0]) if len(nxt) else t + 0.25
        voiced = ~np.isnan(f0[k0:])
        if voiced.any():
            stops = np.flatnonzero(~voiced)
            if len(stops):
                end = min(end, t + (stops[0] + 1) * hop_s)
        end = max(end, t + min_dur)
        rseg = rms[k0:k1]
        vel = int(np.clip(30 + 80 * (float(np.median(rseg)) /
                                     max(float(np.max(rms)), 1e-9)), 1, 127))
        out.append(dict(onset=float(t), offset=end, freq=freq, midi=midi,
                        velocity=vel))
        covered.append(float(t))

    # ---- 4) 排序 + 时值钳制 ----------------------------------------
    out.sort(key=lambda x: x["onset"])
    prev_end = 0.0
    cleaned = []
    for n in out:
        n["offset"] = max(n["offset"], n["onset"] + min_dur)
        if n["onset"] < prev_end - 0.01:
            n["onset"] = prev_end
            n["offset"] = max(n["offset"], n["onset"] + min_dur)
        cleaned.append(n)
        prev_end = max(prev_end, n["offset"])
    # 时值精确填充: 后一音起点即前一音终点 (无间隙 legato),
    # 保证 4:3:1 这类时值关系正确
    for k in range(len(cleaned) - 1):
        a, b = cleaned[k], cleaned[k + 1]
        if a["offset"] > b["onset"]:
            a["offset"] = b["onset"]
        if a["offset"] - a["onset"] < min_dur:
            a["offset"] = a["onset"] + min_dur

    # ---- 5) 同起点同音高去重 ----------------------------------------
    dedup = []
    for n in cleaned:
        if dedup and abs(n["onset"] - dedup[-1]["onset"]) < 1e-6 \
                and n["midi"] == dedup[-1]["midi"]:
            dedup[-1]["offset"] = max(dedup[-1]["offset"], n["offset"])
        else:
            dedup.append(n)
    return dedup
