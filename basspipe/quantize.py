"""节奏量化: 用鼓轨(或混音)做节拍追踪, 把音符对齐到 16 分音符网格。"""
from __future__ import annotations

import numpy as np


def detect_beats(y, sr, tempo_range=(50.0, 200.0)):
    """librosa 节拍追踪。返回 (tempo_bpm, beat_times_秒)。"""
    import librosa
    tempo, beats = librosa.beat.beat_track(
        y=y, sr=sr, units="time", trim=False, start_bpm=120.0)
    if np.ndim(tempo) > 0:
        tempo = float(np.asarray(tempo).item()) if tempo.size else 120.0
    return float(tempo), np.asarray(beats, dtype=float)


def beat_grid(beats, duration: float, tempo: float,
              subdivisions: int = 4, swing: float = 0.0) -> np.ndarray:
    """由节拍时刻构造细分网格(默认每拍 4 个 16 分), 前后按标称速度外推。

    swing: 摇摆比例 (0=直线, 0.33=经典 2:1 摇摆)。
    摇摆只作用于 16 分网格: 每拍内 4 个 16 分位置变为
    [0, 1/4, (1+swing)/2, (1+swing)/2 + 1/4]。
    """
    if subdivisions == 4 and swing > 0:
        fracs = np.array([0.0, 0.25, 0.5 * (1 + swing), 0.5 * (1 + swing) + 0.25])
    else:
        fracs = np.arange(subdivisions) / subdivisions
    step = 60.0 / tempo / subdivisions
    grid_parts = []
    for a, b in zip(beats[:-1], beats[1:]):
        if b - a > 1e-6:
            grid_parts.append(a + (b - a) * fracs)
    if not grid_parts:
        return np.arange(0.0, max(duration, step), step)
    grid = np.concatenate(grid_parts)

    front = []
    t = grid[0] - step
    while t >= -1e-9:
        front.append(t)
        t -= step
    front = np.asarray(front[::-1])

    back = []
    t = grid[-1] + step
    while t < duration + 1e-9:
        back.append(t)
        t += step
    grid = np.concatenate([front, grid, np.asarray(back)])
    return np.unique(grid)


def quantize_notes(notes, grid, min_slots: int = 1,
                   snap_tol: float = 0.3) -> list:
    """把音符吸附到网格点, 但保留远离子网格的音符原始位置。

    snap_tol: 离最近网格点超过该比例(相对局部格宽)的音符不吸附,
    保留原始时间, 避免把切分/摇摆/自由律动的音符拉变形。
    """
    if len(grid) == 0:
        return [dict(n) for n in notes]
    cell = np.median(np.diff(grid))
    out = []
    for n in notes:
        q = dict(n)
        q["onset_raw"] = n["onset"]
        q["offset_raw"] = n["offset"]
        qi = int(np.argmin(np.abs(grid - n["onset"])))
        d_onset = abs(grid[qi] - n["onset"])
        # 偏移: 找 onset 之后最近的网格点
        cand = grid[qi + min_slots:]
        if len(cand) == 0:
            q["offset"] = q["onset"] + max(cell, 0.05)
        else:
            j = int(np.argmin(np.abs(cand - n["offset"])))
            q["offset"] = float(cand[j])
            if not (abs(cand[j] - n["offset"]) <= snap_tol * cell and
                    q["offset"] > q["onset"] + cell * 0.25):
                # 偏移离网格太远: 保留原始时长, 避免时值被拉变形
                q["offset"] = max(n["offset"], q["onset"] + 0.02)
        if d_onset <= snap_tol * cell:
            q["onset"] = float(grid[qi])
        q["duration"] = q["offset"] - q["onset"]
        out.append(q)
    return out
