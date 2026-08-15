"""贝司转录: torchcrepe 逐帧音高追踪 + 基于能量的音符切分。

输入: 干净的贝司轨 wav
输出: 音符列表 [{onset, offset, freq, midi, velocity}, ...]
"""
from __future__ import annotations

import numpy as np
import torch
import torchcrepe


SAMPLE_RATE = 16000  # torchcrepe 模型采样率


def load_audio(path: str):
    """载入音频为模型采样率的单声道。

    用 soundfile + librosa 实现, 不依赖 torchaudio
    (新版 torchaudio 的 load() 需要 torchcodec, 没必要为此多装一个包)。
    """
    import numpy as np
    import soundfile as sf
    import torch

    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        import librosa
        data = librosa.resample(data, orig_sr=sr, target_sr=SAMPLE_RATE)
    # torchcrepe 期望 (通道, 样本) 的 2 维输入
    audio = torch.from_numpy(np.ascontiguousarray(data)).unsqueeze(0)
    return audio, SAMPLE_RATE


def track_pitch(path: str, hop_ms: float = 10.0, fmin: float = 40.0,
                fmax: float = 400.0, device: str = "auto",
                model: str = "full", batch_size: int = 1024,
                return_periodicity: bool = False,
                tracker: str = "pyin"):
    """逐帧音高追踪。返回 (f0_hz, conf|None, sr, hop_samples)。

    tracker:
      - "pyin": librosa.pYIN, 低频(贝司)表现好, 默认
      - "crepe": torchcrepe 神经网络, 中高频更准, 但 50Hz 以下不可靠
    """
    if tracker == "pyin":
        return _track_pyin(path, hop_ms, fmin, fmax, return_periodicity)
    if tracker != "crepe":
        raise ValueError(f"未知音高追踪器: {tracker}")

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    audio, sr = load_audio(path)
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    kw = dict(audio=audio, sample_rate=sr, hop_length=hop, fmin=fmin,
              fmax=fmax, model=model, batch_size=batch_size,
              device=device, pad=True)
    if return_periodicity:
        f0, conf = torchcrepe.predict(return_periodicity=True, **kw)
        return np.asarray(f0).reshape(-1), np.asarray(conf).reshape(-1), sr, hop
    f0 = torchcrepe.predict(**kw)
    return np.asarray(f0).reshape(-1), None, sr, hop


def _track_pyin(path: str, hop_ms: float, fmin: float, fmax: float,
                return_periodicity: bool):
    """librosa.pYIN 逐帧音高追踪 (16kHz 单声道)。

    返回 conf=None: pYIN 的 f0 为 NaN 即表示无音高, 不需要额外置信门限
    (其 voiced_probs 在低频段偏低, 用作门限反而会误杀)。
    """
    import librosa

    sr = SAMPLE_RATE
    audio, _ = load_audio(path)
    y = np.asarray(audio).reshape(-1).astype(np.float64)
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    frame_length = max(2048, 2 * hop)
    f0, _voiced, _probs = librosa.pyin(
        y, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame_length,
        hop_length=hop, fill_na=np.nan)
    return np.asarray(f0, dtype=float), None, sr, hop


def _frame_times(n_frames: int, sr: int, hop: int) -> np.ndarray:
    """每帧的中心时间 (秒)。CREPE 窗长 1024 个采样。"""
    k = np.arange(n_frames, dtype=float)
    return (k * hop + 512.0) / sr


def _frame_rms(audio_np: np.ndarray, sr: int, hop: int, window: int = 256) -> np.ndarray:
    """逐帧 RMS 能量 (与 hop 对齐)。

    window 取 256 样本 (16ms@16k): 足够短以分辨拨弦重新击弦的瞬态,
    足够长以避免帧级噪声抖动。
    """
    n = len(audio_np)
    n_frames = max(1, (n - window) // hop + 1)
    rms = np.zeros(n_frames)
    for i in range(n_frames):
        seg = audio_np[i * hop: i * hop + window]
        if len(seg) > 0:
            rms[i] = np.sqrt(np.mean(seg.astype(np.float64) ** 2))
    return rms


def _make_note(f0, rms, times, i0, i1, sr, hop, min_note_s, vel_range=(30, 115)):
    seg = f0[i0:i1 + 1]
    seg = seg[~np.isnan(seg) & (seg > 0)]
    if len(seg) == 0:
        return None
    freq = float(np.median(seg))
    midi = int(round(12.0 * np.log2(freq / 440.0) + 69.0))
    if not (0 <= midi <= 127):
        return None
    onset = max(0.0, times[i0] - hop / sr / 2.0)
    offset = times[i1] + hop / sr * 1.5
    if offset - onset < min_note_s:
        return None
    r = rms[i0:i1 + 1]
    r = r[~np.isnan(r)]
    if len(r) == 0:
        vel = 80
    else:
        rmax, rmin = float(np.max(r)), float(np.min(r))
        if rmax - rmin > 1e-9:
            vel = int(round(vel_range[0] + (vel_range[1] - vel_range[0]) *
                            (float(np.median(r)) - rmin) / (rmax - rmin)))
        else:
            vel = 80
    vel = max(1, min(127, vel))
    return dict(onset=onset, offset=offset, freq=freq, midi=midi,
                velocity=vel)


def segment_notes(f0, conf, audio_np, sr, hop, min_note_s: float = 0.06,
                  tol_semitones: float = 1.0, conf_min: float = 0.35,
                  energy_percentile: float = 15.0) -> list:
    """把逐帧音高序列切分成音符。

    f0: Hz, NaN/0 表示无音高; conf: 置信度(可 None); audio_np: 波形。

    重新击弦检测用**谱通量峰值** (真实拨弦有锐利频谱瞬态,
    持音的振幅调制不会产生峰值), 避免把持续音切碎。
    """
    import librosa

    f0 = np.asarray(f0, dtype=float)
    rms = _frame_rms(audio_np, sr, hop)
    times = _frame_times(len(f0), sr, hop)
    n = min(len(f0), len(rms))

    # onset 包络峰值 (同 hop 对齐), 用于检测重新击弦
    env = librosa.onset.onset_strength(
        y=audio_np.astype(np.float32), sr=sr, hop_length=hop,
        aggregate=np.median)
    peaks = librosa.util.peak_pick(
        env, pre_max=3, post_max=3, pre_avg=3, post_avg=3,
        delta=0.15, wait=4)
    peak_set = set(int(p) for p in peaks)
    env_floor = 0.25 * float(np.max(env)) if len(env) else 0.0

    valid = ~np.isnan(f0[:n]) & (f0[:n] > 0)
    # 能量门限: 峰值的固定比例。不要用分位数倍数——
    # 密集弹奏(无休止)的贝司轨 RMS 几乎恒定, 分位数门限会误杀全部帧。
    efloor = float(np.max(rms)) * 0.05
    active = rms > efloor
    mask = valid & active
    if conf is not None:
        mask &= np.asarray(conf)[:n] >= conf_min

    notes = []
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        seg_start = i
        prev_f = f0[i]
        for k in range(i + 1, j + 1):
            split = False
            if not np.isnan(f0[k]) and f0[k] > 0:
                cents = 1200.0 * np.log2(f0[k] / prev_f) if prev_f > 0 else 0.0
                if abs(cents) > tol_semitones * 100.0:
                    split = True
                prev_f = f0[k]
            # 同音高重复音: 能量回升且前置凹陷足够深 = 重新击弦
            # (凹陷浅的振幅调制不切, 避免把持续音切碎)
            if not split and k >= 4 and k + 5 <= len(rms) \
                    and rms[k] > rms[k - 1] * 1.3:
                dip = float(np.min(rms[k - 4:k]))
                level = float(np.median(rms[k:k + 5]))
                if level > 1e-9 and dip < 0.55 * level:
                    split = True
            if split:
                note = _make_note(f0, rms, times, seg_start, k - 1,
                                  sr, hop, min_note_s)
                if note:
                    notes.append(note)
                seg_start = k
        note = _make_note(f0, rms, times, seg_start, j, sr, hop, min_note_s)
        if note:
            notes.append(note)
        i = j + 1

    return _merge_same_pitch(notes, gap_max=0.045, rms=rms, hop_s=hop / sr)


def _merge_same_pitch(notes, gap_max: float, rms=None, hop_s=None) -> list:
    """把被小间隙(如跟踪抖动)分开的同音高音符合并。

    关键: 只有当间隙处没有能量凹陷(真·抖动)才合并;
    若有明显凹陷(重新击弦), 则保留为两个音符。
    """
    if len(notes) < 2:
        return notes
    out = [dict(notes[0])]
    for n in notes[1:]:
        p = out[-1]
        if (n["midi"] == p["midi"] and
                n["onset"] - p["offset"] <= gap_max):
            re_attack = False
            if rms is not None and hop_s is not None:
                # 窗口 ±50ms: 音符报告边界与真实音头位置有偏移, 窗口需够宽
                i0 = max(0, int((p["offset"] - 5 * hop_s) / hop_s))
                i1 = min(len(rms), int((n["onset"] + 5 * hop_s) / hop_s) + 1)
                span = rms[i0:i1]
                if len(span) >= 3:
                    re_attack = float(np.min(span)) < 0.5 * float(np.max(span))
            if not re_attack:
                p["offset"] = n["offset"]
                continue
        out.append(dict(n))
    return out
