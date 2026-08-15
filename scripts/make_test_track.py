"""合成一首带伴奏的测试曲(含已知贝司旋律=基准真值), 用于端到端验证管线。

输出:
    examples/test_song.wav
    examples/test_song.mp3
    examples/test_song_groundtruth.csv

贝司旋律 (每小节 4 拍):
    根音 ×2(8分) | 五音 ×2(8分) | 根音(四分) | 八度(8分)+五音(8分)
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
BPM = 120
BEAT = 60.0 / BPM


def midi_to_freq(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


def note_synth(freq, dur, sr=SR, amp=0.55):
    """简易电贝司音色: 泛音叠加 + 拨弦式快衰减包络 + 温和饱和。
    快衰减让同音高重复音之间出现能量凹陷, 便于转录算法识别重新击弦。"""
    n = max(1, int(dur * sr))
    t = np.arange(n) / sr
    env = np.minimum(1.0, t / 0.004) * np.exp(-t * 4.0)
    sig = np.zeros(n)
    for h, a in [(1, 1.0), (2, 0.5), (3, 0.32), (4, 0.18),
                 (5, 0.10), (6, 0.06), (7, 0.04)]:
        sig += a * np.sin(2 * np.pi * freq * h * t + 0.1 * h)
    sig = np.tanh(sig * 1.6)
    return (sig * env * amp).astype(np.float32)


def kick(dur=0.22, sr=SR, amp=0.9):
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = 110 * np.exp(-t * 22) + 45
    ph = 2 * np.pi * np.cumsum(f) / sr
    return (np.sin(ph) * np.exp(-t * 9) * amp).astype(np.float32)


def snare(dur=0.16, sr=SR, amp=0.55):
    n = int(dur * sr)
    t = np.arange(n) / sr
    noise = np.random.default_rng(7).standard_normal(n)
    noise = np.diff(noise, prepend=0)  # 高通
    return (noise * np.exp(-t * 28) * amp).astype(np.float32)


def hat(dur=0.05, sr=SR, amp=0.22):
    n = int(dur * sr)
    t = np.arange(n) / sr
    noise = np.random.default_rng(11).standard_normal(n)
    noise = np.diff(noise, prepend=0)
    return (noise * np.exp(-t * 90) * amp).astype(np.float32)


def strum(freqs, t0, dur_beats, sr=SR, amp=0.16):
    """吉他和弦扫弦: 三个音 30ms 错开。频率 ≥ G3, 不干扰贝司低音区。
    返回相对小节起始的缓冲区, 由调用方混入正确位置。"""
    out = np.zeros(int((dur_beats * BEAT + 0.2) * sr))
    for k, f in enumerate(freqs):
        sig = note_synth(f, dur_beats * BEAT, sr=sr, amp=amp * 0.6)
        start = int(k * 0.03 * sr)
        end = min(len(out), start + len(sig))
        out[start:end] += sig[:end - start]
    return out


def bar_bass_notes(root, bar_idx):
    """一小节的贝司音符: [(起始拍, 时值拍, midi), ...]"""
    return [
        (0.0, 0.5, root),
        (0.5, 0.5, root),
        (1.0, 0.5, root + 7),
        (1.5, 0.5, root + 7),
        (2.0, 1.0, root),
        (3.0, 0.5, root + 12),
        (3.5, 0.5, root + 7),
    ]


def main():
    out_dir = Path(__file__).resolve().parent.parent / "examples"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 16 小节根音进行: E A D G × 2 → E A C D → E A G A
    roots = ([28, 33, 38, 43] * 2) + [28, 33, 36, 38, 28, 33, 43, 33]

    total = len(roots) * 4.0 * BEAT + 1.0
    mix = np.zeros(int(total * SR), dtype=np.float32)

    gt = []
    for b, root in enumerate(roots):
        t_bar = b * 4.0 * BEAT
        for beat, dur, midi in bar_bass_notes(root, b):
            freq = midi_to_freq(midi)
            sig = note_synth(freq, dur * BEAT)
            t_on = t_bar + beat * BEAT
            start = int(t_on * SR)
            end = min(len(mix), start + len(sig))
            mix[start:end] += sig[:end - start]
            gt.append((t_on, t_on + dur * BEAT, midi))

        # 鼓 (beat 单位为拍: 0.5 拍 = 0.25s)
        for beat in (0.0, 2.0):
            s = int((t_bar + beat * BEAT) * SR)
            e = min(len(mix), s + len(kick()))
            mix[s:e] += kick()[:e - s]
        for beat in (1.0, 3.0):
            s = int((t_bar + beat * BEAT) * SR)
            e = min(len(mix), s + len(snare()))
            mix[s:e] += snare()[:e - s]
        for k in range(8):
            s = int((t_bar + k * 0.5 * BEAT) * SR)
            e = min(len(mix), s + len(hat()))
            mix[s:e] += hat()[:e - s]

        # 吉他和弦 (根音+八度, 大三/小三)
        third = 3 if root in (33, 38, 43) else 4  # 小调根音用小三度
        ch = strum([root + 12, root + 12 + third, root + 19],
                   t_bar, 4.0, amp=0.14)
        e = min(len(mix), int(t_bar * SR) + len(ch))
        mix[int(t_bar * SR):e] += ch[:e - int(t_bar * SR)]

    # 母带: 软削波 + 归一化
    mix = np.tanh(mix * 1.1)
    mix = mix / (np.max(np.abs(mix)) + 1e-9) * 0.92

    wav_path = out_dir / "test_song.wav"
    sf.write(str(wav_path), mix, SR)

    # 用 imageio-ffmpeg 自带的 ffmpeg 编码 mp3 (同时验证 mp3 解码链路)
    mp3_path = out_dir / "test_song.mp3"
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        import subprocess
        subprocess.run([ff, "-y", "-i", str(wav_path), "-b:a", "192k",
                        str(mp3_path)], check=True,
                       capture_output=True)
    except Exception as e:  # noqa: BLE001
        print(f"mp3 编码失败(仅保留 wav): {e}")

    gt_path = out_dir / "test_song_groundtruth.csv"
    with open(gt_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["onset", "offset", "midi"])
        for onset, offset, midi in sorted(gt):
            w.writerow([f"{onset:.3f}", f"{offset:.3f}", midi])

    print(f"wav: {wav_path}")
    print(f"mp3: {mp3_path} (存在: {mp3_path.exists()})")
    print(f"ground truth: {gt_path} ({len(gt)} 个音符)")


if __name__ == "__main__":
    sys.exit(main())
