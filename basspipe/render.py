"""MIDI → 音频渲染: 把转录的贝司 MIDI 重新合成为音频, 用于与分离轨对比。

用法:
    python -m basspipe.render out/bass.mid -o out/bass_rendered.wav
"""
from __future__ import annotations

import argparse
import sys

import mido
import numpy as np
import soundfile as sf

SR = 44100


def _note_tone(freq: float, dur: float, sr: int = SR,
               vel: int = 90, amp: float = 0.9) -> np.ndarray:
    """电贝司风格音色: 泛音叠加 + 拨弦式包络 + 温和饱和。"""
    n = max(1, int(dur * sr))
    t = np.arange(n) / sr
    env = np.minimum(1.0, t / 0.003) * np.exp(-t * 3.2)
    sig = np.zeros(n)
    for h, a in [(1, 1.0), (2, 0.5), (3, 0.33), (4, 0.18),
                 (5, 0.10), (6, 0.06), (7, 0.04)]:
        sig += a * np.sin(2 * np.pi * freq * h * t)
    sig = np.tanh(sig * 1.4) * env
    v = np.clip(vel / 127.0, 0.1, 1.0)
    return sig * (0.25 + 0.6 * v) * amp


def _tempo_segments(mid: mido.MidiFile):
    """解析 MIDI 中的节拍图谱 → [(start_tick, sec_per_tick), ...]。"""
    tpb = mid.ticks_per_beat
    default_spt = 60.0 / (120.0 * tpb)
    segs = []
    for track in mid.tracks:
        t = 0
        for msg in track:
            t += msg.time
            if msg.type == "set_tempo":
                segs.append((t, msg.tempo / tpb / 1_000_000.0))
    if not segs:
        segs = [(0, default_spt)]
    segs.sort(key=lambda s: s[0])
    # 合并相同 start_tick 的重复事件, 保证单调
    merged = [segs[0]]
    for s in segs[1:]:
        if s[0] == merged[-1][0]:
            merged[-1] = s
        else:
            merged.append(s)
    return merged


def _tick_to_sec(segs, tick: float) -> float:
    """按分段 tempo 把绝对 tick 换算为秒。"""
    total = 0.0
    for k, (s_tick, spt) in enumerate(segs):
        nxt = segs[k + 1][0] if k + 1 < len(segs) else float("inf")
        if tick <= s_tick:
            break
        total += (min(tick, nxt) - s_tick) * spt
        if tick <= nxt:
            break
    return total


def midi_events(midi_path: str):
    """解析 MIDI → (bpm, [(start_s, dur_s, midi, vel), ...])。

    bpm 取图谱首段速度; 音符绝对时间按节拍图谱换算, 支持变速歌曲。
    """
    mid = mido.MidiFile(midi_path)
    segs = _tempo_segments(mid)
    bpm = 60.0 / (segs[0][1] * mid.ticks_per_beat)

    active = {}
    notes = []
    for track in mid.tracks:
        t = 0
        for msg in track:
            t += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                active.setdefault(msg.note, []).append((t, msg.velocity))
            elif msg.type in ("note_off", "note_on"):
                lst = active.get(msg.note)
                if lst:
                    s_tick, v0 = lst.pop(0)
                    d_tick = t - s_tick
                    if d_tick > 0.02 * mid.ticks_per_beat:  # >20ms
                        s = _tick_to_sec(segs, s_tick)
                        d = _tick_to_sec(segs, t) - s
                        notes.append((s, d, msg.note, v0))
    for note, lst in active.items():
        for s_tick, v0 in lst:
            s = _tick_to_sec(segs, s_tick)
            notes.append((s, 0.4, note, v0))
    notes.sort(key=lambda x: x[0])
    total = max((s + d for s, d, _, _ in notes), default=0.0)
    return bpm, notes, total


def render_midi(midi_path: str, out_path: str, sr: int = SR,
                amp: float = 0.9):
    """渲染 MIDI 为 wav。返回 (out_path, bpm, 音符数, 时长秒)。"""
    bpm, notes, total = midi_events(midi_path)
    if not notes:
        raise ValueError("MIDI 中没有音符")
    mix = np.zeros(int((total + 0.5) * sr) + sr, dtype=np.float64)
    for s, d, note, vel in notes:
        freq = 440.0 * 2 ** ((note - 69) / 12.0)
        sig = _note_tone(freq, d, sr=sr, vel=vel, amp=amp)
        i0 = int(s * sr)
        i1 = min(len(mix), i0 + len(sig))
        mix[i0:i1] += sig[:i1 - i0]
    peak = float(np.max(np.abs(mix)))
    if peak > 1e-9:
        mix = mix / peak * 0.92
    sf.write(out_path, mix.astype(np.float32), sr)
    return out_path, bpm, len(notes), total


def main(argv=None):
    ap = argparse.ArgumentParser(description="MIDI → 贝司音频渲染")
    ap.add_argument("midi", help="输入 MIDI 文件")
    ap.add_argument("-o", "--out", default="bass_rendered.wav",
                    help="输出 wav 路径")
    ap.add_argument("--amp", type=float, default=0.9)
    args = ap.parse_args(argv)
    out, bpm, n, dur = render_midi(args.midi, args.out, amp=args.amp)
    print(f"渲染完成: {out}")
    print(f"  {n} 个音符, {bpm:.1f} BPM, 时长 {dur:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
