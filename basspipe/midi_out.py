"""MIDI 输出: 用 mido 把音符列表写成标准 MIDI 文件 (SMF 格式 1)。

支持两种速度模式:
- 恒定 BPM (默认)
- 节拍图谱: 传入 beat_times, 每个拍间隔写独立 tempo,
  使渲染/DAW 播放严格跟随检测到的真实律动 (应对变速/自由速度段落)。
"""
from __future__ import annotations

import bisect

import mido

# 常用贝司音色 (General MIDI)
PROGRAMS = {
    "finger": 33, "picked": 34, "fretless": 35, "slap": 36,
    "synth": 38, "acoustic": 32,
}


def _tempo_map(beat_times, bpm: float, ticks_per_beat: int,
               min_bpm: float = 40.0, max_bpm: float = 240.0):
    """构造节拍图谱。

    返回 (tempo_events, sec_to_tick):
      tempo_events: [(abs_tick, bpm), ...] 首个事件在 tick 0
      sec_to_tick: 秒 -> 绝对 tick 的函数 (按图谱分段换算)
    """
    tpb = ticks_per_beat

    def sec_to_tick_const(t):
        return t * bpm * tpb / 60.0

    if beat_times is None or len(beat_times) < 2:
        return [(0, bpm)], sec_to_tick_const

    beats = sorted(beat_times)
    segs = [(0.0, bpm)]  # (segment_start_sec, bpm)
    for a, b in zip(beats[:-1], beats[1:]):
        iv = b - a
        bp = 60.0 / iv if iv > 1e-6 else bpm
        segs.append((a, min(max_bpm, max(min_bpm, bp))))

    ticks = [0.0]
    for k in range(1, len(segs)):
        start, bp = segs[k]
        prev_start, prev_bp = segs[k - 1]
        ticks.append(ticks[k - 1] + (start - prev_start) * prev_bp * tpb / 60.0)

    starts = [s for s, _ in segs]

    def sec_to_tick(t):
        k = bisect.bisect_right(starts, t) - 1
        k = max(0, min(k, len(segs) - 1))
        start, bp = segs[k]
        return ticks[k] + (t - start) * bp * tpb / 60.0

    tempo_events = [(int(round(ticks[k])), segs[k][1])
                    for k in range(len(segs))]
    return tempo_events, sec_to_tick


def write_midi(notes, out_path, bpm: float = 120.0,
               ticks_per_beat: int = 480, program: int = 33,
               channel: int = 0, time_signature=(4, 4),
               song_name: str = "Bass Transcription",
               beat_times=None) -> str:
    """写 MIDI。notes 需含 onset/offset(秒)/midi/velocity。

    beat_times: 可选, 检测到的拍点时刻(秒) → 生成节拍图谱
    (变速歌曲渲染/播放与真实律动对齐)。
    """
    import os
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    tempo_events, sec_to_tick = _tempo_map(beat_times, bpm, ticks_per_beat)

    # (abs_tick, 优先级, msg)  优先级 0 的(如 set_tempo)先于音符
    events = []
    events.append((0, 0, mido.MetaMessage("track_name", name=song_name)))
    events.append((0, 0, mido.MetaMessage(
        "set_tempo", tempo=mido.bpm2tempo(tempo_events[0][1]))))
    events.append((0, 0, mido.MetaMessage(
        "time_signature", numerator=time_signature[0],
        denominator=time_signature[1], clocks_per_click=24,
        notated_32nd_notes_per_beat=8)))
    events.append((0, 0, mido.Message("program_change", program=program,
                                      channel=channel)))
    for tick, bp in tempo_events[1:]:
        events.append((tick, 0, mido.MetaMessage(
            "set_tempo", tempo=mido.bpm2tempo(bp))))

    for i, n in enumerate(notes):
        t_on = sec_to_tick(float(n["onset"]))
        t_off = max(sec_to_tick(float(n["offset"])), t_on + 1)
        events.append((t_on, 1, mido.Message(
            "note_on", note=int(n["midi"]),
            velocity=max(1, min(127, int(n.get("velocity", 90)))),
            channel=channel)))
        events.append((t_off, 1, mido.Message(
            "note_off", note=int(n["midi"]), velocity=64, channel=channel)))

    events.sort(key=lambda e: (e[0], e[1]))
    last = 0
    for tick, _prio, msg in events:
        delta = max(0, int(round(tick - last)))
        msg.time = delta
        track.append(msg)
        last = tick

    track.append(mido.MetaMessage("end_of_track", time=0))
    mid.save(out_path)
    return str(out_path)
