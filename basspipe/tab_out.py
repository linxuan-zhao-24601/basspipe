"""贝司谱输出: 标准调弦(EADG)弦-品位映射 + ASCII 表格谱。"""
from __future__ import annotations

# (弦名, 空弦 MIDI 音高)  低 → 高
STRINGS = [("E", 28), ("A", 33), ("D", 38), ("G", 43)]

DUR_LETTERS = {
    1: "S", 2: "E", 3: "Q.", 4: "Q", 6: "H.", 8: "H",
    12: "W.", 16: "W",
}


def midi_to_fret(midi: int, max_fret: int = 24):
    """把 MIDI 音高映射到 (弦名, 品位)。优先最低品位(空弦/第一把位),
    同品位时(四度调弦下不会出现)取更低弦。"""
    best = None
    for si, (name, open_midi) in enumerate(STRINGS):
        fret = midi - open_midi
        if 0 <= fret <= max_fret:
            score = fret + si * 1e-6  # 品位为主, 弦位只做稳定排序
            if best is None or score < best[0]:
                best = (score, name, fret)
    if best is None:
        return None
    return best[1], best[2]


def notes_to_tab(notes, slot_dur: float, beats_per_bar: int = 4,
                 title: str = "Bass Transcription",
                 slots_per_bar: int = None) -> str:
    """生成 ASCII 表格谱。notes 需含 onset/offset(秒)/midi。

    slot_dur: 每个格子的秒数(未量化时取平均时值估算)。
    slots_per_bar: 每小节格数; None 时按 16 分音符 (4 拍 × 4)。
    """
    if not notes:
        return f"{title}\n\n(没有音符)\n"
    if slot_dur <= 0:
        slot_dur = np_median_dur(notes)
    if slots_per_bar is None:
        slots_per_bar = beats_per_bar * 4  # 16 分音符
    width = 3
    n_bars = int(max(n["offset"] for n in notes) / (slot_dur * slots_per_bar)) + 2

    # 把音符放到 (bar, slot) 上
    placed = []
    for n in notes:
        s0 = int(round(n["onset"] / slot_dur))
        s1 = max(s0 + 1, int(round(n["offset"] / slot_dur)))
        placed.append((s0, s1, n))

    lines = []
    header = "Bar".ljust(6)
    for bar in range(n_bars):
        header += f"|{bar + 1}".ljust(slots_per_bar * width + 1)
    lines.append(title)
    lines.append(header)

    string_rows = {name: [" "] * (n_bars * slots_per_bar) for name, _ in STRINGS}
    rhythm_row = [" "] * (n_bars * slots_per_bar)

    for s0, s1, n in placed:
        if s0 < 0 or s0 >= len(rhythm_row):
            continue
        sf = midi_to_fret(n["midi"])
        if sf is None:
            label = "X"
        else:
            label = str(sf[1])
        sname = sf[0] if sf else "E"
        cell = label.rjust(width)
        row = string_rows[sname]
        for pos in range(s0, min(s1, len(row))):
            row[pos] = cell if pos == s0 else " - "
        dslots = s1 - s0
        letter = DUR_LETTERS.get(dslots) or (
            "W" if dslots > 16 else DUR_LETTERS.get(2 ** int(np_log2(dslots)), "Q"))
        rhythm_row[s0] = letter
        for pos in range(s0 + 1, min(s1, len(rhythm_row))):
            rhythm_row[pos] = "_"

    for name, _ in STRINGS:
        line = (name + "|").ljust(6)
        for bar in range(n_bars):
            seg = "".join(string_rows[name][bar * slots_per_bar:(bar + 1) * slots_per_bar])
            line += "|" + seg
        lines.append(line)
    rline = ("R|").ljust(6)
    for bar in range(n_bars):
        seg = "".join(rhythm_row[bar * slots_per_bar:(bar + 1) * slots_per_bar])
        rline += "|" + seg
    lines.append(rline)
    lines.append("节奏记号: W 全分 H 二分 Q 四分 E 八分 S 十六分 . 附点 _ 延音")
    lines.append("")

    # 音符明细表
    lines.append("音符明细 (Bar:Beat.Sixteenth | 音名 | 弦/品位 | MIDI | 频率Hz | 力度)")
    lines.append("-" * 72)
    for s0, s1, n in sorted(placed, key=lambda x: x[0]):
        bar = s0 // slots_per_bar
        slot_in_bar = s0 % slots_per_bar
        beat = slot_in_bar // 4 + 1
        sixt = slot_in_bar % 4 + 1
        name = midi_name(n["midi"])
        sf = midi_to_fret(n["midi"])
        sf_str = f"{sf[0]}{sf[1]}" if sf else "—"
        lines.append(f"{bar + 1:>3}:{beat}.{sixt:<4} {name:<4} {sf_str:<6} "
                     f"{n['midi']:>3} {n['freq']:7.2f} {n.get('velocity', 0):>3}")
    return "\n".join(lines)


def midi_name(m: int) -> str:
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return names[m % 12] + str(m // 12 - 1)


def np_median_dur(notes) -> float:
    durs = sorted(n["offset"] - n["onset"] for n in notes)
    return durs[len(durs) // 2] if durs else 0.25


def np_log2(x: int) -> float:
    import math
    return math.floor(math.log2(x))
