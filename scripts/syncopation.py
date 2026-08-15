"""切分音分析: 统计音符落在正拍/8分反拍/弱位16分上的比例。

从 bass.tab.txt 的"音符明细"段解析 Bar:Beat.Sixteenth 位置。
4/4 拍中, 每拍 4 个十六分:
  sixteenth 1 = 正拍 (on-beat)
  sixteenth 3 = 8分反拍 (经典切分位置 "and")
  sixteenth 2,4 = 弱位十六分 (off-16th, 强切分)
"""
import re
import sys
from pathlib import Path


def parse_tab_detail(path: str):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*(\d+):(\d+)\.(\d+)\s+", line)
        if m:
            rows.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return rows


def main():
    if len(sys.argv) < 2:
        print("用法: python _syncopation.py <bass.tab.txt>")
        return 1
    rows = parse_tab_detail(sys.argv[1])
    if not rows:
        print("没有解析到音符位置")
        return 1

    on_beat = sum(1 for _, _, s in rows if s == 1)
    eighth_up = sum(1 for _, _, s in rows if s == 3)
    off_16th = sum(1 for _, _, s in rows if s in (2, 4))
    total = len(rows)

    print(f"总音符: {total}")
    print(f"  正拍 (十六分1):      {on_beat:4d}  {on_beat/total:6.1%}")
    print(f"  8分反拍 (十六分3):   {eighth_up:4d}  {eighth_up/total:6.1%}  <- 经典切分")
    print(f"  弱位十六分 (2或4):   {off_16th:4d}  {off_16th/total:6.1%}  <- 强切分")
    sync = (eighth_up + off_16th) / total
    print(f"  切分音合计: {sync:6.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
