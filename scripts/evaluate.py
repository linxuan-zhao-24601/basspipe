"""评估: 把管线输出 notes.csv 与基准真值对比, 输出准确率指标。

用法:
    python scripts/evaluate.py examples/test_song_groundtruth.csv out/notes.csv
"""
from __future__ import annotations

import csv
import sys


def load(path):
    notes = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            notes.append({
                "onset": float(row["onset"]),
                "offset": float(row["offset"]),
                "midi": int(float(row["midi"])),
            })
    return sorted(notes, key=lambda n: n["onset"])


def evaluate(gt, pred, tol=0.18, pitch_tol=1):
    used = set()
    matched = 0
    onset_errs = []
    for g in gt:
        best = None
        for i, p in enumerate(pred):
            if i in used:
                continue
            if abs(p["onset"] - g["onset"]) <= tol and \
                    abs(p["midi"] - g["midi"]) <= pitch_tol:
                d = abs(p["onset"] - g["onset"])
                if best is None or d < best[0]:
                    best = (d, i)
        if best:
            used.add(best[1])
            matched += 1
            onset_errs.append(best[0])
    recall = matched / len(gt) if gt else 0.0
    precision = matched / len(pred) if pred else 0.0
    f1 = (2 * recall * precision / (recall + precision)) if (recall + precision) else 0.0
    mean_onset_err = sum(onset_errs) / len(onset_errs) if onset_errs else float("nan")

    # 八度误差统计
    oct_err = 0
    for g in gt:
        for p in pred:
            if abs(p["onset"] - g["onset"]) <= tol and \
                    abs(abs(p["midi"] - g["midi"]) - 12) <= pitch_tol:
                oct_err += 1
                break
    return dict(n_gt=len(gt), n_pred=len(pred), matched=matched,
                recall=recall, precision=precision, f1=f1,
                mean_onset_err_ms=mean_onset_err * 1000.0,
                n_octave_errors=oct_err)


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    gt = load(sys.argv[1])
    pred = load(sys.argv[2])
    r = evaluate(gt, pred)
    print(f"真值音符: {r['n_gt']}  检测音符: {r['n_pred']}")
    print(f"匹配: {r['matched']}  "
          f"召回率 {r['recall']:.1%}  精确率 {r['precision']:.1%}  F1 {r['f1']:.3f}")
    print(f"起始时间平均误差: {r['mean_onset_err_ms']:.1f} ms")
    print(f"八度误差音符数: {r['n_octave_errors']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
