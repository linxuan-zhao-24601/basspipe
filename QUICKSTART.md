# basspipe 快速调用指南

一首歌 → `bass.mid` + 贝司谱 + 渲染音频 + 对比文件。核心 2 分钟/首（GPU）。

## 方式一：通过我（助手）调用

直接说需求即可，我会在本机执行，例如：

> "用 basspipe 处理 music\001-白日.flac，输出到 out_bairi2，要 --plot --tune"

我会返回：处理摘要 + 输出文件路径 + 调参报告结论。

## 方式二：本地 PowerShell 直接调用

```powershell
cd D:\bass

# 标准处理（分离→转录→量化→精修→MIDI/谱/渲染，自动输出对比文件）
.\.venv\Scripts\python.exe run_pipeline.py "music\001-白日.flac" -o out_bairi --plot

# 自动调参（14+ 组参数对比，自动保留最优并记录）
.\.venv\Scripts\python.exe run_pipeline.py "music\001-白日.flac" -o out_tuned --tune

# 只渲染已有 MIDI（不重新分离/转录）
.\.venv\Scripts\python.exe -m basspipe.render out_bairi\bass.mid -o out_bairi\bass_rendered.wav

# 输入已是贝司轨（跳过分离）
.\.venv\Scripts\python.exe run_pipeline.py bass.wav -o out --no-separate
```

## 方式三：从 R 调用

```r
source("tools/r_wrapper.R")
res <- bass_pipeline("music/001-白日.flac", outdir = "out_bairi", plot = TRUE)
head(res$notes)          # 音符表 data.frame
plot_bass_notes(res$notes)   # 基础 R 画音符分布
```

## 常用参数

| 参数 | 说明 |
|---|---|
| `--plot` | 生成音高追踪图 pitch_track.png |
| `--tune` | 自动调参（多组参数对比取最优，产出 tuning_report.csv） |
| `--bpm 93` | 手动钉死速度（知道原曲 BPM 时最稳） |
| `--grid 32` | 量化网格：16 / 32（32 分更精细，实测影响很小） |
| `--snap-tol 0.0` | 吸附容差：0=保留音频真实时值（调参发现最优） |
| `--swing 0.33` | 摇摆比例（摇摆歌曲用） |
| `--no-refine` | 关闭音频参照精修（不推荐，精修是决定性环节） |
| `--no-render` | 跳过 MIDI→音频渲染 |

## 输出文件（每首歌一个目录）

| 文件 | 说明 |
|---|---|
| `bass.wav` / `drums.wav` | Demucs 分离出的贝司轨与鼓轨 |
| `bass.mid` | 转录 MIDI（含节拍图谱，导入 DAW/Guitar Pro 可跟原曲对齐） |
| `bass.tab.txt` | ASCII 贝司谱（EADG 表格 + 节奏标记 + 音符明细） |
| `notes.csv` | 音符表（onset/offset/midi/力度/弦/品位，R 可读） |
| `bass_rendered.wav` | 由 MIDI 重建的贝司音频 |
| `compare_L_sep_R_render.wav` | 对比文件：左耳=分离贝司，右耳=重建贝司 |
| `pitch_track.png` | 音高追踪 + 音符卷帘图（--plot 时） |
| `tuning_report.csv` / `tuning_best.txt` | 调参全排序 / 最优方案记录（--tune 时） |

## 已验证歌曲与最优参数

| 歌曲 | 结果 | 备注 |
|---|---|---|
| 合成测试曲 | F1=1.0 | 带基准真值，回归用 |
| 白日 | 最优 snap=0, grid=16, refine=True | score 0.831，记录在 out_bairi_tuned\tuning_best.txt |
| Songbirds / Play Yard | 见 out_songbirds / out_playyard | Songbirds 疑似半速律动（112 vs 56 BPM），可用 --bpm 验证 |

## 注意事项

- **需要 ffmpeg**（Demucs 依赖）：`winget install --id Gyan.FFmpeg -e`，装完开新窗口
- 首次运行自动下载 Demucs 权重（~84MB）
- 音频质量上限取决于 Demucs 分离：高把位贝司可能被分到别的音轨（待试 htdemucs_ft 模型）
- 节拍追踪用完整混音；变速/自由速度歌曲由 MIDI 节拍图谱跟随真实律动
- 改代码后若遇问题，可先用测试曲回归：
  `scripts\make_test_track.py` → `run_pipeline.py examples\test_song.mp3 -o out --plot` → `scripts\evaluate.py`
