# basspipe — 从音频提取贝司谱

把一首歌的音频文件丢进去，自动分离出贝司轨、识别出每个音符，输出 **MIDI 文件**、
**ASCII 贝司谱** 和 **音符表 (CSV)**。你熟悉 R？没问题——项目提供了 R 包装脚本，
在 R 里 `source()` 一下就能一键跑完整管线，结果以 `data.frame` 返回，方便继续分析。

## 管线

```
歌曲.mp3/wav
   │  ① Demucs (htdemucs) 音源分离  [GPU 加速; 需 ffmpeg]
   ▼
bass.wav ─────────────┐   drums.wav
   │  ② librosa pYIN 逐帧音高追踪   │  ③ librosa 节拍追踪
   │  ③ 音符切分(能量门控+重新击弦检测) ▼
   ▼                       速度/拍点 → 16分音符网格
音符列表 ───────────④ 节奏量化─────────┘
   │
   ├─⑤ mido → bass.mid (GM 音色 33 电贝司)
   ├─⑤ EADG 弦-品位映射 → bass.tab.txt (ASCII 表格谱)
   ├─⑤ notes.csv (onset/offset/midi/velocity/弦/品位 …)
   └─⑥ MIDI → bass_rendered.wav (合成贝司音频, 与 bass.wav 对比听转录质量)

## 音频参照精修 (对照分离贝司修正 MIDI)

转录后的音符会用**分离出的 bass.wav 作为地面真值**做一轮精修
(默认开启, `--no-refine` 关闭):

1. **对齐**: 每个音符起点对齐到 bass.wav 检测出的真实音头 (±90ms)。
2. **切分**: 音符内部若存在真实音头 (如同音高的 3/16+1/16 被合并),
   在音头处切开 —— 修复切分音时长关系错误。
3. **补漏**: 音频有音头但转录缺音符时, 用当时的 pYIN 音高补出音符
   (改善短音符/高把位音符漏检)。

音头检测带 f0 有声性过滤, 可滤掉底鼓瞬态等非贝司攻击。
```

音高追踪默认用 **pYIN** (librosa): 低频段(40–300Hz, 贝司音域)远比
CREPE 神经网络可靠 (CREPE 在 50Hz 以下会锁死到最低 bin)。
需要时可用 `--tracker crepe` 切回 CREPE (中高频更准)。

## 安装

```powershell
# 0. 安装 ffmpeg (Demucs 依赖 ffprobe/ffmpeg 命令)
winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
#    然后开一个新的 PowerShell 窗口

# 1. 创建虚拟环境
python -m venv .venv

# 2. 安装依赖 (torch 需 CUDA 版; 官方 pytorch 源缺 jinja2, 必须加 pypi 附加源)
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchaudio `
    --index-url https://download.pytorch.org/whl/cu126/ `
    --extra-index-url https://pypi.org/simple
.\.venv\Scripts\python.exe -m pip install demucs torchcrepe librosa mido matplotlib
```

也可以直接运行 `install_deps.ps1` (含 CPU 版备选)。
首次运行时 Demucs 和 pYIN 会自动准备模型/算法 (Demucs 需下载约 84MB 权重)。

## 用法

### 命令行

```powershell
# 完整歌曲 → 贝司谱 + MIDI
python run_pipeline.py 歌曲.mp3 -o out --plot

# 输入已经是贝司轨, 跳过音源分离
python run_pipeline.py bass.wav -o out --no-separate

# 手动指定速度 / 不做量化 / 保留全部音轨
python run_pipeline.py 歌曲.mp3 -o out --bpm 120 --keep-stems
```

输出 (out/ 目录):

| 文件 | 说明 |
|---|---|
| `bass.mid` | 标准 MIDI (可导入 DAW / Guitar Pro) |
| `bass.tab.txt` | ASCII 贝司谱 (EADG 表格 + 节奏标记 + 音符明细) |
| `notes.csv` | 音符表, 可用 Excel / R / Python 继续处理 |
| `bass.wav`, `drums.wav` | 分离出的贝司轨与鼓轨 |
| `bass_rendered.wav` | 由转录 MIDI 重新合成的贝司音频 (默认生成) |
| `pitch_track.png` | 音高追踪 + 音符钢琴卷帘图 (`--plot` 时) |

## 自动调参 (多种方法对比, 自动保留最优)

对同一首歌用**不同参数组合**分析并重建 bassline, 与分离贝司轨客观对比,
自动保留最优方案并记录方法:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py 歌曲.flac -o out_tuned --tune
```

扫描维度: `--snap-tol` (0/0.3/1.0) × `--grid` (16/8) × 精修开/关 + 摇摆变体。
分离与音高追踪只算一次, 每组变体仅多花约 0.2s。

**对比指标** (重建 vs 提取):
- `onset_f1` — 音头匹配 F1 (节奏准确性, 参照=分离轨的 f0 过滤音头)
- `pitch_match` — 音符音高 vs 贝司轨 f0 准确率
- `env_corr` — 音头包络 Pearson 相关度 ("相关度")
- `score` = 0.5×F1 + 0.3×音高 + 0.2×相关度 − 时值误差惩罚

输出: 最优方案的 `bass.mid` / `bass.tab.txt` / `bass_rendered.wav` /
`compare_L_sep_R_render.wav`, 以及完整排序的 `tuning_report.csv`
和 `tuning_best.txt` (记录胜出的方法)。

实测 (白日): 精修开启是决定性因素 (score 0.82 vs 0.70),
`snap_tol=0.0` (保留音频真实时值) 优于网格吸附。

## 节奏处理 (速度/节拍/量化)

管线对节奏的处理有一组可调参数, 对应"定下来什么"的问题:

| 参数 | 默认 | 说明 |
|---|---|---|
| `--bpm` | 自动 | 手动钉死速度; 知道原曲 BPM 时最可靠 |
| `--swing` | 0 (直线) | 摇摆比例, 0.33 = 经典 2:1 摇摆; 摇摆歌曲钉这个 |
| `--grid` | 16 | 量化网格: 16=16分音符, 8=8分...; 切分多的歌可放宽到 8 |
| `--snap-tol` | 0.3 | 吸附容差: 离网格超过 30% 格的音符保留原始位置, 不强行拉齐 |
| `--no-quantize` | - | 完全不做量化, 保留原始演奏时间 |
| `--beat-source` | 混音 | 节拍追踪用完整混音 (鼓轨在无鼓段落会相位偏移) |

实现要点:
- **节拍追踪用完整混音**, 速度取拍间隔中位数 (比单次估值更贴合实际)。
- **MIDI 写入节拍图谱** (每拍间隔一个 tempo): 变速/自由速度段落,
  渲染和 DAW 播放严格跟随检测到的真实律动, 不会整曲漂移。
- **有界量化**: 离网格超过 `--snap-tol` 的音符保留原始时间,
  避免把切分/摇摆/人性化律动的音符拉变形。

## 转录质量对比 (MIDI → 音频)

管线会把转录的 MIDI 重新合成音频 (`bass_rendered.wav`, 零依赖合成器),
与 Demucs 分离出的真实贝司轨 (`bass.wav`) 并排对比:
转录对了多少音符、节奏准不准, 一听便知。

- 直接对比: 两个文件拖进任意播放器 / DAW (如 Reaper、Audacity) 对拍播放。
- 后续歌曲不需要重跑整个管线, 只渲染已有 MIDI:
  `python -m basspipe.render out/bass.mid -o out/bass_rendered.wav`
- 在 R 里改完 `notes.csv` 后想重新听: 改完重新生成 MIDI 再渲染,
  或直接编辑后用 `bass_pipeline()` 带 `--no-separate --no-render` 之外
  的方式重跑。(需要帮助可以加一个 R 侧的重渲染辅助函数)

### 从 R 调用

```r
source("tools/r_wrapper.R")

res <- bass_pipeline("examples/test_song.mp3", outdir = "out")
head(res$notes)        # 音符表 data.frame
res$midi               # MIDI 文件路径
plot_bass_notes(res$notes)   # 用基础 R 画音符分布
```

`notes.csv` 也可直接用 `read.csv()` 读入，字段含义：

| 字段 | 说明 |
|---|---|
| `onset` / `offset` / `duration` | 起始/结束/时长 (秒, 量化后) |
| `midi` / `freq` / `note_name` | 音高 (MIDI 号 / 频率 Hz / 音名如 E2) |
| `velocity` | 力度 (1–127, 由能量估计) |
| `string` / `fret` | EADG 弦与品位 (标准调弦映射) |

## 测试与评估

项目内置合成测试曲 (鼓+吉他+贝司, 贝司旋律已知)：

```powershell
.\.venv\Scripts\python.exe scripts\make_test_track.py      # 生成 examples/test_song.{wav,mp3} + 真值 CSV
.\.venv\Scripts\python.exe run_pipeline.py examples\test_song.mp3 -o out --plot
.\.venv\Scripts\python.exe scripts\evaluate.py examples\test_song_groundtruth.csv out\notes.csv
```

当前合成测试曲结果: **F1 = 1.0** (112/112 音符全对, 起始误差 ~28ms, 零八度误差)。

真实歌曲没有真值, 用 `--plot` 生成音高图检查转录质量。

## 局限与后续

- **转录质量上限取决于分离质量**：贝司与底鼓同处低频, 复杂混音里可能互相干扰。
- 八度误差是常见问题, 可加后处理或用 `--note-min/--note-max` 收窄范围。
- 后续可做: 八度纠正启发式、滑音/击勾弦标记、LilyPond 排版 (需安装 LilyPond)、
  MIDI ↔ notes.csv 双向编辑 (改完音符用 R 重新生成 MIDI)。

## 目录结构

```
basspipe/           核心模块 (separate / transcribe / quantize / midi_out / tab_out)
run_pipeline.py     CLI 入口
scripts/            测试曲生成 + 评估脚本
tools/r_wrapper.R   R 入口
examples/           测试曲与真值
```
