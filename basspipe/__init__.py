"""basspipe — 从完整歌曲音频提取贝司谱的工具包。

管线:
    输入歌曲 → Demucs 音源分离(贝司轨+鼓轨) → CREPE 音高追踪+音符切分
           → 节拍追踪+节奏量化 → MIDI / ASCII 贝司谱 / notes.csv
"""

__version__ = "0.1.0"
