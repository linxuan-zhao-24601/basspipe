"""音源分离: 用 Demucs (htdemucs) 从完整歌曲中分离出贝司轨和鼓轨。

贝司轨 → 转录用; 鼓轨 → 节拍追踪用。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch


def _get_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _ensure_ffmpeg_on_path():
    """demucs 依赖 ffprobe/ffmpeg 命令。若当前 PATH 没有, 去用户 PATH 注册表里找。"""
    import os
    import shutil
    import winreg

    if shutil.which("ffprobe"):
        return
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as k:
            user_path = winreg.QueryValueEx(k, "Path")[0] or ""
    except OSError:
        return
    for d in user_path.split(";"):
        if "ffmpeg" in d.lower() and os.path.isfile(os.path.join(d, "ffprobe.exe")):
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            return


def separate(input_path, out_dir, device: str = "auto",
             model_name: str = "htdemucs",
             keep_all: bool = False, progress: bool = True) -> Dict[str, Path]:
    """分离歌曲, 返回 {stem 名: wav 路径}。默认保存 bass 和 drums 两轨。"""
    _ensure_ffmpeg_on_path()
    from demucs.audio import AudioFile, save_audio
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = _get_device(device)
    model = get_model(model_name)
    model.to(device)
    model.eval()

    wav = AudioFile(str(input_path)).read(
        streams=0, samplerate=model.samplerate, channels=model.audio_channels)
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / (ref.std() + 1e-8)

    with torch.no_grad():
        out = apply_model(model, wav[None], device=device, shifts=1,
                          split=True, overlap=0.25, progress=progress)
    out = out[0] * ref.std() + ref.mean()

    names = list(model.sources)
    results: Dict[str, Path] = {}
    for idx, name in enumerate(names):
        if name in ("bass", "drums") or keep_all:
            p = out_dir / f"{name}.wav"
            save_audio(out[idx], str(p), samplerate=model.samplerate)
            results[name] = p
    return results
