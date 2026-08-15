# ============================================================
#  basspipe 依赖安装脚本 (Windows PowerShell)
#
#  用法: 在 PowerShell 中直接运行本文件, 或粘贴全部内容执行:
#     右键开始菜单 -> 终端 (PowerShell) -> 输入:
#     cd D:\bass
#     .\install_deps.ps1
#
#  默认安装 GPU 版 (CUDA 12.6, 适合 RTX 4060 Ti 等 N 卡)。
#  如果你的环境下载 2.5GB 太慢或总是失败, 脚本里也提供了 CPU 版备选。
# ============================================================

$ErrorActionPreference = "Stop"

# ---------- 0) 定位项目根目录 ----------
$Root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
Set-Location $Root
Write-Host "==> 项目目录: $Root" -ForegroundColor Cyan

# ---------- 1) 创建虚拟环境 (不存在时) ----------
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "==> 创建虚拟环境 .venv ..." -ForegroundColor Cyan
    python -m venv (Join-Path $Root ".venv")
    if (-not (Test-Path $VenvPython)) {
        Write-Error "虚拟环境创建失败, 请确认 python 在 PATH 中 (python --version)"
    }
}
Write-Host "==> Python: $VenvPython" -ForegroundColor Cyan
& $VenvPython --version

# ---------- 2) 升级 pip (官方源) ----------
Write-Host "`n==> 升级 pip ..." -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip

# ---------- 3) 安装 torch + torchaudio (GPU/CUDA 版, 全部官方源) ----------
# 官方 PyTorch 源提供 CUDA wheel; pypi.org 补充 jinja2/sympy 等普通依赖
# (官方 pytorch 索引里没有 jinja2, 缺了会让 pip 解析器回溯卡死,
#  所以 --extra-index-url 必须写, 它也是官方源)
Write-Host "`n==> 安装 torch/torchaudio (CUDA 12.6, 约 2.5GB, 耐心等待) ..." -ForegroundColor Cyan
& $VenvPython -m pip install torch torchaudio `
    --index-url https://download.pytorch.org/whl/cu126/ `
    --extra-index-url https://pypi.org/simple

# ---------- 3b) CPU 备选方案 (如 GPU 版下载太慢/失败, 取消上面注释改用这段) ----------
# Write-Host "==> 安装 CPU 版 torch (约 200MB) ..." -ForegroundColor Cyan
# & $VenvPython -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# ---------- 4) 安装其余音频库 (官方源) ----------
Write-Host "`n==> 安装 demucs / torchcrepe / librosa / mido ..." -ForegroundColor Cyan
& $VenvPython -m pip install demucs torchcrepe librosa mido matplotlib

# ---------- 5) 验证 ----------
Write-Host "`n==> 验证安装 ..." -ForegroundColor Cyan
& $VenvPython -c "import torch, torchaudio, demucs, torchcrepe, librosa, mido, soundfile; print('全部库导入成功'); print('torch', torch.__version__, '| CUDA 可用:', torch.cuda.is_available())"

# ---------- 6) 完成提示 ----------
Write-Host "`n=====================================================" -ForegroundColor Green
Write-Host " 安装完成!" -ForegroundColor Green
Write-Host " 下一步 (生成测试曲并跑通全流程):" -ForegroundColor Green
Write-Host "   $VenvPython scripts\make_test_track.py" -ForegroundColor Yellow
Write-Host "   $VenvPython run_pipeline.py examples\test_song.mp3 -o out --plot" -ForegroundColor Yellow
Write-Host " 也可以从 R 调用: source('tools/r_wrapper.R'); res <- bass_pipeline('examples/test_song.mp3')" -ForegroundColor Yellow
Write-Host "=====================================================" -ForegroundColor Green
