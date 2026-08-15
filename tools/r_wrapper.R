# tools/r_wrapper.R
# ============================================================
# basspipe 的 R 入口: 在 R 里 source 本文件后即可一键调用 Python 管线,
# 结果以 data.frame 形式返回, 方便继续用 R 分析 / 画图。
#
# 用法:
#   source("tools/r_wrapper.R")
#   res <- bass_pipeline("examples/test_song.mp3", outdir = "out")
#   head(res$notes)          # 音符表 data.frame
#   res$midi / res$tab       # 产物路径
#   plot_bass_notes(res$notes)
#
# 依赖: 本地 R + D:/bass/.venv 中的 Python 环境 (见 README.md 安装步骤)
# ============================================================

# 定位脚本所在项目根目录
.project_root <- function() {
  ofile <- tryCatch(normalizePath(sys.frame(1)$ofile), error = function(e) NULL)
  if (!is.null(ofile) && file.exists(ofile)) return(dirname(ofile))
  # 从工作目录向上找 run_pipeline.py
  d <- normalizePath(getwd())
  while (d != dirname(d)) {
    if (file.exists(file.path(d, "run_pipeline.py"))) return(d)
    d <- dirname(d)
  }
  getwd()
}

.find_python <- function(root, python = NULL) {
  if (!is.null(python) && nzchar(python)) {
    if (file.exists(python)) return(python)
    stop("指定的 python 不存在: ", python)
  }
  cands <- c(
    Sys.getenv("BASS_PYTHON", ""),
    file.path(root, ".venv", "Scripts", "python.exe"),
    file.path(root, ".venv", "bin", "python")
  )
  for (cand in cands) {
    if (nzchar(cand) && file.exists(cand)) return(cand)
  }
  # 退回 PATH 里的 python
  if (nzchar(Sys.which("python"))) return("python")
  stop("找不到 Python。请先按 README.md 创建 venv, 或用参数 python= 指定。")
}

#' 运行 bass 提取管线
#' @param input 歌曲音频路径 (mp3/wav/...)
#' @param outdir 输出目录
#' @param python Python 解释器路径 (NULL = 自动查找)
#' @param device "auto" / "cuda" / "cpu"
#' @param grid 量化网格 (16 = 16分音符)
#' @param keep_stems 是否保留全部分离音轨
#' @param plot 是否生成音高图 PNG
#' @param bpm 手动指定速度 (NULL = 自动检测)
#' @param ... 传给 run_pipeline.py 的其他参数 (如 --fmin 30)
#' @return list(midi=, tab=, notes_csv=, notes=data.frame, status=, log=)
bass_pipeline <- function(input, outdir = file.path(getwd(), "out"),
                          python = NULL, device = "auto", grid = 16L,
                          keep_stems = FALSE, plot = TRUE, bpm = NULL, ...) {
  input <- path.expand(input)
  if (!file.exists(input)) stop("输入文件不存在: ", input)
  root <- .project_root()
  py <- .find_python(root, python)

  args <- c("run_pipeline.py", input, "-o", outdir,
            "--device", device, "--grid", as.character(grid))
  if (keep_stems) args <- c(args, "--keep-stems")
  if (plot) args <- c(args, "--plot")
  if (!is.null(bpm)) args <- c(args, "--bpm", as.character(bpm))
  extra <- list(...)
  if (length(extra) > 0) {
    nms <- names(extra)
    args <- c(args, unlist(lapply(seq_along(extra), function(i) {
      c(paste0("--", nms[i]), as.character(extra[[i]]))
    }), use.names = FALSE))
  }

  cat("[bass_pipeline] 运行: ", py, paste(args, collapse = " "), "\n")
  Sys.setenv(PYTHONIOENCODING = "utf-8")  # 防止中文日志在 cp1252 下崩溃
  out <- suppressWarnings(system2(py, args, stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status")
  if (is.null(status)) status <- 0L

  notes_csv <- file.path(outdir, "notes.csv")
  notes <- NULL
  if (file.exists(notes_csv)) {
    notes <- utils::read.csv(notes_csv, stringsAsFactors = FALSE)
  }
  structure(list(
    input = input,
    outdir = normalizePath(outdir),
    midi = file.path(outdir, "bass.mid"),
    tab = file.path(outdir, "bass.tab.txt"),
    notes_csv = notes_csv,
    notes = notes,
    status = status,
    log = out
  ), class = "bass_result")
}

#' 用基础 R 画贝司音符 (横轴时间, 纵轴 MIDI 音高, 颜色按弦)
plot_bass_notes <- function(notes, main = "Bass notes") {
  if (is.null(notes) || nrow(notes) == 0) {
    plot.new(); title(main); return(invisible(NULL))
  }
  cols <- c(E = "#d62728", A = "#ff7f0e", D = "#2ca02c", G = "#1f77b4")
  col <- cols[notes$string]
  col[is.na(col)] <- "gray"
  plot(notes$onset, notes$midi, col = col, pch = 16, cex = 1.2,
       xlab = "time (s)", ylab = "MIDI note", main = main)
  legend("topright", legend = names(cols), col = cols, pch = 16, bty = "n")
  invisible(notes)
}

#' 打印管线日志
print.bass_result <- function(x, ...) {
  cat("bass_pipeline result\n")
  cat("  status:", x$status, " midi:", x$midi, "\n")
  cat("  tab:", x$tab, " notes:", if (!is.null(x$notes)) nrow(x$notes) else 0, "行\n")
  if (!is.null(x$log)) cat(paste(tail(x$log, 12), collapse = "\n"), "\n")
  invisible(x)
}
