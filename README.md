<p align="center">
  <img src="src/local_subtitle/assets/icon.png" width="96" alt="LocalSubtitle Icon" />
</p>

<h1 align="center">LocalSubtitle</h1>

<p align="center">
  Windows 原生桌面视频裁切、多语言离线字幕提取与本地上下文翻译工具<br/>
  Python 3.12 · PySide6 · faster-whisper · BandIt-v2 · AudioSet AST · llama.cpp
</p>

---

## 核心特性

- **原声提取 → 上下文翻译一步到位**：默认按视频原声语言（日 / 英 / 韩 / 中）先提取准确原文，再通过滑动窗口上下文（前 6 句译文对照 + 后 3 句原文预览）逐批翻译为自然中文，保持人称、语气与发声表达连贯，不丢行、不串轴。
- **双本地无审查 GGUF 路由 & 严格显存保护**：
  - 日语自动路由至 `Sakura-7B-Qwen2.5-v1.0`（IQ4_XS，约 4.0 GiB）；
  - 英语/韩语等自动路由至 `Qwen2.5-7B-Instruct-abliterated`（Q4_K_M，约 4.4 GiB）；
  - 也可在“资源”页接入任意 OpenAI 兼容 API；
  - 识别子进程与 `llama-server` 均严格隔离、串行加载，单次仅驻留一个模型，结束后立刻回收 100% 显存（16 GB 显存在后台挂游戏/其他进程时依然稳妥）。
- **高质量语音与发声/BGM 处理**：
  - 支持 `whisper-large-v2`（真实日语/英语推荐）、`anime-whisper-fp16`（二次元/Galgame 发声专精）等 CTranslate2 Whisper 模型；
  - 支持 AudioSet AST 声音辅助与 **BandIt-v2** 48 kHz 三轨音乐分离（`mix - music` 保留人物发声并标记/过滤纯歌声与环境音，可勾选一键恢复）；
  - 支持安全两段式精确视频裁切导出（H.264/AAC MP4 + 从零开始的 SRT）。
- **专业本地播放与校对体验**：
  - 画面实时叠加双语 / 仅原文 / 仅译文预览；
  - 字幕表跟随视频播放自动高亮并居中滚动，支持双击回听、直接编辑时间/原文/译文、“补一条字幕”自动定位、“补识别选中句”（保留文本历史）；
  - 5 档倍速（`0.25x` ~ `2x`）、音量滑块与静音开关、方向键逐帧微调、程序内全屏 / 显示器全屏及通用快捷键；
  - 模型历史下拉菜单自动记录有效路径并清理失效路径，5 项可选模型前置勾选框一键启停。

## 快捷键一览

| 快捷键 | 功能 |
|---|---|
| `Space` / `Ctrl+Space` | 播放 / 暂停 |
| `←` / `→` 或 `,` / `.` | 上一帧 / 下一帧 |
| `Shift+←` / `Shift+→` | 快退 5 秒 / 快进 5 秒 |
| `[` / `]` | 降低 / 提高播放倍速 |
| `↑` / `↓` | 调高 / 调低音量 |
| `M` | 静音开关 |
| `W` / `Alt+Enter` | 程序内全屏 |
| `F` / `F11` | 显示器全屏 |
| `Esc` | 退出全屏 |
| `Ctrl+I` / `Ctrl+O` | 当前播放位置设为片段开始 / 结束 |

## 项目结构

```text
LocalSubtitle/
├── src/local_subtitle/       # 核心源码
│   ├── app.py                # 入口、子进程 worker 调度与应用图标
│   ├── domain.py             # Clip / Cue / Project / Settings 数据模型
│   ├── media.py              # FFmpeg/ffprobe 安全两段式寻址与帧率探测
│   ├── storage.py            # 项目文件读写、缓存管理
│   ├── timeline.py           # 时间轴格式化与原文/译文/双语 SRT 导出
│   ├── translation.py        # llama-server 生命周期与滑动窗口上下文翻译
│   ├── worker.py             # 隔离 ASR/分离/对齐推理子进程
│   ├── assets/               # 应用图标 (icon.png / icon.ico)
│   ├── recognition/          # Whisper 分段、强制对齐、AST 声音辅助、BandIt-v2 去 BGM
│   └── ui/                   # PySide6 原生桌面界面（主窗口、播放器、字幕表、模型选择器）
├── packaging/                # PyInstaller 打包配置与冻结版 SSL runtime hook
├── tools/                    # 构建、发版打包与端到端验证脚本
├── scripts/benchmarks/       # 历史评测与模型对比脚本
├── tests/                    # 单元与 UI 回归测试（118 项）
└── docs/                     # 使用说明与历史归档文档
```

## 开发与测试

```powershell
# 启动开发版界面
.\.venv\Scripts\python.exe -m local_subtitle.app

# 运行全量测试
.\.venv\Scripts\python.exe -m pytest -q
```

## 打包

```powershell
# 1. 仅构建程序本体（含 FFmpeg 与 llama-server，不含 CUDA 与模型）
powershell -NoProfile -ExecutionPolicy Bypass -File tools\build.ps1

# 2. 构建本地全功能便携包（含精选常用模型与可选 CUDA 12.9 运行库）
powershell -NoProfile -ExecutionPolicy Bypass -File tools\build.ps1 -IncludeModels -IncludeCuda

# 3. 生成 GitHub Release 精简程序压缩包（自动排除 CUDA 与大型模型权重）
.\.venv\Scripts\python.exe tools\make_release.py 1.0.0
```

### 推荐模型放置路径（解压 Release 本体包后按需放置）

- **语音识别（多语言基线）**：`resources/models/whisper-large-v2/`（CTranslate2 格式，也可在程序 **资源** 页通过 ModelScope / `hf-mirror` 在线下载）
- **日语发声增强（可选）**：`resources/models/anime-whisper-fp16/`
- **声音辅助（可选）**：`resources/models/audio-events/`
- **去 BGM 分离（可选）**：`resources/models/bandit-v2/`
- **本地上下文翻译（可选）**：`resources/models/translators/`
  - 日语：`sakura-7b-qwen2.5-v1.0-iq4xs.gguf`（CC BY-NC-SA 4.0，仅限非商业用途）
  - 通用：`Qwen2.5-7B-Instruct-abliterated.Q4_K_M.gguf`
- **CUDA 加速（可选）**：如本机无系统级 CUDA 12 环境，可将 `cublas64_12.dll`、`cublasLt64_12.dll`、`cudart64_12.dll` 与 cuDNN 9 DLL 放入 `resources/cuda/nvidia/{cublas,cuda_runtime,cudnn}/bin/`。

## 许可说明

主程序源码采用 [MIT License](LICENSE)。FFmpeg、PySide6/Qt、llama.cpp、faster-whisper、BandIt-v2 及可选权重均保留各自上游许可，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
