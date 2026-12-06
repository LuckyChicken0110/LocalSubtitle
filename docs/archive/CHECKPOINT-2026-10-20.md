# 临时存档 — 2026-10-20

2026-10-21 后续增量：Qwen CPU 实测、JNV 独立指定发声参考、环境音联合过滤、可选模型偏好与损坏配置恢复、77 项测试的最新证据见 [声音专项验证-2026-10-21.md](声音专项验证-2026-10-21.md)。用户不懂日语，不再要求用户提供日语音节标注。下文及早期验证记录属于历史快照。

2026-10-21 已按用户要求恢复。最新实现、57 项测试、哭声窗口修复和便携包验收见 [验证记录-2026-10-21.md](验证记录-2026-10-21.md)。下文保留为暂停时的历史状态，勿将旧 EXE 或旧待办当作当前结果。最新试用程序在 `release/LocalSubtitle/LocalSubtitle.exe`，完整 ZIP 与源码快照位于 `release/`；声音质量与干净机器验收仍未完成。

状态：用户要求暂停，明天继续。此文件是恢复工作的入口，不代表首版已验收完成。

## 项目与运行环境

- 项目根目录：`D:\Documents\ChatGPT\LocalSubtitle`
- Git 分支：`feature/local-subtitle`。本次存档提交包含当前全部产品代码与测试；原始用户视频不进入 Git。
- Python：项目 `.venv\Scripts\python.exe`，基于 bundled Python 3.12.14。系统 Python 3.14 不用于本项目。
- 开发运行：`.\.venv\Scripts\python.exe -m local_subtitle.app`
- 测试：`.\.venv\Scripts\python.exe -m pytest -q`。无显示测试可在当前测试进程设置 `QT_QPA_PLATFORM=offscreen`；该模式字体可能显示方框，实际 Windows 原生窗口已确认中文正常。
- 设计与计划位于本目录下的中文 Markdown 文件；其中早期 `work/` 源码位置已被用户指定的 D 盘目录覆盖。
- 暂停前检查：未发现属于本项目的存活 Python、curl 或 LocalSubtitle 进程。没有持续下载或构建任务需要恢复。

## 已实现

- Python/PySide6 原生窗口，视频预览、逐句回听、手动片段、每段中日英韩语言选择、音轨选择、字幕文字/时间编辑。
- 独立裁切、缓存、MP4 另存及配套 SRT；合并 SRT 保留源视频时间，独立片段 SRT 从零开始。
- FFmpeg/ffprobe 媒体处理，保留源音轨延迟。验证了 MP4/MOV/MKV/AVI/WebM/TS、静音视频裁切、12 分钟源文件的末尾延迟音轨。
- 项目 JSON 保存/恢复、原子写入、原文件身份检查、缓存清理边界、任务取消、隔离推理子进程。
- 默认 CPU INT8。RTX 5080 实际 CUDA 推理已通过；运行库位于项目 `resources/cuda`，只在 GPU 子进程内添加 DLL 搜索路径，不更改系统配置。
- 多语言 small 基线模型；可选日语动画模型。日语模型仅处理 ja 片段，其他语言继续使用基线模型。
- 日语动画模型原始对齐配置错误：2 层解码器继承了引用第 7–25 层的头配置，原生词对齐会访问异常。现在采用日语模型输出文字、small 模型独立强制对齐，相关结果标记待回听。
- 声音辅助 AST ONNX 模型，默认辅助审核；实验性保守排除保留原文及审核记录，字幕表“导出”勾选可恢复。对疑似漏识别的人物发声生成空白审核行，不编造发声文字或描述标签。
- 数字全零静音拦截；重复输出仅标记，不全局删掉真实重复发声。利用词时间戳分句。
- 原格式无法直接预览时，生成完整源时间轴的本地预览缓存，保留所有音轨；实际源视频仍用于识别、裁切与导出。

## 已验证的证据

- `tests-latest.log`：最近一次完整套件为 **53 passed**。其后新增指标和预览相关代码；暂停前最后针对媒体与 UI 的运行是 `preview-latest.log`：**23 passed**。**当前最终组合尚未重新运行完整套件，不应把 53 作为最终版本总数或全量验收结果。**
- `evaluation/results/frozen-smoke/report.json`：早期便携 EXE 在仅保留系统 PATH、不使用开发 Python 的进程中，实际完成媒体探测、11 秒裁切、CPU 识别、两种时间轴 SRT，退出码 0。
- `release/LocalSubtitle/LocalSubtitle.exe` 是上述早期开发包，**已落后于最新源码，必须重新构建后才能作为最新版本交付**。
- `cuda-latest.log`：真实 CUDA 回归测试通过；后续完整套件也包含 GPU 测试。
- `evaluation/results/language-smoke.json`：中文本地合成语音、韩语 FLEURS 第一条测试样本实际推理结果。只证明这些样本的功能，不代表整体准确率。中文/日文未经分词不报告 WER。
- AST 预处理与官方 Transformers v4.57.1 NumPy 参考生成的独立数值 fixture 对比通过。
- `evaluation/results/window.png`：原生窗口早期截图，显示视频、中文、字幕表。后续资源面板与导出勾选布局还需重拍检查。

## 用户提供的真实视频与结果

三个视频都只在本地读取，不上传、不进入发布包或源码快照：

1. `test.mp4`：钢铁侠/Jarvis 英文剪辑，46.976 秒，单 AAC 音轨。
   - 初版 CPU small：约 5.45 秒、11 条；存在错词，如把 “At your service” 识别错误。
   - 分句与声音辅助版本：`evaluation/results/ironman-events/`，15 条、约 16.48 秒，保守模式未排除任何条目，均待人工校对。
2. `test_.mp4`：用户提供的短日语发声片段，5.875 秒。
   - `evaluation/results/japanese-small/`：small 输出「ん」「やめてよ」。
   - `evaluation/results/japanese-anime/`：专用模型输出「くぅ…やめてよ」。
   - 两者存在音节转写差异，不能以模型一致性代替回听确认。
3. `test__.mp4`：用户提供的日语哭声片段，52.843 秒。
   - `evaluation/results/crying-small/`：18 条、约 30.4 秒（并发对照时），哭声区出现大量重复「うぅ」；需要回听。
   - `evaluation/results/crying-anime/`：15 条、约 45.1 秒（并发对照时），保留了更多不同的哭声发声文字。
   - 保守声音辅助未排除其中任何条目。**这些文件生成于最近一次零时长对齐修复前，明天需重新生成日语对照结果。**

## 独立代码审查及修复

按 executing-plans/requesting-code-review 技能进行了独立只读审查，审查代理已结束，无待运行子任务。确认了四项问题，均补了先失败后通过的回归测试并修复：

1. 对齐有零时长词时丢失部分发声文字：改为保留并合入邻近审核区间，全不可对齐时保留整窗文字供人工定时。
2. 切换文件、字幕回听、片段回放时音轨与选择器不同步：现在明确同步实际播放器音轨。
3. 更新默认全片后添加第二片段，第一片段被当作占位片段删除：更新时转为普通片段，并兼容旧的截短 `full` ID。
4. 输入非 MP4 扩展名后，归一化文件名绕过覆盖确认：现在针对实际 MP4 目标补充确认。

审查未证明声音质量、干净机器兼容性或整个项目已完成。

## 明天继续的顺序

1. 阅读本存档和 `.superpowers/sdd/local-subtitle/progress.md`，核对 Git 状态，不重复搭环境或下载已有资源。
2. 运行当前完整测试套件。检查最新可选日语路由、模型偏好保存和预览回退的整合；当前完整测试数未核验。
3. 用修复后的源码重跑 `test_.mp4`、`test__.mp4` 日语对照，检查零时长对齐文字是否保留、上下文窗口是否重复/漏字、时间轴和哭声文字是否合理。重点让用户回听真实样本，而不是宣称发声已百分之百识别。
4. 补充背景歌声测试：已下载公版 Daisy Bell 音频，单独分类 20/50 秒窗为非台词候选、80 秒窗不确定；只做了分类，不足以证明对白叠歌声已解决。AST 是审核/保守过滤，不是对白与歌声的声源分离器。
5. 更新 `evaluation/manifest.json`（目前还是早期空模板）、README、第三方声明、实施计划状态及验证报告。README 当前还残留“缺 cuBLAS”的旧说明，需要纠正。
6. 记录决策：Qwen3-ASR-0.6B 只评估了官方集成方式/独立对齐模型成本，未完成实际对照，不能声称质量不如 Whisper。优先验证日语专用模型的决定需要在台账/报告中明确。
7. 更新依赖锁文件：开发环境额外安装了 pyarrow==19.0.1 以读取韩语 FLEURS 样本；CUDA 库通过 `--target resources/cuda` 安装，不在 venv pip freeze 内。产品不应因为评测工具而强制依赖 pyarrow。
8. 修改打包流程，选择性提供已下载的 STT/声音模型、可选 CUDA 运行库及其许可文件；不要把私有测试视频、评测语音、chunk 临时文件、个人路径或开发虚拟环境混入发布包。
9. 从最新源码重建便携包，重新用真实 EXE 验证 CPU、日语专用+独立对齐、声音辅助、CUDA、视频预览和裁切。原早期 EXE 不能证明最新功能已打包成功。
10. 补做中文路径发布启动、最新资源面板截图、缓存/取消/项目恢复、真正干净 Windows 机器验证或明确其证据限制。随后生成源码快照、使用说明与逐项验收报告，再交用户试用。

## 下载与资源

- 不开启 TUN、不改系统代理。只为当前下载进程选择直连或 HTTP 代理 `http://127.0.0.1:7897`。
- 已有测速：GitHub 直连超时、Clash 快；Hugging Face 官方直连超时、Clash TLS 失败，hf-mirror 直连可用；PyPI 大文件原站慢，清华/阿里镜像可用（pyarrow 清华无可用包，阿里成功）。
- 模型已完成 SHA-256 校验：
  - `resources/models/whisper-small/model.bin`：`3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671`
  - `resources/models/anime-whisper-int8/model.bin`：`36c7d62510b41708edee2b850f642d2c164f5595da547552cea8e743c3abcd84`
  - `resources/models/audio-events/model_quantized.onnx`：`807d244b58a30eaa89f0a721fb841619c696857aabe4eac93769bd0b61497f61`
- FFmpeg：`resources/ffmpeg/ffmpeg-master-latest-win64-lgpl-shared/`，OpenH264/AAC 编码，shared LGPL 构建。公共分发前固定源代码/构建来源，保留许可证。
- CUDA：`resources/cuda/nvidia/cublas/bin` 与 `nvidia/cuda_runtime/bin`；cuBLAS 12.9.2.10、runtime 12.9.79。CT2 4.8.3 本机测试不需要额外 cuDNN。
- 语音评测素材位于 `evaluation/audio/`，仅本地使用。ESC-50 为 CC BY-NC 3.0；FLEURS 为 CC BY 4.0；日语模型作者样本未当作独立人工参考；用户视频不得分发。
- 小模型与辅助模型曾采用分块下载，完整权重旁仍可能有 `.part` 等开发中间文件。暂停时保留，不需要重新下载；清理应只针对明确属于这些下载任务的中间文件。

## 恢复口令

用户可以直接说：**“继续 LocalSubtitle，先读临时存档点。”**

不创建定时任务，不自动在明天启动工作，等待用户继续。
