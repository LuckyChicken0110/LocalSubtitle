# LocalSubtitle 当前恢复点

**最新恢复点已整理到 [CHECKPOINT-2026-10-24.md](CHECKPOINT-2026-10-24.md)，继续时先读该文件。以下保留历史，旧测试数与待构建状态不代表当前状态。**

## 2026-10-24 已恢复（以下10月21日停止点为历史记录）

单句补识别复核已完成：独立8项通过无新增Important/Critical；随后自审复现approve_cues清审核理由会丢原文记录，补回归先红后绿并将历史存入audio_event保留键_text_retry_history，原文格tooltip显示，确认审核/保存重开不丢，v1项目结构不变。全套90 passed in19.10s；真实Qt+JVNV CPU/CUDA各2条…→はぁ，模拟采用/确认审核后项目/历史/SRT通过；证据evaluation/vocal-retry-devices-2026-10-24.json。工具verify_vocal_retry.py新增--device，CPU/GPU结果分目录不覆盖。待本轮重建/五项包内验证/归档完成后再视为发布包更新；此前83测试ZIP尚不含此操作。

最新源码增量：按原计划同语言疑难重试加入“补识别选中句”。只重试选中句源时段，语言/音轨来自所属片段，基础模型路径与CPU/CUDA沿用当前设置，日语专用模型本次旁路，不更改全局设置。备选确认后采用，保留原文历史/时间/排除状态/其他字幕；失败取消拒绝或无文字均不动原文。7新回归先红后绿，全套90 passed in20.50s；真实Qt任务+CUDA+JVNV原音两条均…→はぁ，项目/SRT通过（模拟采用，不是人听审）。入口tools/verify_vocal_retry.py；细节见发声时标验证新增段。当前发布包仍a86094e/83测试版，源码增量正进行复核，之后需重建/五项验证/归档。不要重下模型语料。

最新构建：纯标点漏识别提示增量已在源码7275072重建；构建前83测试通过18.57s，新EXE中文路径/仅系统PATH五项验证再次通过，SHA256 `9ffa6397fbef9e6749918c8382c0169d591db507a186d6019d0e0526b3d1bff4`。归档仍用archive_release.py刷新，确切来源看build-info与SHA256SUMS。两条JVNV“…”片段已另用small CUDA实际输出“はぁ”，摘要evaluation/jvnv-alternatives-2026-10-24.json；尚未接产品自动替换。下一步针对纯标点的同语言疑难重试及污染风险实测，保留原始模型文字与审查依据；无需重下语料或模型。

最新增量：长视频30分钟尾部裁切/音画标记/双时间轴/项目保存/缓存清理通过，报告evaluation/long-media-2026-10-24.json。已取得JVNV v1作者独立台词+NV时间标签14条，GPU动漫路线完整/裁切28次完成：0自动排除，但2条喘息仅“…”；粗NV字幕候选IoU≥.3匹配9/14且27多余候选，不能视为精细定位通过。版本化JVNV两个JSON含参考/预测/时标/哈希与CCBYSA归属；详情 docs/发声时标验证-2026-10-24.md。新产品增量针对纯标点输出增加“未识别出文字”审核理由，原文不删不改；3新回归先红后绿，全套83 passed in18.96s。该增量尚需重建归档；当前ZIP仍eb7a1ec/80测试版。所有JVNV选定音频和标注已完成下载，不重下；下一步针对已知喘息漏失，而非继续普通朗读比较。

最新包内验证已完成：两项审查修复在运行时代码提交50ea494；已重构便携包（含原有模型/可选CUDA，不含Qwen），80测试构建前通过20.32s。新EXE中文联接路径、仅系统PATH五项实测全通过，新增哭声日语CUDA/独立对齐/AST，实际15条0重叠0排除；另含CPU裁切/SRT、短日语、英语CUDA、火焰环境音。报告 `evaluation/results/portable-current/report.json`；EXE SHA256 `81e8388bfbfb83e5b801a9d2192582e861a19d6a8c73ebc1abb54dcead2955ee`。此前“包仍3ce7927/重构待做”的段落为历史记录。ZIP与源码归档使用tools/archive_release.py，是否已刷新以release/SHA256SUMS.json和build-info为准，不以旧ZIP文件存在推断完成。

最新产品修复：只读审查完成，49专项通过、确认2Important；已新增3回归先红后绿并修复窗口上下文误触发全文回退，以及环境音联合规则忽略次高音乐/歌声的问题。全套80 passed in16.85秒，ESC脚步/火焰0导出、呼吸/笑声各1保留。用户已回复中文00-1906“感觉和音频一致”，仅这一例听感获反馈。代码修复后需新构建/验证/归档，旧发布包不含这两项修复；正在推进，不要误把旧build-info当新包。详情见声音专项文档新增10/24段。

最新主线复核：全套77测试本轮重跑通过24.25秒；新一轮只读审查已派回原review_local_subtitle代理，结果尚待回。GPU强歌声+6dB RMS混音small/anime各8条完成，均0排除候选，但small哭声产生长重复/感谢语，真实映射保留且标审核；anime较短也不代表音节正确。新脚本可选模型/设备/强度，证据`evaluation/vocal-bgm-stress-2026-10-24.json`。继续原声音专项与桌面闭环复核，不再无限扩展Qwen普通朗读对比。

最新校对材料：`tools/export_alignment_review.py`生成10组/22条中文SRT与原音，目录`evaluation/results/alignment-review-zh/`。10/10原文标点保留、零时长字符并入保留、7秒源偏移往返断言通过，时间轴4测试通过。用户可选试听中文首例的请求已发出，尚未收到答复；不重复要求其提供日语标注。仍不是独立绝对时间质量验收。后续可从材料开展听审与原计划剩余项，不要再重复模型下载和已完成比较。

最新：官方Qwen独立对齐器0.6B固定版本与完整权重校验通过，已完成中文CUDA20次、CPU20次和日语CUDA20次（原音/加2秒静音）。中文最大平移差异160ms、累计5零时长字符；日语最大2080ms、累计7零时长条目，仍有首词吞静音。模型/下载均已完成，不重下。版本化汇总 `evaluation/qwen-alignment-summary-2026-10-24.json`，入口 `tools/evaluate_qwen_alignment.py`，详细限制见GPU记录。下一步中文独立听审/时间参考与SRT工程验证；日语不替换现有路线。本轮未改产品代码。

后续补充：中文Qwen CPU10条完成，与CUDA10条文字逐条相同、raw CER14.04%、纯推理合计19.891秒。外部文字small CUDA对齐实验20次完成但发现首字固定从0起，加2秒静音仍从0起，最大偏移误差2秒；两条修复后词分组也变化。因此不直接接入产品，不能宣布字幕对齐通过。开发脚本 `tools/evaluate_external_alignment.py`、本地结果 `evaluation/results/fleurs/zh-external-alignment-cuda.json`；详情见10月24日GPU记录。下一步重点独立对齐器/有依据的语音边界处理及独立时间参考；不要重新跑已完成CPU文字比较。

用户已明确继续，目标重新active。GPU Torch轮子续传完成并通过完整官方SHA256；仅独立 `resources/eval-qwen` 升级为2.9.1+cu128，真实RTX5080矩阵计算通过。Qwen CUDA四语言FLEURS各10条实际完成，raw CER中日英韩14.04%/10.66%/4.16%/5.89%；中文相比small24.14%有可见错词改善，仍有错词与重复。见 `docs/GPU评测-2026-10-24.md`、版本化汇总 `evaluation/fleurs-comparison-2026-10-24.json`、新环境锁文件。下载及推理会话已完成，不要按旧记录重下载或重建环境。

本轮没有产品运行时代码变化，产品默认仍CPU、发布包仍3ce7927。下一步中文候选CPU质量及独立SRT对齐验证；此前Qwen漏哭声证据不因普通朗读成绩而失效。原计划剩余质量/干净环境/增量审查缺口仍未完成。

## 今晚停止点（用户准备休息）

用户要求再推进一会后存档，今晚停止工作，明天收到继续指令再恢复。Qwen GPU依赖下载已主动停止，下载会话93158已确认退出，不是失联或网络超时。保留44个完整8MiB分块、另有不完整分块，合计414,203,904字节；续传工具会按预期长度跳过完整分块、重取不完整分块。没有安装未完整校验的轮子；`resources/eval-qwen`仍是CPU版Torch。

明天直接从项目根目录执行以下命令续传（无需重下载模型或重新搭建产品环境）：

```powershell
.\.venv\Scripts\python.exe tools/fetch_dev_asset.py 'https://download-r2.pytorch.org/whl/cu128/torch-2.9.1%2Bcu128-cp312-cp312-win_amd64.whl' 2862033275 3a01f0b64c10a82d444d9fd06b3e8c567b1158b76b2764b8f51bfd8f535064b0 'resources/eval-wheels/torch-2.9.1+cu128-cp312-cp312-win_amd64.whl' --proxy http://127.0.0.1:7897 --revocation-best-effort
```

路线比较保存在`resources/eval-wheels/torch-cuda-source.json`：直连106566 B/s，代理128576 B/s；只为下载子进程设代理。完整SHA256通过后，才用`resources/eval-qwen/Scripts/python.exe -m pip install --no-deps <本地wheel路径>`替换独立评测环境的Torch；不要改产品venv。检查torch CUDA可用、5080设备名和实际张量计算，再执行`resources/eval-qwen/Scripts/python.exe tools/evaluate_fleurs_qwen.py --language zh --device cuda`。新脚本编译与`--help`通过，但GPU推理尚未执行；不声称QwenGPU已通过。它只评文本，没有字幕时间轴验收。

本次新增的是评测脚本/数据引用/恢复说明，没有产品运行时代码变化。77项产品测试为上一次结果，未冒充今晚重跑。发布包仍来自3ce7927，无需因开发评测脚本更新重新压缩2GB发布包。原计划的精确发声标注、对白叠歌声、干净Windows、增量审查仍未完成。

补充：FLEURS 中日英韩各10条真实朗读样本已完成small CPU基线，完整官方Parquet SHA256与40条音频/原文逐项比对通过。`evaluation/manifest.json`已登记引用、音频哈希与固定源版本；`tools/summarize_fleurs.py`可复核并汇总。raw CER依次24.14%、15.78%、4.26%、7.37%，含标点、仅首10行，无总体准确率结论。日语专用模型同组14.71%。这不是自然动画对白与发声音节验收，覆盖评分仍明确不通过。

用户要求开发测试优先GPU、产品默认CPU。`tools/evaluate_fleurs.py --language en --device cuda`实际10条完成，含逐条加载CPU27.141秒、CUDA15.270秒；CUDA raw CER4.45%与CPU4.26%存在数值路径差异，不承诺逐字相同。输出带设备后缀避免覆盖。Qwen评测环境仍需确认GPU版Torch安装与真实推理，准备脚本 `tools/prepare_torch_cuda.py`只比较进程级直连/代理，不改系统代理。当前发布EXE仍是3ce7927版本；这些评测脚本和资料更新未重新打包。

2026-10-21：目标继续有效，未标记完成。代码、个人试用包和声音专项已有进展；后续先读本文件和 `声音专项验证-2026-10-21.md`，不要重复搭环境或重新下载已有资源。

项目根目录 `D:/Documents/ChatGPT/LocalSubtitle`，分支 `feature/local-subtitle`。确切提交看 `git log -1`；便携目录 `release/LocalSubtitle`，压缩包、源码快照和 SHA256 清单位于 `release/`。

最新完整测试 77 passed in 17.75s。最新版实际 EXE 已从中文目录联接入口运行，在仅系统 PATH 下通过 CPU 探测/11秒裁切/两种SRT、日语专用+small独立对齐+AST、RTX5080 CUDA、火焰环境音误字幕候选四项。报告 `evaluation/results/portable-current/report.json`。这不是真正干净 Windows 系统的证明。

本轮修复：可选日语/声音辅助模型明确关闭状态重启后保留；原音模式不被资源发现覆盖；损坏偏好 JSON 类型与字段类型不会阻止启动；联合物理环境音分类、低人声信号与 ASR 无语音倾向，保守模式可恢复排除脚步/火焰误字幕。声音辅助默认审核模式保留文字，原始文本未被删除。取消与项目重定位恢复补充测试通过。

声音证据：JNV官方CC BY-SA 4.0，两位说话者12条指定发声文本，small/anime/Qwen CPU均产生12/12非空输出，但各有音节差异和重复；指定文本不是本项目逐音节人工听审，不能当成全面准确率。small与anime的JNV输出无新增排除；8个发声叠歌声构造样本无排除；用户哭声重跑16条，0排除。实际脚步/火焰旧误字幕4/1条，新保守模式导出0/0。长重复和虚假结束语仍可能在真实发声下出现，需要复核。

用户明确不懂日语，不能要求用户标注日语哭声音节。下一步继续找有独立转写/时间标注的授权资料；不要再把同一个标注问题交给用户。

Qwen3-ASR-0.6B已实际完成CPU文本对照，不再是“只调研”。独立环境 `resources/eval-qwen`，固定模型 `resources/models/qwen3-asr-0.6b`，权重1,876,091,704字节及SHA256已校验。中文TTS只有标点形式改善，韩语单样本CER相同；用户短片和长哭声中省略主要发声，不替换现有日语路线，不加入便携包。未测试Qwen独立时间对齐。原始结果 `evaluation/results/qwen-cpu/report.json`、`evaluation/results/jnv/qwen.json`，安装/运行脚本与锁文件在 tools/ 和 evaluation/。

下载：仅当前进程选路，不开TUN、不改系统代理。官方HF直连超时/代理TLS失败，hf-mirror直连用于Qwen；PyTorch CPU代理较快；JNV代理明显较快。Aliyun的numpy2.5.4及llvmlite0.50.0发生哈希错误，均拒绝安装；固定旧版本科学库按官方PyPI哈希验证成功，从本地轮子安装。不要跳过校验或重新安装到产品venv。

本轮只读审查代理 `/root/review_local_subtitle` 因额度限制终止，未生成有效本轮审查结论。不要把它视作审查通过；前一次存档审查的四项修复仍有效。

剩余原计划：四语言自然对白独立参考与代表性质量覆盖；发声音节与精细事件时间标注；真实对白叠歌声污染评估；真正无开发环境Windows验证；本轮增量独立复核。目前评分器明确缺覆盖，不能以77项测试或能生成SRT宣布全目标完成。可继续推进公开参考数据与功能验收，暂无理由暂停或标记blocked。
