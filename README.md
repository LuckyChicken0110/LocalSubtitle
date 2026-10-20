# LocalSubtitle

Windows 原生桌面视频裁切与本地字幕工具。Python 3.12 + PySide6，默认 CPU INT8，CUDA 可选；不使用 WebUI，不上传视频。

当前为开发版：人物特殊发声与背景歌声抑制尚未完成专项验收，不能当作可靠自动成品字幕。

## 开发运行

```powershell
.\.venv\Scripts\python.exe -m local_subtitle.app
.\.venv\Scripts\python.exe -m pytest -q
```

依赖基线见 requirements-lock.txt。媒体工具使用 BtbN LGPL shared FFmpeg，放在 resources/ffmpeg/<发行目录>/bin/；模型放在 resources/models/whisper-small，或通过界面导入本地 CTranslate2 Whisper 模型。

## 使用

1. 打开视频，选择音轨和语言。自动建立全片片段；要改语言，点“更新选中”。
2. 设置入点和出点后点“添加片段”。首次添加手动片段替换默认全片；其他识别片段不能重叠，可留空隙。
3. 每个片段分别选语言，点“更新选中”保存修改。可回放、缓存，或另存 MP4 和从零开始的 SRT。
4. 在“模型与资源”中导入模型，选择 CPU 或 CUDA，然后生成字幕。模型缺失不影响裁切。
5. 双击字幕回听并编辑时间和原文；可补录发声、删除误识别的背景歌声，确认审核状态。
6. “导出原视频 SRT”保留原视频时间轴；“保存项目”保留片段、审核状态和编辑，后续可重新打开。

自动生成字幕不等于人工校对：尤其检查短促发声、拖长音、尖叫与背景歌声。重识别会替换对应片段字幕，运行前先保存需要保留的修改。

## 下载与缓存

模型约 464 MiB。支持官方站点或显式选择 hf-mirror 镜像；下载代理只属于本次 HTTP 客户端，留空即直连，不修改系统设置。模型 SHA-256 校验通过后才移入可用目录。下载失败可重新下载或离线导入。

缓存和偏好默认在 Qt 的 AppLocalDataLocation 下，界面提供缓存清理。另存视频、原视频和模型不属于可清理的媒体缓存。

## 平台与已知边界

Windows 为首版；macOS 需要独立构建、签名及媒体/后端验证。CUDA 需要兼容驱动和运行时 DLL，缺失时子进程返回具体错误，可切回 CPU。当前目标机检测到 GPU，但 CUDA 推理缺少 cublas64_12.dll，尚未验收通过。

裁切重新编码为 H.264（OpenH264）/AAC MP4，边界受帧率和采样粒度影响。输入格式取决于实际编解码支持。背景歌声自动排除与非语言发声识别效果仍需专项验证；当前没有宣称已实现可靠的歌声剔除。

## 打包

```powershell
tools\build.ps1
```

产物在 release/LocalSubtitle/，双击 LocalSubtitle.exe。便携目录必须整体保留，可独立导入模型。组件来源与许可证见 THIRD_PARTY_NOTICES.md；主程序源代码采用 MIT，第三方组件保持各自许可。
