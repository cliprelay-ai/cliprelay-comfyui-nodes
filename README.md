# ClipRelay AI for ComfyUI

用一把 ClipRelay 密钥在 ComfyUI 中扩写提示词、生成图片和视频。推理在云端运行，无需下载模型权重。**运行生成节点会消耗账户余额。**

[创建 API Key · 查看调用记录](https://cliprelayai.com/relay) ｜ [实时价格与模型规格](https://cliprelayai.com/pricing)

## 安装

在 ComfyUI 根目录（包含 `main.py`）打开终端，激活运行 ComfyUI 的 Python 环境。

```sh
git clone https://github.com/cliprelay-ai/cliprelay-comfyui-nodes.git custom_nodes/cliprelay-comfyui-nodes
python -m pip install -r custom_nodes/cliprelay-comfyui-nodes/requirements.txt
```

Windows 便携版在上述目录用 `..\python_embeded\python.exe` 替换 `python`。节点复用 ComfyUI 的 PyTorch、NumPy 和 Pillow，仅声明 HTTP 客户端 requests。已安装兼容版本时无需额外下载。

## 配置密钥

推荐在启动 ComfyUI 的终端设置 `CLIPRELAY_API_KEY`，然后从同一终端启动或重启 ComfyUI。以下命令会隐藏输入。

**PowerShell**

```powershell
$env:CLIPRELAY_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'ClipRelay API Key' -AsSecureString)).Password
```

**Bash**

```bash
read -rsp 'ClipRelay API Key: ' CLIPRELAY_API_KEY
export CLIPRELAY_API_KEY
```

也可在节点的 `api_key` 填入以 `sk-` 开头的密钥，优先于环境变量。**输入框内容可能以明文写入工作流、历史和图片元数据。分享前检查文件，已泄露的密钥应立即撤销。** 仅运行可信工作流。

`base_url` 留空时读取 `CLIPRELAY_BASE_URL`，默认使用 `https://cliprelayai.com/v1`。出于安全限制（防止分享的工作流发起 SSRF 或把本地 `first_frame` 图片上传到任意地址），`base_url` 与媒体下载链接均只允许官方白名单域名（`cliprelayai.com` / `www.cliprelayai.com` / `api.cliprelayai.com`）或启动环境中通过 `CLIPRELAY_BASE_URL` 明确授权的 HTTPS 地址，且媒体下载强制禁用重定向。

## 导入工作流

重启后刷新网页，搜索 **ClipRelay**，或把 [workflows](workflows/) 中任一 JSON 拖进画布，也可通过 Workflow → Open 打开。检查模型、分辨率、时长和提示词后点击 Run。

| 示例 | 运行内容 |
|---|---|
| [image](workflows/image.json) | Seedream 生图 → Save Image |
| [chat-to-image](workflows/chat-to-image.json) | DeepSeek 扩写 → Seedream 生图 → Save Image，涉及两次计费 |
| [text-to-video](workflows/text-to-video.json) | Wan 文生视频 → 显示本地路径 |
| [image-to-video](workflows/image-to-video.json) | 先在 Load Image 选择自己的图片，再生成 Wan 视频 |

## 节点

- **ClipRelayImageGenerate** 使用 `POST /v1/images/generations`，每次返回一张 RGB `IMAGE`（float32，形状 [1,H,W,3]，范围 0–1）。`model_override` 可填其他支持相同参数的在架生图模型 ID。
- **ClipRelayVideoGenerate** 使用 `POST /v1/video/generations`。留空 `first_frame` 为文生视频，连接单张 `IMAGE` 时上传 PNG 作为首帧。每 5 秒通过 `GET /v1/video/generations/{task_id}` 查询，默认等待 900 秒。MP4 存在运行 ComfyUI 的机器上，位于输出目录的 `ClipRelay/`。两个 STRING 输出依次为绝对路径、临时签名 URL。持有链接的人可能访问成片，请勿公开。
- **ClipRelayLLMChat** 使用 `POST /v1/chat/completions`，可替换文本模型 ID 和系统提示词。将 STRING 输出连到图片或视频的 `prompt`。

相同输入可能命中 ComfyUI 缓存。需要重新生成时修改提示词。节点不会自动重发生成请求。超时或中断本地执行不会取消远端任务，先检查[调用记录](https://cliprelayai.com/relay)。视频可在单独的节点填入控制台打印的 `resume_task_id`，用原密钥继续查询和下载。此时跳过视频提交，断开其他付费节点以免它们运行。新建任务前清空此字段。

## 参考售价（USD）

取自 2026-12-13 更新的 ClipRelay 定价配置零售价。下表为快照，运行前请核对[实时价格](https://cliprelayai.com/pricing)。视频按秒、图片按张计费。横线表示该档不可选。

| 视频模型 | 时长 | 480p | 720p | 1080p | 4K |
|---|---:|---:|---:|---:|---:|
| seedance-2.5 | 4–30 秒 | 0.0869 | 0.189 | 0.479 | 0.769 |
| happywan | 2–45 秒 | 0.029 | 0.058 | 0.116 | — |
| kling-4.5-preview | 4–45 秒 | 0.039 | — | 0.157 | — |
| kling-4.0 | 3–15 秒 | — | 0.1256 | 0.188 | — |
| wan-3.0 | 2–30 秒 | 0.023 | 0.052 | 0.11 | — |

| 图片模型 | 1K | 2K | 4K |
|---|---:|---:|---:|
| seedream-5.5 | 0.009 | 0.017 | — |
| nano-banana-pro | 0.026 | 0.03 | 0.034 |
| gpt-image-2.6 | 0.015 | 0.018 | 0.02 |

默认文本模型 `deepseek-v4.1-flash` 每百万 token 的输入价为 $0.09，缓存命中价为 $0.0018，输出价为 $0.36。

## 离线测试

在仓库目录使用 ComfyUI 的 Python 环境运行。测试模拟 HTTP 并阻断真实请求，无需密钥。

```sh
python -m unittest discover -s tests -v
```

## Related ClipRelay Repositories

[ClipRelay AI](https://cliprelayai.com) · [GitHub organization](https://github.com/cliprelay-ai)

[Remote MCP](https://github.com/cliprelay-ai/cliprelay-ai-mcp) · [Brand knowledge base](https://github.com/cliprelay-ai/brand-knowledge-base) · [Seedance 2.5](https://github.com/cliprelay-ai/seedance-2-5-api-starter) · [Kling 4.0](https://github.com/cliprelay-ai/kling-4-0-api-starter) · [Claude Code](https://github.com/cliprelay-ai/claude-code-gateway-setup) · [n8n](https://github.com/cliprelay-ai/n8n-ai-video-workflows)
