import base64
import io
import os
from pathlib import Path
import re
import time
from urllib.parse import quote, urljoin, urlsplit
import uuid

import numpy as np
from PIL import Image, ImageOps
import requests
import torch

DEFAULT = "https://cliprelayai.com/v1"
ALLOWED_HOSTS = frozenset({"cliprelayai.com", "www.cliprelayai.com", "api.cliprelayai.com"})
VIDEO = {
    "seedance-2.5": (4, 30, ("480p", "720p", "1080p", "4k")),
    "happywan": (2, 45, ("480p", "720p", "1080p")),
    "kling-4.5-preview": (4, 45, ("480p", "1080p")),
    "kling-4.0": (3, 15, ("720p", "1080p")),
    "wan-3.0": (2, 30, ("480p", "720p", "1080p")),
}


def _parse_https_base(raw_url):
    u = urlsplit(raw_url)
    if u.scheme != "https" or not u.hostname or u.username or u.password or u.query or u.fragment:
        raise ValueError("Use an HTTPS API base URL without credentials or query.")
    return u


def connect(api_key, base_url):
    env_base = os.getenv("CLIPRELAY_BASE_URL", "").strip().rstrip("/")
    if env_base:
        _parse_https_base(env_base)
    trusted = env_base or DEFAULT
    base = base_url.strip().rstrip("/") or trusted
    u = _parse_https_base(base)
    is_env_base = bool(env_base) and base == env_base
    is_allowed_host = u.hostname.lower() in ALLOWED_HOSTS and u.port in (None, 443)
    if not is_env_base and not is_allowed_host:
        raise ValueError("API base URL must use an allow-listed ClipRelay host or match CLIPRELAY_BASE_URL.")
    key = api_key.strip()
    if not key and base != trusted:
        raise ValueError("Set CLIPRELAY_BASE_URL to authorize this endpoint for your environment key.")
    key = key or os.getenv("CLIPRELAY_API_KEY", "").strip()
    if not key.startswith("sk-") or len(key) <= 3:
        raise ValueError("Set CLIPRELAY_API_KEY or enter a ClipRelay key.")
    return base, {"Authorization": "Bearer " + key}


def api(connection, path, method="POST", timeout=600, **kwargs):
    base, headers = connection
    try:
        with requests.request(method, base + path, headers=headers, timeout=(15, timeout),
                              allow_redirects=False, **kwargs) as r:
            if not 200 <= r.status_code < 300:
                raise RuntimeError(f"ClipRelay HTTP {r.status_code}. Check key, balance and parameters.")
            obj = r.json()
    except (requests.RequestException, ValueError):
        raise RuntimeError("Network or JSON error. Check ClipRelay history before resubmitting.") from None
    if not isinstance(obj, dict) or (obj.get("error") and not obj.get("status")):
        raise RuntimeError("ClipRelay returned an error or invalid response.")
    return obj


def download(base, url, output):
    if not isinstance(url, str) or not url.strip():
        raise RuntimeError("Missing media URL.")
    base_parts = urlsplit(base)
    allowed_hosts = ALLOWED_HOSTS | ({base_parts.hostname.lower()} if base_parts.hostname else set())
    url = urljoin(base + "/", url)
    u = urlsplit(url)
    host = (u.hostname or "").lower()
    allowed_port = u.port in (None, 443) or (
        base_parts.hostname and host == base_parts.hostname.lower() and u.port == base_parts.port
    )
    if u.scheme != "https" or not host or u.username or u.password or host not in allowed_hosts or not allowed_port:
        raise RuntimeError("Media URL host is not allow-listed.")
    # Signed links require no API key; redirects are disabled to prevent SSRF hops.
    try:
        with requests.get(url, stream=True, timeout=(15, 120), allow_redirects=False) as r:
            if not 200 <= r.status_code < 300:
                raise RuntimeError("Media download failed. Check the result in ClipRelay history.")
            for chunk in r.iter_content(1024 * 1024):
                output.write(chunk)
    except requests.RequestException:
        raise RuntimeError("Media download failed. Check the result in ClipRelay history.") from None
    return url


def string(default="", **kwargs):
    return ("STRING", dict(default=default, **kwargs))


def inputs(required, **optional):
    return {"required": required, "optional": dict(
        api_key=string(tooltip="Saved in workflows. Prefer CLIPRELAY_API_KEY."),
        base_url=string(tooltip="Blank uses CLIPRELAY_BASE_URL or " + DEFAULT + " (allow-listed hosts only)"), **optional)}


def clean(text):
    if not text.strip():
        raise ValueError("Model and prompt cannot be empty.")
    return text.strip()


class ClipRelayImageGenerate:
    CATEGORY = "ClipRelay"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE",)

    @classmethod
    def INPUT_TYPES(cls):
        return inputs(dict(model=(["seedream-5.5", "nano-banana-pro", "gpt-image-2.6"],),
                           prompt=string(multiline=True), aspect_ratio=string("1:1"),
                           resolution=(["1k", "2k", "4k"],)), model_override=string())

    def generate(self, model, prompt, aspect_ratio, resolution, api_key="", base_url="", model_override=""):
        model = model_override.strip() or model
        if model == "seedream-5.5" and resolution == "4k":
            raise ValueError("Seedream 5.5 supports 1k and 2k.")
        c = connect(api_key, base_url)
        reply = api(c, "/images/generations", json=dict(
            model=model, prompt=clean(prompt), aspect_ratio=aspect_ratio, resolution=resolution, n=1))
        try:
            item = reply["data"][0]
            buf = io.BytesIO()
            if "b64_json" in item:
                buf.write(base64.b64decode(item["b64_json"], validate=True))
            else:
                download(c[0], item["url"], buf)
            buf.seek(0)
            with Image.open(buf) as image:
                pixels = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.float32)
        except (IndexError, KeyError, TypeError, ValueError, OSError):
            raise RuntimeError("Missing or invalid generated image.") from None
        return (torch.from_numpy(pixels / 255).unsqueeze(0),)


def frame_png(frame):
    if frame.ndim != 4 or frame.shape[0] != 1 or frame.shape[-1] not in (3, 4):
        raise ValueError("Connect one RGB or RGBA IMAGE as first_frame.")
    pixels = frame[0].detach().cpu().clamp(0, 1).mul(255).round().byte().numpy()
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return buf.getvalue()


def poll(c, task, reply, timeout):
    from comfy.model_management import throw_exception_if_processing_interrupted

    deadline = time.monotonic() + timeout
    while True:
        throw_exception_if_processing_interrupted()
        status = reply.get("status")
        if status == "completed":
            return reply.get("video_url") or reply.get("url") or reply.get("result_url")
        if status in ("failed", "cancelled", "canceled", "expired"):
            raise RuntimeError(f"Video task {status}. Check ClipRelay history.")
        if status not in ("queued", "pending", "processing", "in_progress"):
            raise RuntimeError("Unknown video status.")
        time.sleep(min(5, max(0, deadline - time.monotonic())))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Polling timed out. The remote task may still be running.")
        reply = api(c, "/video/generations/" + quote(task, safe=""), "GET", timeout=min(60, remaining))


class ClipRelayVideoGenerate:
    CATEGORY = "ClipRelay"
    FUNCTION = "generate"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_path", "video_url")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return inputs(dict(model=(list(VIDEO),), prompt=string(multiline=True),
                           aspect_ratio=string("16:9"), resolution=(["720p", "480p", "1080p", "4k"],),
                           duration=("INT", {"default": 5, "min": 2, "max": 45})),
                      first_frame=("IMAGE",), resume_task_id=string(),
                      timeout_seconds=("INT", {"default": 900, "min": 10, "max": 7200}))

    def generate(self, model, prompt, aspect_ratio, resolution, duration, api_key="", base_url="",
                 first_frame=None, resume_task_id="", timeout_seconds=900):
        import folder_paths

        c = connect(api_key, base_url)
        folder = Path(folder_paths.get_output_directory()).resolve() / "ClipRelay"
        folder.mkdir(parents=True, exist_ok=True)
        task = resume_task_id.strip()
        reply = {"status": "pending"}
        if not task:
            low, high, sizes = VIDEO[model]
            if not low <= duration <= high or resolution not in sizes:
                raise ValueError(f"{model} supports {low}-{high}s and {', '.join(sizes)}.")
            body = dict(model=model, prompt=clean(prompt), aspect_ratio=aspect_ratio,
                        resolution=resolution, duration=duration, mode="text")
            if first_frame is None:
                reply = api(c, "/video/generations", json=body)
            else:
                body["mode"] = "frames"
                reply = api(c, "/video/generations", data=body,
                            files={"first_frame": ("frame.png", frame_png(first_frame), "image/png")})
            task = reply.get("task_id") or reply.get("id")
        if not isinstance(task, str) or not re.fullmatch(r"[A-Za-z0-9_:.\-]+", task) or task in (".", ".."):
            raise RuntimeError("Invalid task ID. Check ClipRelay history before resubmitting.")
        print(f"ClipRelay video task: {task}")
        path = folder / (uuid.uuid4().hex + ".mp4")
        partial = path.with_suffix(".part")
        try:
            link = poll(c, task, reply, timeout_seconds)
            with partial.open("w+b") as f:
                url = download(c[0], link, f)
                f.seek(0)
                if f.read(12)[4:8] != b"ftyp":
                    raise RuntimeError("Expected MP4 content.")
            partial.replace(path)
        except (RuntimeError, OSError) as exc:
            raise RuntimeError(f"{exc} Task ID: {task}") from None
        finally:
            partial.unlink(missing_ok=True)
        return str(path), url


class ClipRelayLLMChat:
    CATEGORY = "ClipRelay"
    FUNCTION = "chat"
    RETURN_TYPES = ("STRING",)

    @classmethod
    def INPUT_TYPES(cls):
        return inputs(dict(model=string("deepseek-v4.1-flash"), prompt=string(multiline=True),
                           system_prompt=string("Expand the visual prompt. Return only the prompt.", multiline=True)))

    def chat(self, model, prompt, system_prompt, api_key="", base_url=""):
        messages = []
        if system_prompt.strip():
            messages.append(dict(role="system", content=system_prompt.strip()))
        messages.append(dict(role="user", content=clean(prompt)))
        reply = api(connect(api_key, base_url), "/chat/completions",
                    json=dict(model=clean(model), messages=messages, stream=False))
        try:
            result = reply["choices"][0]["message"]["content"]
            if isinstance(result, str) and result.strip():
                return (result.strip(),)
        except (TypeError, IndexError, KeyError):
            pass
        raise RuntimeError("No text in chat response.")


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (
    ClipRelayImageGenerate, ClipRelayVideoGenerate, ClipRelayLLMChat)}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ClipRelayImageGenerate": "ClipRelay Image Generate",
    "ClipRelayVideoGenerate": "ClipRelay Video Generate",
    "ClipRelayLLMChat": "ClipRelay LLM Chat",
}
