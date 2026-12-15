import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import requests
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cr_test", ROOT / "__init__.py")
pack = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pack
spec.loader.exec_module(pack)
n = pack.nodes
KEY = "sk-" + "dummy"
MP4 = bytes.fromhex("000000186674797069736f6d")


def response(data, code=200):
    r = requests.Response()
    r.status_code = code
    r._content = data if isinstance(data, bytes) else json.dumps(data).encode()
    r._content_consumed = True
    return r


class Nodes(unittest.TestCase):
    def mock(self, p):
        result = p.start()
        self.addCleanup(p.stop)
        return result

    def setUp(self):
        self.mock(patch.dict(os.environ, CLIPRELAY_API_KEY=KEY, CLIPRELAY_BASE_URL=""))
        self.mock(patch("requests.Session.send", side_effect=AssertionError("Network disabled")))
        self.api = self.mock(patch("requests.request"))
        self.get = self.mock(patch("requests.get"))
        self.mock(patch.object(n, "time", Mock(monotonic=lambda: 0)))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.mock(patch.dict(sys.modules, {
            "folder_paths": Mock(get_output_directory=lambda: tmp.name),
            "comfy.model_management": Mock(),
        }))

    def video(self, **kwargs):
        return n.ClipRelayVideoGenerate().generate("kling-4.0", "pan", "16:9", "720p", 5, **kwargs)

    def test_registration(self):
        names = {"ClipRelayImageGenerate", "ClipRelayVideoGenerate", "ClipRelayLLMChat"}
        self.assertEqual(names, set(pack.NODE_CLASS_MAPPINGS))
        self.assertEqual(names, set(pack.NODE_DISPLAY_NAME_MAPPINGS))
        for cls in pack.NODE_CLASS_MAPPINGS.values():
            self.assertTrue(callable(getattr(cls(), cls.FUNCTION)))
            self.assertIsInstance(cls.RETURN_TYPES, tuple)
            self.assertIn("api_key", cls.INPUT_TYPES()["optional"])

    def test_workflows(self):
        files = list((ROOT / "workflows").glob("*.json"))
        self.assertEqual(len(files), 4)
        for path in files:
            graph = json.loads(path.read_text())
            nodes = {v["id"]: v for v in graph["nodes"]}
            for link, src, out, dst, slot, typ in graph["links"]:
                port = nodes[src]["outputs"][out]
                self.assertIn(link, port["links"])
                self.assertEqual(port["type"], typ)
                self.assertEqual(nodes[dst]["inputs"][slot]["link"], link)
            for v in nodes.values():
                if v["type"].startswith("ClipRelay"):
                    spec = pack.NODE_CLASS_MAPPINGS[v["type"]].INPUT_TYPES()
                    widgets = [k for group in spec.values() for k in group if k != "first_frame"]
                    self.assertEqual(len(widgets), len(v["widgets_values"]))
                    self.assertEqual(v["widgets_values"][widgets.index("api_key")], "")

    def test_image(self):
        buf = io.BytesIO()
        Image.new("RGB", (3, 2), "red").save(buf, format="PNG")
        self.api.return_value = response({"data": [{"url": "/img"}]})
        self.get.return_value = response(buf.getvalue())
        x, = n.ClipRelayImageGenerate().generate("seedream-5.5", "boat", "1:1", "2k")
        self.assertEqual(x.shape, (1, 2, 3, 3))
        self.assertEqual(x.dtype, torch.float32)
        self.assertEqual(x[0, 0, 0].tolist(), [1, 0, 0])
        self.assertEqual(self.api.call_args.args, ("POST", n.DEFAULT + "/images/generations"))
        self.assertEqual(self.api.call_args.kwargs["json"], dict(
            model="seedream-5.5", prompt="boat", aspect_ratio="1:1", resolution="2k", n=1))
        self.assertNotIn("headers", self.get.call_args.kwargs)

    def test_chat(self):
        self.api.return_value = response({"choices": [{"message": {"content": "boat"}}]})
        with patch.dict(os.environ, CLIPRELAY_BASE_URL="https://example.org/v1"):
            self.assertEqual(n.ClipRelayLLMChat().chat("llm", "idea", "expand", KEY+"2",
                                                     "https://example.org/v1/"), ("boat",))
        call = self.api.call_args
        self.assertEqual(call.args, ("POST", "https://example.org/v1/chat/completions"))
        self.assertEqual(call.kwargs["headers"]["Authorization"], "Bearer "+KEY+"2")
        self.assertEqual(call.kwargs["json"], dict(model="llm", stream=False, messages=[
            dict(role="system", content="expand"), dict(role="user", content="idea")]))

    def test_poll_and_save(self):
        self.api.side_effect = [response(x) for x in [
            dict(task_id="t", status="queued"),
            dict(status="in_progress", poll_state="transient_error"),
            dict(status="completed", video_url="/v1/videos/t/content")]]
        self.get.return_value = response(MP4)
        path, url = self.video()
        self.assertEqual(Path(path).read_bytes(), MP4)
        self.assertEqual(url, n.DEFAULT+"/videos/t/content")
        post, *polls = self.api.call_args_list
        self.assertEqual(post.args, ("POST", n.DEFAULT+"/video/generations"))
        self.assertEqual(post.kwargs["json"], dict(mode="text", model="kling-4.0",
                         prompt="pan", duration=5, aspect_ratio="16:9", resolution="720p"))
        self.assertEqual(len(polls), 2)
        for call in polls:
            self.assertEqual(call.args, ("GET", n.DEFAULT+"/video/generations/t"))
            self.assertEqual(call.kwargs["headers"]["Authorization"], "Bearer "+KEY)

    def test_frame_and_terminal_failure(self):
        self.api.return_value = response(dict(id="abc", status="failed"))
        with self.assertRaisesRegex(RuntimeError, "failed.*abc"):
            self.video(first_frame=torch.ones((1, 3, 4, 3)))
        kw = self.api.call_args.kwargs
        self.assertEqual(kw["data"]["mode"], "frames")
        with Image.open(io.BytesIO(kw["files"]["first_frame"][1])) as img:
            self.assertEqual(img.size, (4, 3))
        self.get.assert_not_called()

    def test_timeout(self):
        self.api.return_value = response(dict(id="abc", status="in_progress"))
        n.time.monotonic = Mock(side_effect=[0, 1, 11])
        with self.assertRaisesRegex(RuntimeError, "timed out.*abc"):
            self.video(timeout_seconds=10)
        self.assertEqual(self.api.call_count, 1)

    def test_resume_invalid_media(self):
        self.api.return_value = response(dict(status="completed", url="/clip"))
        self.get.return_value = response(b"<html>")
        with self.assertRaisesRegex(RuntimeError, "MP4"):
            self.video(resume_task_id="abc")
        self.assertEqual(self.api.call_args.args[0], "GET")
        self.assertEqual(list((self.folder / "ClipRelay").iterdir()), [])

    def test_bad_responses(self):
        for r in [response({}, 401), response(b"broken"), response({}),
                  response(dict(id="t", status="mystery")), response(dict(id="t", status="completed"))]:
            with self.subTest(r=r), self.assertRaises(RuntimeError):
                self.api.return_value = r
                self.video()

    def test_secret_protection(self):
        with self.assertRaises(ValueError):
            self.video(base_url="https://example.org/v1")
        with patch.dict(os.environ, CLIPRELAY_API_KEY=""), self.assertRaises(ValueError):
            self.video()
        self.api.assert_not_called()
        self.api.side_effect = requests.Timeout(KEY)
        with self.assertRaises(RuntimeError) as exc:
            self.video()
        self.assertNotIn(KEY, str(exc.exception))
        self.assertEqual(self.api.call_count, 1)

    def test_happywan_45s_and_gpt_image_2_6(self):
        video_inputs = n.ClipRelayVideoGenerate.INPUT_TYPES()["required"]
        self.assertIn("happywan", video_inputs["model"][0])
        self.assertEqual(video_inputs["duration"][1]["max"], 45)
        image_inputs = n.ClipRelayImageGenerate.INPUT_TYPES()["required"]
        self.assertIn("gpt-image-2.6", image_inputs["model"][0])
        self.api.side_effect = [
            response(dict(task_id="hw45", status="completed", video_url="/v1/videos/hw45/content")),
        ]
        self.get.return_value = response(MP4)
        path, _ = n.ClipRelayVideoGenerate().generate("happywan", "long shot", "16:9", "720p", 45)
        self.assertEqual(Path(path).read_bytes(), MP4)
        with self.assertRaises(ValueError):
            n.ClipRelayVideoGenerate().generate("happywan", "too long", "16:9", "720p", 46)
        with self.assertRaises(ValueError):
            n.ClipRelayVideoGenerate().generate("happywan", "4k unsupported", "16:9", "4k", 10)
        # kling-4.5-preview: 4-45s, 480p draft / 1080p only
        self.assertIn("kling-4.5-preview", video_inputs["model"][0])
        self.api.side_effect = [
            response(dict(task_id="k45", status="completed", video_url="/v1/videos/k45/content")),
        ]
        self.get.return_value = response(MP4)
        path45, _ = n.ClipRelayVideoGenerate().generate("kling-4.5-preview", "cinematic shot", "16:9", "480p", 45)
        self.assertEqual(Path(path45).read_bytes(), MP4)
        with self.assertRaises(ValueError):
            n.ClipRelayVideoGenerate().generate("kling-4.5-preview", "720p unsupported", "16:9", "720p", 5)

    def test_base_url_allowlist_and_upload_protection(self):
        # Workflow-chosen non-allowlisted base_url must be rejected even with an inline api_key,
        # preventing SSRF and unauthorized first_frame image exfiltration.
        for bad_url in ("https://evil.example/v1", "https://127.0.0.1/v1", "https://cliprelayai.com:8443/v1"):
            with self.subTest(bad_url=bad_url), self.assertRaises(ValueError):
                n.ClipRelayImageGenerate().generate("seedream-5.5", "boat", "1:1", "1k", api_key=KEY, base_url=bad_url)
            with self.subTest(upload=bad_url), self.assertRaises(ValueError):
                self.video(api_key=KEY, base_url=bad_url, first_frame=torch.ones((1, 3, 4, 3)))
        self.api.assert_not_called()
        self.get.assert_not_called()

        # Official allow-listed host is permitted
        self.api.return_value = response(dict(id="ok1", status="completed", video_url="/v1/videos/ok1/content"))
        self.get.return_value = response(MP4)
        path, url = self.video(api_key=KEY, base_url="https://api.cliprelayai.com/v1", first_frame=torch.ones((1, 3, 4, 3)))
        self.assertEqual(Path(path).read_bytes(), MP4)
        self.assertEqual(url, "https://api.cliprelayai.com/v1/videos/ok1/content")
        self.assertEqual(self.api.call_args.args, ("POST", "https://api.cliprelayai.com/v1/video/generations"))
        self.assertIs(self.get.call_args.kwargs["allow_redirects"], False)

    def test_download_blocks_unlisted_host_and_redirects(self):
        # Unlisted media host must be rejected before issuing requests.get
        self.api.return_value = response({"data": [{"url": "https://127.0.0.1/secret.png"}]})
        with self.assertRaises(RuntimeError):
            n.ClipRelayImageGenerate().generate("seedream-5.5", "boat", "1:1", "1k")
        self.get.assert_not_called()

        self.api.return_value = response(dict(id="vid1", status="completed", video_url="https://evil.example/out.mp4"))
        with self.assertRaises(RuntimeError):
            self.video()
        self.get.assert_not_called()

        # Redirects (3xx) must never be followed
        redir = response(b"", 302)
        redir.headers["Location"] = "http://127.0.0.1:8188/internal"
        self.api.return_value = response(dict(id="vid2", status="completed", video_url="/v1/videos/vid2/content"))
        self.get.return_value = redir
        with self.assertRaises(RuntimeError):
            self.video()
        self.assertIs(self.get.call_args.kwargs["allow_redirects"], False)
        self.assertEqual(self.get.call_count, 1)
