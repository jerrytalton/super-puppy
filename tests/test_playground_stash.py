"""A run that finishes after the user switched tools is stashed as HTML and
put back with innerHTML when they return. Its text is model output and
error text: unescaped, a reply holding <img src=x onerror=…> runs script,
which the CSP allows ('unsafe-inline') and which can read the token the
Playground keeps in localStorage."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

TOOLS_HTML = Path(__file__).resolve().parent.parent / "app" / "tools.html"
HOSTILE = '<img src=x onerror="alert(1)"> & "q"'


def _function_source(html: str, name: str) -> str:
    match = re.search(rf"^function {name}\(.*?^\}}\n", html, re.S | re.M)
    assert match, f"tools.html has no {name}()"
    return match.group(0)


def _stash(data: dict) -> dict:
    html = TOOLS_HTML.read_text()
    script = (
        "let _authToken = 'sekret';\n"
        + "".join(_function_source(html, name) for name in
                  ("_authedMediaUrl", "_escAttr", "_stashedOutputHtml"))
        + f"process.stdout.write(JSON.stringify(_stashedOutputHtml({json.dumps(data)})));"
    )
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


@needs_node
@pytest.mark.parametrize("data", [
    {"error": HOSTILE},
    {"result": HOSTILE},
    {"result": HOSTILE, "audio_path": "/tmp/a.wav"},
    {"result": HOSTILE, "image_path": "/tmp/a.png"},
    {"result": HOSTILE, "video_path": "/tmp/a.mp4"},
], ids=["error", "result", "audio", "image", "video"])
def test_stashed_text_is_escaped(data):
    stashed = _stash(data)["html"]
    assert "<img src=x" not in stashed
    assert "&lt;img src=x" in stashed


@needs_node
def test_a_quote_in_a_media_path_stays_inside_the_download_handler():
    stashed = _stash({"result": "ok", "image_path": "/tmp/it's.png"})["html"]
    handler = re.search(r'onclick="([^"]*)"', stashed).group(1)
    assert re.fullmatch(r"downloadFile\(&quot;[^\"]*&quot;,'image\.png'\);return false", handler)
