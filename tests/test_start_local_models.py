"""bin/start-local-models on a laptop: it starts nothing while the laptop is
using the desktop's models. Runs the real script against a stand-in desktop.
"""

import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from tests._two_macs import Backend
from tests.test_core import menubar

SCRIPT = Path(__file__).resolve().parent.parent / "bin/start-local-models"


@pytest.fixture
def desktop():
    backend = Backend("desktop", [])
    yield backend
    backend.close()


@pytest.fixture
def laptop(tmp_path):
    """Runs the script in a home with no MLX settings, where starting the
    servers ends at "MLX config not found". Ollama always looks up."""
    (tmp_path / "bin").mkdir()
    pgrep = tmp_path / "bin/pgrep"
    pgrep.write_text("#!/bin/sh\nexit 0\n")
    pgrep.chmod(0o755)
    settings = tmp_path / ".config/local-models"
    settings.mkdir(parents=True)
    (settings / "network.conf").write_text('TAILSCALE_HOSTNAME="big-mac"\nIS_SERVER=false\n')

    def run(*arguments: str, route: dict | None) -> str:
        if route is not None:
            (settings / "mcp_route.json").write_text(json.dumps(route))
        done = subprocess.run(
            ["bash", str(SCRIPT), *arguments], capture_output=True, text=True, timeout=60,
            env={**os.environ, "HOME": str(tmp_path), "PATH": f"{tmp_path}/bin:/opt/homebrew/bin:{os.environ['PATH']}"})
        return done.stdout + done.stderr

    return run


STARTS = "MLX config not found"


def test_starts_nothing_while_the_desktop_does_the_work(desktop, laptop):
    route = {"state": "remote", "desktop_url": desktop.url}
    output = laptop(route=route)
    assert "big-mac" in output and STARTS not in output
    assert "this Mac uses its models" in laptop("--status", route=route)


def test_local_starts_the_servers_anyway(desktop, laptop):
    assert STARTS in laptop("--local", route={"state": "remote", "desktop_url": desktop.url})


@pytest.mark.parametrize("state", ["local", "fallback", "gone", None])
def test_starts_the_servers_when_the_desktop_isnt_used(desktop, laptop, state):
    """`gone`: the desktop left after the menu bar last looked."""
    route = {"state": "remote" if state == "gone" else state, "desktop_url": desktop.url} if state else None
    if state == "gone":
        desktop.close()
    assert STARTS in laptop(route=route)
    assert "this Mac uses its models" not in laptop("--status", route=route)


def test_the_menu_bar_always_gets_its_servers():
    """It has already decided. Choosing Local while the desktop is up must
    not leave the script to decide otherwise."""
    app = object.__new__(menubar.LocalModelsApp)
    app.desktop = False
    with patch.object(menubar.subprocess, "Popen") as popen:
        app._start_local_servers()
    assert popen.call_args.args[0][1:] == ["--local"]
