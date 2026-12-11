"""Ensure the repo root is on sys.path so `import app.menubar` works."""

import atexit
import importlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Set before any test module imports lib.models (which resolves its config
# paths at import): profile-server's load_profiles() rewrites profiles.json
# and mcp_preferences.json whenever PROFILES_VERSION differs, so a branch
# that bumps it would otherwise migrate the developer's live config. The
# real files are copied in so tests still resolve the same model picks.
_REAL_CONFIG_DIR = Path("~/.config/local-models").expanduser()
_TEST_CONFIG_DIR = Path(tempfile.mkdtemp(prefix="sp-test-config-"))
for _name in ("profiles.json", "mcp_preferences.json", "model_preferences.json", "network.conf"):
    if (_REAL_CONFIG_DIR / _name).exists():
        shutil.copy2(_REAL_CONFIG_DIR / _name, _TEST_CONFIG_DIR / _name)
os.environ["SP_CONFIG_DIR"] = str(_TEST_CONFIG_DIR)
atexit.register(shutil.rmtree, _TEST_CONFIG_DIR, ignore_errors=True)
_COPIED_CONFIG = {path.name: path.read_bytes() for path in _TEST_CONFIG_DIR.iterdir()}


@pytest.fixture(autouse=True)
def _restore_copied_config():
    """Every test starts from the copied config. Tests, and the code they
    drive, write it (a version-bump migration rewrites the preferences),
    and the live tests that run last read it as the Mac's own setup: a
    leaked 64gb merge sent the 512gb glm-5.2 case to qwen3.8:27b-mlx."""
    for path in _TEST_CONFIG_DIR.iterdir():
        if path.name in _COPIED_CONFIG:
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    for name, content in _COPIED_CONFIG.items():
        (_TEST_CONFIG_DIR / name).write_bytes(content)


@pytest.fixture(autouse=True)
def _isolate_activity_db(tmp_path, monkeypatch):
    """No test may touch the real ~/.config/local-models/activity.db.

    Points SP_ACTIVITY_DB at a per-test tmp file, then reloads lib.models
    (which re-resolves ACTIVITY_DB from the env var) and lib.activity
    (which binds ACTIVITY_DB by value at import via `from lib.models import
    ACTIVITY_DB` — so the reload is what actually redirects it, NOT any
    call-time lookup; do not drop the lib.activity reload).
    """
    db = tmp_path / "activity.db"
    monkeypatch.setenv("SP_ACTIVITY_DB", str(db))
    import lib.models
    importlib.reload(lib.models)
    import lib.activity
    importlib.reload(lib.activity)
    yield db


class StubTtsModel:
    """Stands in for a TTS model under mlx-audio's real generate_audio.

    Yields one second of audio per text chunk, as Drama 3 does for text past
    ~300 bytes, and can raise, which generate_audio reports by returning
    False instead of raising. While generating it allocates and frees a
    large buffer, the way loading real weights leaves MLX's buffer cache
    full after the call.
    """

    sample_rate = 24_000

    def __init__(self):
        self.chunks = 2
        self.error: Exception | None = None
        self.delay_s = 0.0
        self.running = 0
        self.max_running = 0

    def generate(self, **kwargs):
        import time as _time
        import mlx.core as mx
        from types import SimpleNamespace
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        try:
            weights = mx.zeros((64 * 1024 * 1024 // 4,))
            mx.eval(weights)
            del weights
            _time.sleep(self.delay_s)
            if self.error:
                raise self.error
            for i in range(self.chunks):
                yield SimpleNamespace(audio=mx.full((self.sample_rate,), 0.1), sample_rate=self.sample_rate,
                                      segment_idx=i)
        finally:
            self.running -= 1


@pytest.fixture
def stub_tts_model(monkeypatch):
    generate_module = pytest.importorskip("mlx_audio.tts.generate")
    import mlx.core as mx
    stub = StubTtsModel()
    monkeypatch.setattr(generate_module, "load_model", lambda model_path: stub)
    mx.clear_cache()
    return stub
