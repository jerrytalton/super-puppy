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
