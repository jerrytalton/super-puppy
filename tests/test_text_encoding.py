"""The menu bar's text I/O decodes UTF-8 even under launchd's empty locale.

Its launcher starts Python with Py_Initialize, which skips Python's own
switch to UTF-8, so text defaulted to ASCII there and failed on the first
non-ASCII byte. A child Python started with that switch turned off
(PYTHONUTF8=0, PYTHONCOERCECLOCALE=0, no locale variables) reproduces it.
"""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent

CHILD = textwrap.dedent("""
    import locale, subprocess, sys
    print("default:", locale.getpreferredencoding(False))
    from lib.text_encoding import use_utf8_for_text_io
    use_utf8_for_text_io()
    name = "Sam\\u2019s iPhone"
    reply = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.stdout.buffer.write('Sam\\u2019s iPhone'.encode())"],
        capture_output=True, text=True, check=True).stdout
    with open(sys.argv[1]) as f:
        from_file = f.read()
    print("subprocess:", reply == name, "file:", from_file == name)
""")


def test_text_io_decodes_utf8_under_launchds_empty_locale(tmp_path):
    utf8_file = tmp_path / "devices.txt"
    utf8_file.write_text("Sam’s iPhone", encoding="utf-8")
    env = {k: v for k, v in os.environ.items()
           if k not in ("LANG", "LC_ALL", "LC_CTYPE")}
    env.update(PYTHONUTF8="0", PYTHONCOERCECLOCALE="0",
               PYTHONPATH=str(REPO_DIR))
    child = subprocess.run([sys.executable, "-c", CHILD, str(utf8_file)],
                           capture_output=True, text=True, encoding="utf-8",
                           env=env, cwd=tmp_path)
    assert "default: US-ASCII" in child.stdout, (
        "the child didn't start with the launcher's ASCII default, so this "
        f"test proves nothing: {child.stdout!r} {child.stderr!r}")
    assert child.returncode == 0, child.stderr
    assert "subprocess: True file: True" in child.stdout
