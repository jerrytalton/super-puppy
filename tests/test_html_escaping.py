"""The pages build markup from strings with their own esc(). A quote it lets
through ends an attribute early: in title="${esc(error)}", an error holding
`" onmouseover="…` adds an event handler, which the pages' CSP allows
('unsafe-inline')."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

APP_DIR = Path(__file__).resolve().parent.parent / "app"

# esc() serializes through a <div>'s innerHTML. Browsers escape only &, <, >
# and no-break spaces in text there, never quotes; this stands in for that.
BROWSER_TEXT_SERIALIZATION = """
const document = {createElement: () => {
  let text = '';
  return {
    set textContent(value) { text = String(value); },
    get innerHTML() {
      return text.replace(/&/g, '&amp;').replace(/</g, '&lt;')
                 .replace(/>/g, '&gt;').replace(/\\u00a0/g, '&nbsp;');
    },
  };
}};
"""


def _esc_source(page: str) -> str:
    match = re.search(r"^function esc\(s\) \{\n.*?^\}\n",
                      (APP_DIR / page).read_text(), re.S | re.M)
    assert match, f"{page} has no esc()"
    return match.group(0)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("page", ["activity.html", "profiles.html", "diagnostics.html"])
def test_esc_output_is_safe_inside_a_quoted_attribute(page):
    script = (BROWSER_TEXT_SERIALIZATION + _esc_source(page)
              + "process.stdout.write(esc(" + json.dumps("""<b> & "q" 'a'""") + "));")
    escaped = subprocess.run(["node", "-e", script], capture_output=True,
                             text=True, check=True).stdout
    assert escaped == "&lt;b&gt; &amp; &quot;q&quot; &#39;a&#39;"
