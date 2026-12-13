"""Folders that hold a caller's files while a tool works on them."""

import contextlib
import os
import re
import shutil
import tempfile
from pathlib import Path

# In /tmp, which the tools may always read. The process id tells a running
# server's folders from the ones a killed server left.
_PREFIX = "sp-files-"

# Any call's folder, as it appears in a reply. Not only this call's: a
# background job's reply is collected by a later one.
PRIVATE_FOLDER = re.compile(rf"(?:/private)?/tmp/{_PREFIX}\d+-\w+/")


def new_private_folder() -> Path:
    # mkdtemp makes it readable by this user only.
    return Path(tempfile.mkdtemp(prefix=f"{_PREFIX}{os.getpid()}-", dir="/tmp"))


def remove_abandoned_folders() -> None:
    """Delete what servers that were killed left behind. Not what a running
    one is using: the tests start servers too."""
    for folder in Path("/tmp").glob(f"{_PREFIX}*"):
        with contextlib.suppress(ValueError, PermissionError):
            owner = int(folder.name.removeprefix(_PREFIX).partition("-")[0])
            try:
                os.kill(owner, 0)
            except ProcessLookupError:
                shutil.rmtree(folder, ignore_errors=True)
