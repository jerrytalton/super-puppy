"""One image or video job at a time on this Mac, across the MCP server and
the Playground.

Each job loads a multi-GB diffusion model beside whatever chat models are
resident: on a 32GB Mac two FLUX 3 runs beside an 18GB prompt upsampler
don't fit, and on 128GB Wan2.2-A14B in bf16 beside Ming-Image and the
resident chat models doesn't either. The servers are separate processes,
so the lock is an flock on a file both open; closing the file releases it.
"""

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from typing import IO

from lib.models import CONFIG_DIR

MEDIA_JOB_LOCK_FILE = CONFIG_DIR / "media_job.lock"


def open_media_job_lock() -> IO[str]:
    return open(MEDIA_JOB_LOCK_FILE, "a")


@contextmanager
def one_media_job_at_a_time() -> Iterator[None]:
    with open_media_job_lock() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
