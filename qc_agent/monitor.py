"""Polling boundary for a local process or a future remote scheduler adapter."""
from dataclasses import dataclass
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from typing import Protocol

from .results import ERROR


@dataclass
class Outcome:
    returncode: int
    polls: int = 0
    signal: str = ""


class Runner(Protocol):
    """A remote adapter must wait for terminal state and stage logs/checkpoints locally."""

    def run(self, folder: Path, timeout: float) -> Outcome: ...


def stop_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


class LocalRunner:
    def __init__(self, interval):
        self.interval = interval

    def run(self, folder, timeout):
        start = time.monotonic()
        result = Outcome(-1)
        with (folder / "launcher.txt").open("wb") as trace:
            process = subprocess.Popen(["bash", "run.sh"], cwd=folder, start_new_session=True,
                                       stdout=trace, stderr=subprocess.STDOUT)
            try:
                while True:
                    result.polls += 1
                    status = process.poll()
                    for name in ("job.log", "job.err", "launcher.txt"):
                        path = folder / name
                        if not path.is_file():
                            continue
                        with path.open("rb") as stream:
                            stream.seek(max(0, path.stat().st_size - 16384))
                            tail = stream.read().decode(errors="replace")
                        if m := ERROR.search(tail) or re.search(r"ORCA finished by error termination", tail, re.I):
                            result.signal = m[0]
                    if status is not None:
                        result.returncode = status
                        return result
                    remaining = timeout - (time.monotonic() - start)
                    if remaining <= 0:
                        result.signal = "time limit"
                        return result
                    if result.signal:
                        # Allow the engine to flush its final link and diagnostic lines.
                        try:
                            result.returncode = process.wait(timeout=min(2, remaining))
                        except subprocess.TimeoutExpired:
                            pass
                        return result
                    time.sleep(min(self.interval, remaining))
            finally:
                if process.poll() is None:
                    stop_group(process)
