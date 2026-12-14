"""Generic, single-node compute profiles."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re


def memory_ok(gaussian, slurm, fraction=0.88):
    return gaussian <= slurm - 2 and gaussian <= min(fraction, 0.88) * slurm + 1e-9


@dataclass(frozen=True)
class ComputeProfile:
    partitions: tuple[str, ...] = ()
    account: str | None = None
    module: str | None = None
    memory_fraction: float = 0.88
    gaussian_roots: tuple[str, ...] = ()
    scheduler: str = "slurm"
    queue: str | None = None
    env_setup_cmds: tuple[str, ...] = ()
    scratch_root: str | None = None
    clean_scratch: bool = False

    def __post_init__(self):
        if self.scheduler not in ("local", "slurm", "pbs"):
            raise ValueError("Expected local, slurm or pbs")
        for key in ("partitions", "env_setup_cmds", "gaussian_roots"):
            items = getattr(self, key)
            if not isinstance(items, (list, tuple)) or not all(
                isinstance(s, str) and s.strip() and not re.search(r"[\n\r\x00]", s) for s in items
            ):
                raise ValueError(f"Expected an array of single-line strings for {key}")
            object.__setattr__(self, key, tuple(items))
        for v in (*self.partitions, self.account, self.queue, self.module):
            if v is not None and (not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./-]*",v)):
                raise ValueError("Unsafe account, partition, queue or module")
        if type(self.memory_fraction) not in (int,float) or not 0 < self.memory_fraction <= .88:
            raise ValueError("memory_fraction must be positive and at most 0.88")
        if type(self.clean_scratch) is not bool:
            raise ValueError("clean_scratch must be a boolean")
        if self.scratch_root is not None and (not isinstance(self.scratch_root,str)
                or not self.scratch_root.startswith("/") or re.search(r"[\n\r\x00]",self.scratch_root)):
            raise ValueError("scratch_root must be an absolute path")

    @classmethod
    def load(cls, path: Path | None = None):
        data = json.loads(Path(path).read_text()) if path else {}
        if not isinstance(data,dict):
            raise ValueError("Expected a JSON profile object")
        for key, alias in (("partition","partitions"), ("GAUSS_SCRDIR","scratch_root"), ("gauss_scrdir","scratch_root")):
            if key in data:
                if alias in data:
                    raise ValueError(f"Specify only one of {key} and {alias}")
                data[alias] = [data.pop(key)] if key=="partition" else data.pop(key)
        try:
            return cls(**data)
        except TypeError as e:
            raise ValueError(f"Invalid profile: {e}") from e

    def headers(self, partition=None):
        part = partition or next(iter(self.partitions),None)
        return ((f"#SBATCH --partition={part}\n" if part else "") +
                (f"#SBATCH --account={self.account}\n" if self.account else ""))
