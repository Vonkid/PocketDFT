"""Bindings for an explicit optimization point and its separately supplied orbital checkpoint."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from .gaussian import gen_basis_digest, materialize_geometries, memory_gib, parse_gjf, parse_slurm, time_seconds


BASIS_REFERENCE = "@ORIGINAL_GEN_BASIS@"
_PARAGRAPHS = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)*")


def point_template(deck):
    """Give the model the route, Link0 and electronic state, with operator-supplied data referenced."""
    masked = materialize_geometries(deck, {0: "@CARTESIAN@"})
    blocks = _PARAGRAPHS.split(masked.strip())
    if len(blocks) != 4 or not gen_basis_digest(parse_gjf(masked)[0]):
        raise ValueError("Point recovery requires one explicit archived orbital basis section")
    return "\n\n".join([*blocks[:3], BASIS_REFERENCE]) + "\n\n"


def restore_point_basis(original, candidate):
    if BASIS_REFERENCE not in candidate:
        return candidate
    blocks = _PARAGRAPHS.split(candidate.strip())
    original_blocks = _PARAGRAPHS.split(original.strip())
    if (len(blocks) != 4 or blocks[3].strip() != BASIS_REFERENCE or
            len(original_blocks) != 4 or not gen_basis_digest(parse_gjf(original)[0])):
        return candidate  # A misplaced or unbound reference will fail lint.
    return "\n\n".join([*blocks[:3], original_blocks[3]]) + "\n\n"


def geometry_digest(atoms):
    # Gaussian's Cartesian delivery format uses nine decimal places in Angstrom.
    rows = []
    for symbol, *xyz in atoms:
        if len(xyz) != 3 or not all(math.isfinite(x) for x in xyz):
            raise ValueError("Invalid point Cartesian coordinates")
        rows.append(f"{str(symbol).title()} " + " ".join(f"{x:.9f}" for x in xyz))
    if not rows:
        raise ValueError("No Cartesian geometry for recovery")
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def load_point_manifest(path: Path, original_gjf: str | None, checkpoint: Path | None):
    data = json.loads(path.read_text())
    if data.get("format") != "qc-agent-opt-point-v1" or not isinstance(data.get("point"), int) or data["point"] < 1:
        raise ValueError("Invalid optimization point manifest")
    if not original_gjf or hashlib.sha256(original_gjf.encode()).hexdigest() != data["original_input_sha256"]:
        raise ValueError("Recovery manifest does not match the original input")
    if not checkpoint or not checkpoint.is_file():
        raise ValueError("The orbital checkpoint bound to the recovery point is required")
    with checkpoint.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != data["checkpoint_sha256"]:
            raise ValueError("The orbital checkpoint differs from the recovery point manifest")
    if geometry_digest(data["atoms"]) != data["geometry_sha256"]:
        raise ValueError("The supplied Cartesian geometry differs from the recovery point manifest")
    return data


def recovery_error(before, after, expected_digest, original_slurm, candidate_slurm):
    if len(before) != 1 or len(after) != 1:
        return "Expected one checkpoint-seeded optimization stage"
    old, new = before[0], after[0]
    if ("opt" not in old["signature"] or "read" not in old["signature"].get("guess", ()) or
            old["signature"] != new["signature"] or "restart" in new["signature"].get("opt", ())):
        return "Preserve the optimization settings and read the supplied orbital guess"
    if old["link0"].get("oldchk") != new["link0"].get("oldchk") or not new["link0"].get("oldchk"):
        return "Use the specified orbital checkpoint for the initial guess"
    if not new["link0"].get("chk") or new["link0"]["chk"] == new["link0"]["oldchk"]:
        return "Write the new optimization to a separate checkpoint"
    if (old["charge"], old["multiplicity"]) != (new["charge"], new["multiplicity"]):
        return "The recovery changed charge or multiplicity"
    if (old["link0"].get("nprocshared") != new["link0"].get("nprocshared") or
            memory_gib(old["link0"].get("mem", "")) != memory_gib(new["link0"].get("mem", ""))):
        return "Preserve the Gaussian resources for this recovery"
    left, right = parse_slurm(original_slurm or ""), parse_slurm(candidate_slurm)
    if (any(left[k] != right[k] for k in ("cpus", "mem_gb", "partition", "account")) or
            time_seconds(left["time"] or "") != time_seconds(right["time"] or "")):
        return "Preserve the original Slurm allocation for this recovery"
    if gen_basis_digest(old) != gen_basis_digest(new):
        return "The recovery changed the explicit orbital basis"
    if not old["atoms"] or geometry_digest(old["atoms"]) == expected_digest:
        return "The requested recovery point must be distinct from the original starting coordinates"
    if not new["placeholder"] and (not new["atoms"] or geometry_digest(new["atoms"]) != expected_digest):
        return "Use the verified Cartesian coordinates of the completed optimization point"
    return None
