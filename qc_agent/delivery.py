"""Deterministic Gaussian geometry, Slurm rendering and compute handoff."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

from .gaussian import (
    gen_basis_digest, materialize_geometries, normalize_smd_aliases, parse_gjf, parse_slurm,
    scientific_intent, time_seconds,
)
from .profile import ComputeProfile
from .launch import render, write_launcher
from .recovery import load_point_manifest, recovery_error, restore_point_basis
from .tools import lint_gaussian


_CHECKPOINT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.chk")


def coordinates(smiles: str, charge: int, multiplicity: int, executable: str, timeout: float) -> tuple[str, float]:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    start = monotonic()
    program = shutil.which(executable)
    if not program:
        raise ValueError("The xTB executable is required for generate mode")
    if timeout <= 0:
        raise ValueError("Geometry timeout must be positive")
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or Chem.GetFormalCharge(molecule) != charge:
        raise ValueError("SMILES and Gaussian charge disagree")
    molecule = Chem.AddHs(molecule)
    electrons = sum(atom.GetAtomicNum() for atom in molecule.GetAtoms()) - charge
    if multiplicity < 1 or electrons < multiplicity - 1 or electrons % 2 != (multiplicity - 1) % 2:
        raise ValueError("Invalid spin multiplicity for the molecule")
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.timeout = max(1, int(timeout))
    if AllChem.EmbedMolecule(molecule, params) < 0:
        raise ValueError("RDKit could not embed the requested molecule")
    atoms = [atom.GetSymbol() for atom in molecule.GetAtoms()]
    with TemporaryDirectory(prefix="qc-agent-geometry-") as temporary:
        scratch = Path(temporary)
        xyz = scratch / "molecule.xyz"
        xyz.write_text(Chem.MolToXYZBlock(molecule))
        time_left = timeout - (monotonic() - start)
        if time_left <= 0:
            raise ValueError("RDKit used the entire geometry budget")
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        try:
            result = subprocess.run(
                [str(Path(program).resolve()), xyz.name, "--gfn", "2", "--opt", "loose",
                 "--chrg", str(charge), "--uhf", str(multiplicity - 1)],
                cwd=scratch, env=env, capture_output=True, text=True, timeout=time_left, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"GFN2-xTB exceeded the {timeout:g}s geometry budget") from exc
        optimized = scratch / "xtbopt.xyz"
        if result.returncode or not optimized.is_file() or not re.search(
            r"GEOMETRY OPTIMIZATION CONVERGED", result.stdout, re.I
        ):
            raise ValueError("GFN2-xTB did not yield a converged geometry")
        lines = optimized.read_text().splitlines()
    coords = []
    for line in lines[2:]:
        symbol, x, y, z = line.split()
        values = tuple(map(float, (x, y, z)))
        if not all(map(math.isfinite, values)):
            raise ValueError("xTB returned non-finite Cartesian coordinates")
        coords.append((symbol.title(), *values))
    if [atom for atom, *_ in coords] != atoms:
        raise ValueError("xTB changed the atom list or ordering")
    text = format_atoms(coords)
    check_connectivity(molecule, text)
    elapsed = monotonic() - start
    if elapsed > timeout:
        raise ValueError(f"Geometry validation exceeded the {timeout:g}s geometry budget")
    return text, elapsed


def check_connectivity(reference, xyz: str) -> None:
    """Fail closed on a changed adjacency graph. This does not certify bond orders or chirality."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    observed = Chem.MolFromXYZBlock(f"{reference.GetNumAtoms()}\n\n{xyz}\n")
    if observed is None or [a.GetAtomicNum() for a in observed.GetAtoms()] != [
        a.GetAtomicNum() for a in reference.GetAtoms()
    ]:
        raise ValueError("Cannot match xTB atom identities to the SMILES")
    rdDetermineBonds.DetermineConnectivity(observed)

    def edges(mol):
        return {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()}

    if edges(reference) != edges(observed):
        raise ValueError("The xTB geometry has different inferred connectivity from the SMILES. "
                         "Review the starting conformer and protonation before continuing.")


def format_atoms(atoms: list[tuple]) -> str:
    return "\n".join(f"{element:<2} {x: .9f} {y: .9f} {z: .9f}" for element, x, y, z in atoms)


def build_slurm(candidate: str, gjf: str, profile: ComputeProfile, *, require_formchk: bool = False) -> str:
    """Render a controlled submission script with the candidate's validated resources."""
    settings = parse_slurm(candidate)
    if profile.partitions and settings["partition"] not in profile.partitions:
        raise ValueError("The candidate did not select a configured compute partition")
    if settings["account"] and settings["account"] != profile.account:
        raise ValueError("The candidate selected a different Slurm account")
    cpus = settings["cpus"]
    mem = settings["directives"].get("mem", "")
    walltime = settings["time"] or ""
    if not cpus or not settings["mem_gb"] or not time_seconds(walltime):
        raise ValueError("The candidate omitted valid CPU, memory or walltime settings")
    if not re.fullmatch(r"\d+(?:[KMGT](?:B)?)?", mem, re.I):
        raise ValueError("Unsupported Slurm memory setting")
    for value in (settings["partition"], profile.account, profile.module):
        if value is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./-]*", value):
            raise ValueError("Unsafe compute profile value")

    checks = [section["link0"]["chk"] for section in parse_gjf(gjf) if "chk" in section["link0"]]
    targets = list(dict.fromkeys(settings["formchk_inputs"]))
    if require_formchk and not targets and checks:
        targets = [checks[-1]]
    if (settings["has_formchk"] or require_formchk) and (not targets or set(targets) - set(checks)):
        raise ValueError("formchk requires a checkpoint generated by this package")
    if settings["has_cubegen"]:
        raise ValueError("cubegen requires a separate orbital/grid specification")

    settings["formchk_inputs"] = targets
    return render(profile, "slurm", "gaussian", settings)


def prepare_package(
    payload: dict[str, str], output: Path, profile: ComputeProfile, *,
    smiles: str | None = None, original_gjf: str | None = None, original_slurm: str | None = None,
    checkpoint: Path | None = None, xtb: str = "xtb", geometry_timeout: float = 15.0,
    require_formchk: bool = False, recovery_manifest: Path | None = None, geometry_xyz: str | None = None,
) -> dict:
    if geometry_xyz is not None and (smiles or original_gjf is not None):
        raise ValueError("Provide exactly one of XYZ, SMILES or a failed input")
    point = load_point_manifest(recovery_manifest, original_gjf, checkpoint) if recovery_manifest else None
    candidate = restore_point_basis(original_gjf, payload["gjf"]) if point else payload["gjf"]
    gjf = normalize_smd_aliases(candidate)
    sections = parse_gjf(gjf)
    needed_checkpoint = None
    for section in sections:
        link0 = section["link0"]
        if not set(link0).issubset({"nprocshared", "mem", "chk", "oldchk"}):
            raise ValueError("Unsupported Gaussian Link0 directive")
        for key in ("chk", "oldchk"):
            if key in link0 and not _CHECKPOINT.fullmatch(link0[key]):
                raise ValueError("Gaussian checkpoint names must be simple .chk basenames")
        if section["step_index"] == 0:
            signature = section["signature"]
            reads = bool(signature.get("geom", frozenset()) & {"allcheck", "check", "checkpoint"}) or (
                "read" in signature.get("guess", ()) or "restart" in signature or
                "restart" in signature.get("opt", ()))
            if reads or "oldchk" in link0:
                needed_checkpoint = link0.get("oldchk") or link0.get("chk")
    if needed_checkpoint and (not checkpoint or not checkpoint.is_file()):
        raise ValueError(f"Provide the original checkpoint required as {needed_checkpoint}")
    if needed_checkpoint and original_gjf is None:
        raise ValueError("A new SMILES generation task must begin with explicit geometry")

    metadata = {}
    if original_gjf is None:
        first = sections[0]
        if not (smiles or geometry_xyz) or first["charge"] is None or first["multiplicity"] is None:
            raise ValueError("Generate mode requires SMILES or XYZ and explicit charge/multiplicity")
        if not first["route"].startswith("#"):
            raise ValueError("Generate mode requires a Gaussian route card")
        if geometry_xyz is None:
            text, elapsed = coordinates(smiles, first["charge"], first["multiplicity"], xtb, geometry_timeout)
            metadata.update(geometry_method="RDKit ETKDGv3 + GFN2-xTB", geometry_seconds=round(elapsed, 4))
        else:
            from .supplied_geometry import xyz_atoms, validate_spin
            atoms = xyz_atoms(geometry_xyz)
            validate_spin(atoms, first["charge"], first["multiplicity"])
            if not first["placeholder"] or any(section["atoms"] for section in sections):
                raise ValueError("Use @CARTESIAN@ for the supplied starting geometry")
            text = "\n".join(geometry_xyz.strip().splitlines()[2:])
            metadata.update(geometry_method="supplied XYZ", xyz_sha256=hashlib.sha256(geometry_xyz.encode()).hexdigest())
        geometry_steps = {index: text for index, section in enumerate(sections)
                          if section["charge"] is not None and
                          not section["signature"].get("geom", frozenset()) & {"allcheck", "check", "checkpoint"}}
        gjf = materialize_geometries(gjf, geometry_steps)
        if geometry_xyz is not None:
            rendered = [(symbol.title(), *point) for symbol, *point in parse_gjf(gjf)[0]["atoms"]]
            if rendered != atoms:
                raise ValueError("XYZ coordinates or atom order changed during rendering")
    else:
        original = parse_gjf(normalize_smd_aliases(original_gjf))
        if scientific_intent(original) != scientific_intent(sections):
            raise ValueError("The retry changed the original Gaussian method or scientific job steps")
        relevant = ("cpus", "mem_gb", "time")
        before_resources = parse_slurm(original_slurm) if original_slurm else None
        after_resources = parse_slurm(payload["slurm"])
        resource_change = before_resources and any(
            before_resources[key] != after_resources[key] for key in relevant
        )
        method_change = any(
            (before["signature"], before["link0"]) != (after["signature"], after["link0"])
            for before, after in zip(original, sections, strict=True)
        )
        repaired_basis = False
        for before, after in zip(original, sections, strict=True):
            source_basis = gen_basis_digest(before, recover_header=True)
            if source_basis is not None:
                if gen_basis_digest(after) != source_basis:
                    raise ValueError("The retry changed or truncated the original explicit orbital basis")
                repaired_basis |= gen_basis_digest(before) is None
        if point:
            issue = recovery_error(original, sections, point["geometry_sha256"], original_slurm, payload["slurm"])
            if issue:
                raise ValueError(issue)
            if [str(a[0]).title() for a in point["atoms"]] != [a[0].title() for a in original[0]["atoms"]]:
                raise ValueError("Recovery point changed atom identity or order")
        if not (resource_change or method_change or repaired_basis or point):
            raise ValueError("The retry repeats the original settings without a numerical or resource change")
        originals_by_step = {index: format_atoms(section["atoms"]) for index, section in enumerate(original)
                             if section["atoms"]}
        if point:
            originals_by_step[0] = format_atoms(point["atoms"])
        for index, (before, after) in enumerate(zip(original, sections, strict=True)):
            if before["charge"] is not None and after["charge"] is not None and any(
                before[key] != after[key] for key in ("charge", "multiplicity")
            ):
                raise ValueError(f"The retry changed the electronic state in step {index + 1}")
            if after["atoms"] and format_atoms(after["atoms"]) != originals_by_step.get(index):
                raise ValueError(f"The retry changed the original coordinates in step {index + 1}")
        gjf = materialize_geometries(gjf, originals_by_step)
        if point:
            metadata.update(geometry_method="verified optimization point plus orbital checkpoint",
                            recovered_point=point["point"], geometry_sha256=point["geometry_sha256"])
        else:
            metadata.update(geometry_method="original Cartesian or checkpoint")

    gjf = gjf.rstrip() + "\n\n"
    script = build_slurm(payload["slurm"], gjf, profile, require_formchk=require_formchk)
    result = lint_gaussian(gjf, script, smiles, profile=profile)
    if not result["passed"]:
        raise ValueError("; ".join(result["errors"]))
    subprocess.run(["bash", "-n"], input=script, text=True, check=True, capture_output=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    with TemporaryDirectory(dir=output.parent) as tmpdir:
        staged = Path(tmpdir) / "package"
        staged.mkdir(mode=0o700)
        (staged / "job.gjf").write_text(gjf)
        write_launcher(staged, profile, script)
        if needed_checkpoint and checkpoint:
            copied = staged / needed_checkpoint
            shutil.copyfile(checkpoint, copied)
            if point:
                with copied.open("rb") as src:
                    if hashlib.file_digest(src, "sha256").hexdigest() != point["checkpoint_sha256"]:
                        raise ValueError("Orbital checkpoint changed while staging the recovery package")
        staged.rename(output)
    return metadata


def submit_or_command(
    package: Path, host: str, remote_root: str, *, offline: bool = False, control_path: str | None = None,
) -> dict:
    runner = ("./run.sh" if (package/"run.sh").exists() else
              "qsub job.pbs" if (package/"job.pbs").exists() else "sbatch --parsable job.slurm")
    if not host or not remote_root or runner=="./run.sh":
        if not offline:
            raise ValueError("Remote submission requires a cluster scheduler, --ssh-host and --remote-root")
        return {"status":"offline","command":f"cd -- {shlex.quote(str(package))} && {runner}"}
    if not re.fullmatch(r"(?:[a-zA-Z0-9_.-]+@)?[a-zA-Z0-9][a-zA-Z0-9.-]*", host):
        raise ValueError("Provide a simple SSH alias or a login and host")
    root = PurePosixPath(remote_root)
    if not re.fullmatch(r"/[a-zA-Z0-9_./-]+", remote_root) or ".." in root.parts:
        raise ValueError("Remote root must be a simple absolute path")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", package.name):
        raise ValueError("Package name must be a simple filename")
    target = str(root / package.name)
    mkdir = f"mkdir -p -- {root} && mkdir -- {target}"
    submit = f"cd -- {target} && {runner}"
    files = [str(path) for path in sorted(package.iterdir()) if path.suffix in (".gjf", ".slurm", ".chk", ".pbs", ".inp")]
    upload = [*files, f"{host}:{target}/"]
    commands = [shlex.join(["ssh", host, mkdir]), shlex.join(["scp", *upload]), shlex.join(["ssh", host, submit])]
    if offline:
        return {"status": "offline", "command": " && ".join(commands)}
    socket = ["-o", f"ControlPath={control_path}"] if control_path else []
    try:
        control = subprocess.run(
            ["ssh", *socket, "-o", "BatchMode=yes", "-O", "check", host],
            capture_output=True, check=False, timeout=8,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return {"status": "offline", "command": " && ".join(commands)}
    if control.returncode:
        return {"status": "offline", "command": " && ".join(commands)}
    options = [*socket, "-o", "BatchMode=yes", "-o", "ControlMaster=no", "-o", "ProxyCommand=false"]
    try:
        subprocess.run(["ssh", *options, host, mkdir], check=True, timeout=15)
        subprocess.run(["scp", *options, *upload], check=True, timeout=180)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Transfer failed before submission. Local package retained at {package}") from exc
    try:
        response = subprocess.run(["ssh", *options, host, submit], text=True, capture_output=True,
                                  check=True, timeout=30)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Submission status is unknown. Check the scheduler before resubmitting {target}") from exc
    job_id = response.stdout.strip()
    if not re.fullmatch(r"\d+(?:[.;][a-zA-Z0-9_.-]+)?", job_id):
        raise RuntimeError(f"Could not confirm a scheduler job ID for {target}")
    return {"status": "submitted", "job_id": job_id, "remote_directory": target}
