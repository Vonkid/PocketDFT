"""Local molecule inspection and Gaussian validation."""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Dict, List, Optional

from .gaussian import memory_gib as _parse_mem_to_gb, parse_gjf as _parse_gjf_sections
from .gaussian import parse_slurm as _parse_slurm, time_seconds
from .profile import ComputeProfile, memory_ok
from .recovery import BASIS_REFERENCE, restore_point_basis

try:
    from rdkit import Chem, rdBase
    from rdkit.Chem import Descriptors, rdMolDescriptors

    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False


# ---------------------------------------------------------------------------
# Tool JSON Schemas (compatible with Qwen3.5 / OpenAI tool-calling format)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_molecule",
            "description": (
                "Validate a SMILES string using RDKit and return canonical SMILES, "
                "formula, heavy atom count, net formal charge, total electrons, "
                "and default lowest spin multiplicity."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "string",
                        "description": "Input SMILES string of the dye or molecule.",
                    }
                },
                "required": ["smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lint_gaussian",
            "description": (
                "Run fast static validation on a Gaussian .gjf input file and a Slurm "
                "submission script. Checks route syntax, Link1/chk consistency, charge/spin "
                "electron parity, and %mem / %nprocshared alignment with #SBATCH."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "gjf_text": {
                        "type": "string",
                        "description": "Full text of the Gaussian .gjf input file.",
                    },
                    "slurm_text": {
                        "type": "string",
                        "description": "Full text of the Slurm .sh submission script.",
                    },
                    "smiles": {
                        "type": "string",
                        "description": "Optional SMILES to cross-check charge and spin parity.",
                    },
                },
                "required": ["gjf_text", "slurm_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_error_log",
            "description": (
                "Parse a Gaussian .log / SLURM error tail and return structured error codes "
                "(e.g., l502, l9999, l103, OOM, walltime, imaginary frequency, spin contamination)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "log_snippet": {
                        "type": "string",
                        "description": "Tail of the Gaussian .log or SLURM stderr output.",
                    }
                },
                "required": ["log_snippet"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# 1. RDKit Molecule Inspector
# ---------------------------------------------------------------------------

def inspect_molecule(smiles: str) -> Dict[str, Any]:
    """Validate SMILES and compute exact charge, electron count, and default multiplicity."""
    smiles = (smiles or "").strip()
    if not smiles:
        return {"valid": False, "error": "Empty SMILES string."}

    if not HAS_RDKIT:
        return {
            "valid": False,
            "error": "RDKit is not installed in the current Python environment.",
        }

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"valid": False, "error": f"Invalid SMILES: {smiles}"}

    mol_h = Chem.AddHs(mol)
    formal_charge = int(Chem.GetFormalCharge(mol))
    total_atomic_num = sum(atom.GetAtomicNum() for atom in mol_h.GetAtoms())
    total_electrons = total_atomic_num - formal_charge
    default_mult = 1 if total_electrons % 2 == 0 else 2
    num_frags = len(Chem.GetMolFrags(mol))

    warnings: List[str] = []
    if num_frags > 1:
        warnings.append(
            f"SMILES contains {num_frags} disconnected fragments (possible counterion/salt)."
        )
    if formal_charge != 0:
        warnings.append(f"Charged dye/species detected (net formal charge = {formal_charge}).")
    if default_mult == 2:
        warnings.append("Odd electron count: open-shell doublet/radical system (default mult = 2).")

    return {
        "valid": True,
        "canonical_smiles": Chem.MolToSmiles(mol, canonical=True),
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "total_atoms_with_h": int(mol_h.GetNumAtoms()),
        "mol_weight": round(float(Descriptors.MolWt(mol)), 2),
        "formal_charge": formal_charge,
        "total_electrons": int(total_electrons),
        "default_multiplicity": default_mult,
        "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 2. Gaussian .gjf + Slurm Static Linter (< 5ms)
# ---------------------------------------------------------------------------

def lint_gaussian(
    gjf_text: str,
    slurm_text: str,
    smiles: Optional[str] = None,
    *,
    profile: ComputeProfile | None = None,
    allow_placeholder: bool = False,
) -> Dict[str, Any]:
    """Statically validate the supported single-node Gaussian Cartesian workflow."""
    errors: List[str] = []
    warnings: List[str] = []
    if not isinstance(gjf_text, str) or not gjf_text.strip():
        return {"passed": False, "errors": ["Empty or invalid .gjf text."], "warnings": []}
    if not isinstance(slurm_text, str) or not slurm_text.strip():
        return {"passed": False, "errors": ["Empty or invalid SLURM script."], "warnings": []}

    if BASIS_REFERENCE in gjf_text:
        errors.append("Unbound or misplaced original Gen-basis reference")
    sections = _parse_gjf_sections(gjf_text)
    slurm = _parse_slurm(slurm_text)
    mol_info = inspect_molecule(smiles) if smiles else None
    atom_counts = None
    if mol_info:
        if not mol_info["valid"]:
            errors.append("Cannot verify an invalid SMILES.")
        else:
            mol = Chem.AddHs(Chem.MolFromSmiles(mol_info["canonical_smiles"]))
            atom_counts = Counter(a.GetAtomicNum() for a in mol.GetAtoms())
    checkpoints = set()
    for sec in sections:
        prefix = f"Step {sec['step_index'] + 1}: "
        route = sec["route"]
        depth = 0
        for char in route:
            depth += (char == "(") - (char == ")")
            if depth < 0:
                break
        if not re.match(r"^#(?:[pnt]\b|\s)", route, re.I) or depth or not sec["signature"]:
            errors.append(prefix + "Missing or malformed Gaussian route card.")
        link0 = sec["link0"]
        nproc_raw = link0.get("nprocshared", "")
        nproc = int(nproc_raw) if nproc_raw.isdecimal() and len(nproc_raw) < 8 else 0
        mem = _parse_mem_to_gb(link0.get("mem", ""))
        if not nproc:
            errors.append(prefix + "Missing or invalid %nprocshared.")
        elif slurm["cpus"] and nproc != slurm["cpus"]:
            errors.append(prefix + "%nprocshared and --cpus-per-task differ.")
        if not mem:
            errors.append(prefix + "Missing or invalid %mem.")
        elif slurm["mem_gb"] and not memory_ok(mem, slurm["mem_gb"], profile.memory_fraction if profile else 0.88):
            errors.append(prefix + "%mem exceeds the allowed fraction of Slurm --mem or leaves less than 2 GB free.")

        sig = sec["signature"]
        if "smd" in sig:
            errors.append(prefix + "Specify SMD as an option to Gaussian SCRF.")
        geom = sig.get("geom", frozenset())
        if any(re.search(r"/gen(?:ecp)?$", key) for key in sig):
            active_basis = sec["extra_blocks"][0] if sec["extra_blocks"] else ""
            if not any(line.split("!", 1)[0].strip() for line in active_basis.splitlines()):
                errors.append(prefix + "Gaussian reaches the end of the Gen basis section before any active basis data.")
        restart = "restart" in sig or "restart" in sig.get("opt", ())
        reads = bool(geom & {"check", "allcheck", "checkpoint"}) or "read" in sig.get("guess", ()) or restart
        chk = link0.get("chk")
        oldchk = link0.get("oldchk")
        if reads and not (chk or oldchk):
            errors.append(prefix + "Checkpoint reading requires %chk or %oldchk.")
        if reads and sec["step_index"] and (oldchk or chk) not in checkpoints:
            errors.append(prefix + "Checkpoint is unavailable from an earlier Link1 step.")
        if chk:
            checkpoints.add(chk)

        charge, mult = sec["charge"], sec["multiplicity"]
        if "allcheck" not in geom and not (restart and charge is None):
            if charge is None or mult is None or mult < 1:
                errors.append(prefix + "Missing or invalid charge/multiplicity.")
            if not sec["atoms"] and not (sec["placeholder"] and allow_placeholder) and not (
                geom & {"check", "checkpoint"}
            ) and not restart:
                errors.append(prefix + "Missing or invalid Cartesian coordinate block.")
        if sec["placeholder"] and not allow_placeholder:
            errors.append(prefix + "Geometry placeholder was not materialized.")
        coordinates = None
        if sec["atoms"] and HAS_RDKIT:
            periodic = Chem.GetPeriodicTable()
            try:
                with rdBase.BlockLogs():
                    coordinates = Counter(
                        int(s) if s.isdecimal() else periodic.GetAtomicNumber(s.title())
                        for s, *_ in sec["atoms"]
                    )
                if any(not 1 <= z <= 118 for z in coordinates):
                    raise ValueError()
            except (ValueError, RuntimeError):
                coordinates = None
                errors.append(prefix + "Unknown element in Cartesian block.")
        if atom_counts and coordinates and atom_counts != coordinates:
            errors.append(prefix + "Cartesian atom counts differ from the supplied SMILES.")
        if charge is not None and mult is not None and (atom_counts or coordinates):
            electrons = sum(z * count for z, count in (atom_counts or coordinates).items()) - charge
            if electrons < mult - 1 or electrons % 2 != (mult - 1) % 2:
                errors.append(prefix + "Electron count and multiplicity are incompatible.")
        if atom_counts and charge is not None and charge != mol_info["formal_charge"]:
            errors.append(prefix + "Gaussian charge differs from the supplied SMILES.")

    directives = slurm["directives"]
    if not slurm["has_shebang"]:
        warnings.append("SLURM script missing a Bash shebang.")
    if not slurm["cpus"]:
        errors.append("Missing or invalid --cpus-per-task.")
    if not slurm["mem_gb"]:
        errors.append("Missing or invalid Slurm --mem.")
    if not time_seconds(slurm["time"] or ""):
        errors.append("Missing or invalid Slurm --time.")
    if any(directives.get(key, "1") != "1" for key in ("nodes", "ntasks")):
        errors.append("Gaussian shared-memory jobs require one node and one task.")
    if profile:
        alternative_setup = any(
            root in slurm_text and re.search(r"(?m)^\s*(?:source|\.)\s+.*g16\.profile", slurm_text)
            for root in profile.gaussian_roots
        )
        if profile.partitions and slurm["partition"] not in profile.partitions:
            errors.append("Partition is missing or outside the configured compute profile.")
        if profile.account and slurm["account"] != profile.account:
            errors.append("Slurm account differs from the compute profile.")
        if profile.module and profile.module not in slurm["modules"] and not alternative_setup:
            errors.append("Gaussian setup differs from the configured compute module or versioned profile.")
        if not slurm["has_scrdir"] or not slurm["scratch_initialized"]:
            errors.append("The compute profile requires an initialized GAUSS_SCRDIR.")
        if not slurm["package_io"]:
            errors.append("Gaussian must read job.gjf and write job.log.")
        if any(name not in checkpoints for name in slurm["formchk_inputs"]):
            errors.append("formchk input must match a Gaussian %chk.")
    else:
        if not slurm["has_module_gaussian"] and not (slurm["package_io"] and slurm["scratch_initialized"]):
            errors.append("SLURM script missing a Gaussian module.")
        if not slurm["has_scrdir"]:
            warnings.append("SLURM script does not set GAUSS_SCRDIR.")
    if not slurm["has_g16_cmd"]:
        errors.append("SLURM script missing a g16 execution command.")
    return {
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "parsed": {
            "num_steps": len(sections),
            "routes": [s["route"] for s in sections],
            "charge": sections[0]["charge"],
            "multiplicity": sections[0]["multiplicity"],
            "slurm": slurm,
        },
    }


# ---------------------------------------------------------------------------
# 3. Gaussian / compute Error Log Parser (< 5ms)
# ---------------------------------------------------------------------------

def inspect_error_log(log_snippet: str, *, detect_l716: bool = True) -> Dict[str, Any]:
    """Extract structured error signatures from Gaussian .log / SLURM stderr tails."""
    text = log_snippet or ""
    low = text.lower()
    detected: List[str] = []

    if re.search(r"\bl502(?:\.exe)?\b", low) or "convergence failure" in low:
        detected.append("SCF_L502_CONVERGENCE_FAILURE")
    if "number of steps exceeded" in low:
        detected.append("OPT_L9999_STEPS_EXCEEDED")
    elif "wrong number of negative eigenvalues" in low:
        detected.append("OPT_HESSIAN_INDEX_MISMATCH")
    elif re.search(r"\bl9999(?:\.exe)?\b", low):
        detected.append("GAUSSIAN_L9999_TERMINATION_UNSPECIFIED")
    if re.search(r"\bl103(?:\.exe)?\b", low) or "formbx" in low or "bend failed" in low:
        detected.append("OPT_L103_INTERNAL_COORD_FAILURE")
    if detect_l716 and re.search(r"\bl716(?:\.exe)?\b", low):
        if re.search(r"\blinear\s+angle\s+in\s+tors\b", low):
            detected.append("L716_LINEAR_ANGLE_IN_TORS")
        else:
            detected.append("GAUSSIAN_L716_TERMINATION_UNSPECIFIED")
    if "l301.exe" in low or "combination of multiplicity" in low:
        detected.append("INPUT_L301_BASIS_OR_CHARGE_MULT_ERROR")
    if "l401.exe" in low:
        detected.append("GUESS_L401_INITIAL_GUESS_ERROR")
    if re.search(r"\boom(?:[-_ ]kill)?\b|out[- ]of[- ]memory|galloc|cannot allocate memory", low):
        detected.append("MEMORY_OOM_FAILURE")
    if "due to time limit" in low or "time limit exceeded" in low:
        detected.append("SLURM_WALLTIME_EXCEEDED")

    # Check imaginary frequencies
    neg_freqs = [
        value for line in re.findall(r"(?m)^\s*Frequencies --[^\S\r\n]+([^\n]+)", text)
        for value in re.findall(r"(?<!\S)-\d+(?:\.\d+)?(?=\s|$)", line)
    ]
    if neg_freqs:
        detected.append(f"IMAGINARY_FREQUENCY_DETECTED ({', '.join(neg_freqs[:3])} cm^-1)")

    # Check spin contamination <S**2>
    s2_matches = re.findall(r"<S\*\*2>\s*=\s*(\d+\.\d+)", text)
    s2_val = float(s2_matches[-1]) if s2_matches else None

    return {
        "detected_errors": detected if detected else ["UNKNOWN_OR_NORMAL"],
        "last_s2": s2_val,
        "has_normal_termination": "normal termination of gaussian" in low,
    }


# ---------------------------------------------------------------------------
# Tool Dispatcher (with MolOpt-style budget reminder header)
# ---------------------------------------------------------------------------

def dispatch_tool(
    tool_name: str,
    arguments: Dict[str, Any],
    used_calls: int,
    max_calls: int = 4,
    *,
    profile: ComputeProfile | None = None, recovery_original: str | None = None,
    request_log: str | None = None,
) -> str:
    """Execute a local tool and prepend budget header just like MolOpt-Agentic-RL."""
    remaining = max(0, max_calls - used_calls)
    header = f"[Tool budget: {used_calls}/{max_calls} used, {remaining} remaining.]\n"

    if not isinstance(arguments, dict) or any(not isinstance(v, str) for v in arguments.values()):
        res = {"error": "Tool arguments must be strings."}
    elif tool_name == "inspect_molecule":
        res = inspect_molecule(arguments.get("smiles", ""))
    elif tool_name == "lint_gaussian":
        candidate = arguments.get("gjf_text", "")
        if recovery_original:
            candidate = restore_point_basis(recovery_original, candidate)
        res = lint_gaussian(
            gjf_text=candidate,
            slurm_text=arguments.get("slurm_text", ""),
            smiles=arguments.get("smiles"),
            profile=profile,
            allow_placeholder=True,
        )
    elif tool_name == "inspect_error_log":
        # None replays the original tool. An empty string opts in without a supplied tail.
        snippet = (request_log or "").strip() or arguments.get("log_snippet", "")
        res = inspect_error_log(snippet, detect_l716=request_log is not None)
    else:
        res = {"error": f"Unknown tool: {tool_name}"}

    return header + json.dumps(res, ensure_ascii=False, indent=2)
