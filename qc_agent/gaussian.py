"""Parsers shared by the archive importer, static grader and local runner."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import hashlib
import math
import re
import shlex
from pathlib import Path


CARTESIAN = "@CARTESIAN@"
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?"
_ATOM = re.compile(rf"^([A-Za-z]{{1,2}}|\d+)\s+({_NUMBER})\s+({_NUMBER})\s+({_NUMBER})$")
_LINK = re.compile(r"(?im)^\s*--link1--[ \t]*$")


def route_terms(route: str) -> list[str]:
    """Split at top-level whitespace, keeping Gaussian parenthesized options."""
    terms = []
    depth = 0
    current = []
    for part in re.findall(r"\s+|[^\s(),=]+|[(),=]", route.lower()):
        if part.isspace():
            if depth == 0 and current:
                terms.append("".join(current))
                current.clear()
        else:
            depth += (part == "(") - (part == ")")
            current.append(part)
    if current:
        terms.append("".join(current))
    if terms and terms[0] == "#":
        terms.pop(0)
        if terms and terms[0] in {"p", "n", "t"}:
            terms.pop(0)
    elif terms and terms[0] in {"#p", "#n", "#t"}:
        terms.pop(0)
    return terms


def options(term: str) -> tuple[str, frozenset[str]]:
    opening = term.find("(")
    equals = term.find("=")
    if opening >= 0 and (equals < 0 or opening < equals):
        key, _, value = term.partition("(")
        if "/" in key or key.startswith(("iop", "gen")):
            return term, frozenset()
    else:
        key, _, value = term.partition("=")
    return key, frozenset(value.strip("()").split(",")) - {""}


def gen_basis_digest(section: dict, *, recover_header: bool = False) -> str | None:
    """Fingerprint an explicit Gaussian94 orbital basis, preserving centers, shells and primitives.

    Gaussian stops reading at the first blank line. Only when recovering a failed input
    may a leading comment-only paragraph be skipped to identify the intended data.
    """
    if not any(key.endswith("/gen") for key in section["signature"]):
        return None
    for block in section["extra_blocks"]:
        lines = [tokens for line in block.splitlines() if (tokens := line.split("!", 1)[0].split())]
        if lines or not recover_header:
            break
    else:
        return None
    if not lines:
        return None
    numbers = []
    index = 0
    try:
        while index < len(lines):
            center = lines[index]
            if len(center) < 2 or center[-1] != "0" or not all(
                re.fullmatch(r"-?(?:[A-Za-z]{1,2}|[1-9]\d*)", atom) for atom in center[:-1]
            ):
                return None
            numbers.append(" ".join(atom.upper() for atom in center))
            index += 1
            first_shell = index
            while index < len(lines) and lines[index] != ["****"]:
                header = lines[index]
                if len(header) != 3 or not re.fullmatch(r"(?:SP|[SPDFGHIJKL])", header[0], re.I):
                    return None
                if not header[1].isdigit():
                    return None
                count = int(header[1])
                if count < 1 or index + count >= len(lines):
                    return None
                numbers.append(header[0].upper() + " " + str(count))
                for tokens in ([header[2]], *lines[index + 1:index + count + 1]):
                    numeric = [Decimal(x.upper().replace("D", "E")) for x in tokens]
                    if not all(x.is_finite() for x in numeric):
                        return None
                    row = []
                    for value in numeric:
                        sign, digits, exponent = value.as_tuple()
                        mantissa = "".join(map(str, digits)).rstrip("0")
                        row.append(f"{sign}:{mantissa}:{exponent + len(digits) - len(mantissa)}" if mantissa else "0")
                    numbers.append(" ".join(row))
                index += count + 1
            if index == first_shell or index >= len(lines):
                return None
            numbers.append("****")
            index += 1
    except (InvalidOperation, ValueError, OverflowError):
        return None
    return hashlib.sha256("\n".join(numbers).encode()).hexdigest()


def route_signature(route: str) -> dict[str, frozenset[str]]:
    signature: dict[str, frozenset[str]] = {}
    for term in route_terms(route):
        if "/" in term and not term.startswith("iop"):
            signature[term] = frozenset()
            continue
        key, values = options(term)
        signature[key] = signature.get(key, frozenset()) | values
    return signature


def parse_gjf(text: str) -> list[dict]:
    sections = []
    for index, chunk in enumerate(_LINK.split(text.strip("\n"))):
        blocks = re.split(r"\n[ \t]*\n(?:[ \t]*\n)*", chunk.strip())
        header = blocks[0].splitlines()
        directives = {}
        while header and header[0].lstrip().startswith("%"):
            name, _, value = header.pop(0).strip()[1:].partition("=")
            directives[name.lower()] = value.strip()
        route = " ".join(line.strip() for line in header)
        signature = route_signature(route)
        geom = signature.get("geom", frozenset())
        molecule = blocks[2].splitlines() if len(blocks) > 2 and "allcheck" not in geom else []
        charge, multiplicity = None, None
        atoms = []
        placeholder = False
        if molecule and re.fullmatch(r"[+-]?\d+\s+\d+", molecule[0].strip()):
            charge, multiplicity = map(int, molecule[0].split())
            coordinates = molecule[1:]
            placeholder = coordinates == [CARTESIAN]
            for line in coordinates:
                match = _ATOM.fullmatch(line.strip())
                if not match:
                    atoms.clear()
                    break
                atom, *point = match.groups()
                values = tuple(float(x.replace("D", "E").replace("d", "e")) for x in point)
                if not all(map(math.isfinite, values)):
                    atoms.clear()
                    break
                atoms.append((atom, *values))
        sections.append({
            "step_index": index, "route": route, "route_lower": route.lower(), "signature": signature,
            "link0": directives, "charge": charge, "multiplicity": multiplicity,
            "atoms": atoms, "placeholder": placeholder, "coord_lines": len(atoms),
            "has_coordinates": bool(atoms) or placeholder,
            "extra_blocks": blocks[1:] if "allcheck" in geom else blocks[3:],
        })
    return sections


def normalize_smd_aliases(gjf: str) -> str:
    chunks = _LINK.split(gjf.strip("\n"))
    aliases = {"mecn": "Acetonitrile", "ch3cn": "Acetonitrile", "h2o": "Water"}
    for index, chunk in enumerate(chunks):
        parts = re.split(r"(\n[ \t]*\n)", chunk, maxsplit=1)
        if len(parts) != 3:
            continue
        header, separator, content = parts
        route = re.search(r"(?ms)^\s*#.*", header)
        if not route:
            continue
        instruction = route[0]
        signature = route_signature(instruction)
        if "smd" in signature and "scrf" not in signature:
            hit = re.search(r"(?<!\S)SMD\(([A-Za-z][A-Za-z0-9-]*)\)(?=\s|$)", instruction, re.I)
            if hit:
                solvent = aliases.get(hit[1].lower(), hit[1])
                instruction = instruction[:hit.start()] + f"SCRF=(SMD,Solvent={solvent})" + instruction[hit.end():]
        instruction = re.sub(
            r"(\bSolvent\s*=\s*)(MeCN|CH3CN|H2O)\b",
            lambda match: match[1] + aliases[match[2].lower()],
            instruction, flags=re.I,
        )
        chunks[index] = header[:route.start()] + instruction + separator + content
    return "\n\n--Link1--\n".join(chunks) + "\n\n"


def scientific_intent(sections: list[dict]) -> list[dict]:
    core = {"td", "tda", "freq", "scrf", "pop", "empiricaldispersion", "field", "stable"}
    steps = []
    for section in sections:
        signature = section["signature"]
        intent = {key: sorted(values) for key, values in signature.items() if "/" in key or key in core}
        if "opt" in signature:
            intent["opt"] = sorted(signature["opt"] & {"ts", "modredundant", "readfreeze"})
        steps.append(intent)
    return steps


def materialize_geometries(input_text: str, by_step: dict[int, str]) -> str:
    chunks = _LINK.split(input_text.strip("\n"))
    for index, chunk in enumerate(chunks):
        if index not in by_step:
            if re.search(r"(?m)^@CARTESIAN@$", chunk):
                raise ValueError(f"No explicit coordinates are available for step {index + 1}")
            continue
        blocks = re.split(r"\n[ \t]*\n(?:[ \t]*\n)*", chunk.strip())
        if len(blocks) < 3 or not re.fullmatch(r"[+-]?\d+\s+\d+", blocks[2].splitlines()[0].strip()):
            raise ValueError(f"Missing charge/multiplicity in step {index + 1}")
        charge_line = blocks[2].splitlines()[0]
        blocks[2] = charge_line + "\n" + by_step[index]
        if len(blocks) > 3 and blocks[3].strip() == CARTESIAN:
            del blocks[3]
        chunks[index] = "\n\n".join(blocks)
    return "\n\n--Link1--\n".join(chunk.strip("\n") for chunk in chunks) + "\n\n"


def memory_gib(value: str, *, slurm: bool = False) -> float | None:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(kw|mw|gw|[kmgt]?b?)?", value.strip().lower())
    if not match:
        return None
    amount, suffix = match.groups()
    suffix = suffix or ("m" if slurm else "b")
    bytes_per_unit = {"b": 1, "k": 2**10, "m": 2**20, "g": 2**30, "t": 2**40}
    factor = 8 if suffix.endswith("w") else 1
    prefix = suffix[0]
    return float(amount) * bytes_per_unit[prefix] * factor / 2**30


def time_seconds(value: str) -> int | None:
    if not re.fullmatch(r"(?:\d+-)?\d+(?::\d{1,2}){0,2}", value):
        return None
    days, sep, clock = value.partition("-")
    if not sep:
        clock = days
        days = "0"
    parts = [int(part) for part in clock.split(":")]
    if sep:
        seconds = sum(part * factor for part, factor in zip(parts, (3600, 60, 1)))
    elif len(parts) == 1:
        seconds = parts[0] * 60
    else:
        seconds = sum(part * (60**index) for index, part in enumerate(reversed(parts)))
    return int(days) * 86400 + seconds


def parse_slurm(text: str) -> dict:
    aliases = {"-A": "account", "-p": "partition", "-c": "cpus-per-task",
               "-t": "time", "-n": "ntasks", "-N": "nodes"}
    directives = {}
    modules = []
    commands = []
    scheduler_header = True
    for line in text.splitlines():
        stripped = line.strip()
        if scheduler_header and stripped.startswith("#SBATCH "):
            try:
                args = shlex.split(stripped[len("#SBATCH "):], comments=True)
            except ValueError:
                continue
            if not args:
                continue
            flag, _, val = args[0].partition("=")
            directives[aliases.get(flag, flag.removeprefix("--"))] = val or (args[1] if len(args) > 1 else "")
        elif stripped and not stripped.startswith("#"):
            scheduler_header = False
            commands.append(stripped)
            match = re.match(r"^module\s+(?:load|add)\s+([^;&|#]+)", stripped)
            if match:
                modules.extend(match[1].split())
    body = "\n".join(commands)
    cpus = directives.get("cpus-per-task", "")
    invocation = re.compile(r'(?m)^\s*(?:(?:srun|time)\s+)?(?:["\']?[^\s"\']+/)?g16["\']?(?=\s|<|$)')
    return {
        "has_shebang": bool(re.match(r"^#![^\n]*\bbash\b", text)),
        "cpus": int(cpus) if cpus.isdecimal() and len(cpus) < 8 else None,
        "mem_gb": memory_gib(directives.get("mem", ""), slurm=True),
        "time": directives.get("time"), "partition": directives.get("partition"),
        "account": directives.get("account"), "directives": directives,
        "modules": modules, "has_module_gaussian": any(re.search(r"gaussian|\bg16\b", m, re.I) for m in modules),
        "has_scrdir": bool(re.search(r"(?m)^(?:export\s+)?GAUSS_SCRDIR\s*=", body)),
        "has_g16_cmd": bool(invocation.search(body)),
        "package_io": any(invocation.match(command) and re.search(
            r"""<\s*["']?(?:(?:\./)?job\.gjf|\$scratch/decimal\.gjf)["']?\s*>\s*["']?(?:\./)?job\.log["']?(?=\s|$)""", command
        ) for command in commands),
        "scratch_initialized": bool(re.search(r"(?m)^mkdir\b.*GAUSS_SCRDIR|\$\(mktemp\s+-d\b", body)),
        "has_formchk": bool(re.search(r'(?m)^\s*(?:[^\s]+/)?formchk\s+', body)),
        "formchk_inputs": re.findall(r"""(?m)^\s*(?:[^\s]+/)?formchk\s+["']?(?:\./)?([^\s"']+)""", body),
        "has_cubegen": bool(re.search(r'(?m)^\s*(?:[^\s]+/)?cubegen\s+', body)),
    }
