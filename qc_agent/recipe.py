"""One-shot model decisions rendered as local Gaussian and Slurm job packages."""
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .delivery import prepare_package
from .gaussian import parse_gjf, parse_slurm, route_signature, scientific_intent, time_seconds
from .profile import ComputeProfile
from .tools import inspect_error_log, inspect_molecule, lint_gaussian

_RESOURCE_KEYS = {"cpus", "gaussian_gb", "slurm_gb", "walltime"}
_LINK = re.compile(r"(?im)^(--link1--[ \t]*)$")
_ROUTE = re.compile(r"(?m)^#[^\n]*(?:\n[^\s%#\-][^\n]*|\n[ \t]+\S[^\n]*)*(?=\n[ \t]*\n)")
# Generation covers built-in basis sets, ordinary explicit geometry and sequential
# all-checkpoint Link1 steps. Route operators consuming secondary input are excluded.
_KEYWORDS = {"sp", "td", "tda", "opt", "freq", "scf", "scrf", "pop", "stable", "int", "integral",
             "geom", "guess", "density", "nosymm", "symmetry", "empiricaldispersion", "5d", "6d", "7f", "10f"}


# A bounded catalogue of native route spellings for the recipe runner. Other
# methods and explicit bases can still be handled through the file-based agent.
_METHODS = {x.lower(): x for x in ("HF", "B3LYP", "CAM-B3LYP", "PBE1PBE", "B3PW91", "wB97XD", "M062X", "MP2")}
_METHODS.update({x.lower(): x for x in ("BP86","PBEPBE","BLYP","M06","M06L","MN15","TPSSh","LC-wPBE","B2PLYP","CCSD(T)")})
_METHODS.update({"pbe":"PBEPBE", "ccsd-t":"CCSD(T)", "lc-wpbe":"LC-wPBE","m06-l":"M06L"})
_METHODS.update({"pbe0": "PBE1PBE", "wb97x-d": "wB97XD", "m06-2x": "M062X"})
_BASES = {x.lower(): x for x in ("STO-3G", "def2SVP", "def2SVPD", "def2TZVP", "def2TZVPP",
                                  "def2QZVP", "def2QZVPP", "cc-pVDZ", "cc-pVTZ",
                                  "aug-cc-pVDZ", "aug-cc-pVTZ")}
_BASES.update({x.lower(): x for x in ("LANL2DZ","SDD","6-311+G(2d,p)")})
_BASES.update({k.replace("def2","def2-"):v for k,v in _BASES.items() if k.startswith("def2")})
for _valence in ("6-31", "6-311"):
    for _diffuse in ("", "+", "++"):
        _basis = _valence + _diffuse + "G"
        for _pol in ("", "(d)", "(d,p)"):
            _BASES[(_basis + _pol).lower()] = _basis + _pol
        _BASES[_basis.lower() + "*"] = _basis + "(d)"
        _BASES[_basis.lower() + "**"] = _basis + "(d,p)"


def _explicit_values(request, vocabulary):
    words = "|".join(re.escape(x) for x in sorted(vocabulary, key=len, reverse=True))
    matches = re.finditer(r"(?<![a-z0-9+_*-])(?:" + words + r")(?![a-z0-9+_*(-])", request, re.I)
    return {vocabulary[m.group().lower()] for m in matches}


def check_generation_request(request, pairs):
    requested = []
    for hit in re.finditer(r"(?<![a-zA-Z0-9_-])([a-zA-Z][a-zA-Z0-9_-]*(?:\([tT]\))?)[ \t]*/[ \t]*"
                           r"([a-zA-Z0-9+*-]+(?:\([a-zA-Z0-9,]+\))?)", request):
        method, basis = (x.lower() for x in hit.groups())
        if method not in _METHODS and basis not in _BASES and not re.match(r"def2|(?:aug-)?cc-p|6-3|sto-|gen(?:ecp)?$", basis):
            continue
        if method not in _METHODS or basis not in _BASES:
            raise ValueError(f"Explicit requested method/basis is outside the recipe catalogue: {hit.group()}")
        requested.append((_METHODS[method], _BASES[basis]))
    if requested:
        if len(set(requested)) == 1 and all(x == requested[0] for x in pairs):
            return
        if requested == pairs:
            return
        raise ValueError(f"Model method/basis {pairs} disagrees with explicit request {requested}")
    for index, vocabulary in enumerate((_METHODS, _BASES)):
        values = _explicit_values(request, vocabulary)
        if values and (len(values) != 1 or any(p[index] not in values for p in pairs)):
            raise ValueError("Model disagrees with the requested method or basis, or the assignment is ambiguous")


def keep_input_verbatim(request):
    return bool(re.search(r"(?:保持|保留|维持|不改动?|不修改)\s*(?:原(?:始|来)的?)?\s*Gaussian\s*的?\s*(?:原(?:始|来)的?)?\s*输入"
                          r"|(?:preserve|keep|retain|leave)\s+(?:the\s+)?(?:original\s+)?Gaussian\s+(?:input|deck)"
                          r"|Gaussian\s+(?:input|deck)\s+(?:unchanged|verbatim)", request, re.I))


def parse_decision(text):
    text = text.strip()
    if wrapper := re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S | re.I):
        text = wrapper[1]

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate recipe key {key}")
            result[key] = value
        return result

    value = json.loads(text, object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("Expected a single JSON recipe")
    return value


def route_line(value, *, generate):
    if not isinstance(value, str) or not re.fullmatch(r"#[pnt]?[ \t]+[A-Za-z0-9 /()*+,=.\-]+", value, re.I):
        raise ValueError("Expected one Gaussian route line with no continuations or external input")
    signature = route_signature(value)
    methods = [k for k in signature if "/" in k]
    if len(methods) != 1 or not re.fullmatch(r"[a-z0-9][a-z0-9-]*(?:\(t\))?/[a-z0-9][a-z0-9()*+,\-]*", methods[0]):
        raise ValueError("Expected one method and basis set")
    if generate:
        unsupported = set(signature) - _KEYWORDS - set(methods)
        if unsupported or methods[0].split("/")[1] in {"gen", "genecp", "chkbasis"}:
            raise ValueError("Generation supports built-in bases and standard route keywords only")
        if any("read" in opts for k, opts in signature.items() if k != "guess"):
            raise ValueError("Secondary Gaussian input cards are unsupported")
        if signature.get("opt", set()) & {"modredundant", "readfc", "readfreeze", "restart", "qst2", "qst3"}:
            raise ValueError("This optimization requires additional input")
    return value


def resource_directives(values, profile):
    from .resource_locks import memory_literal
    if type(values.get("cpus")) is not int or values["cpus"]<=0:
        raise ValueError("Invalid cpus")
    if type(values.get("slurm_gb")) not in (int,float):
        raise ValueError("Invalid slurm_gb")
    memory=memory_literal(values["slurm_gb"],scheduler=True)
    if not isinstance(values.get("walltime"), str) or not re.fullmatch(
            r"(?:\d+-)?\d{1,3}:\d{2}:\d{2}", values["walltime"]) or not time_seconds(values["walltime"]):
        raise ValueError("Expected positive Slurm walltime HH:MM:SS")
    return (profile.headers() +
            f"#SBATCH --ntasks=1\n#SBATCH --cpus-per-task={values['cpus']}\n"
            f"#SBATCH --mem={memory}\n#SBATCH --time={values['walltime']}\n")


def generate_input(decision, profile, request=""):
    if set(decision) != _RESOURCE_KEYS | {"routes", "charge", "multiplicity", "formchk"}:
        raise ValueError("Unexpected or missing generation decision fields")
    for k in ("charge", "multiplicity", "gaussian_gb"):
        if type(decision[k]) is not int or (k != "charge" and decision[k] < 1):
            raise ValueError(f"Invalid {k}")
    if type(decision["formchk"]) is not bool or not isinstance(decision["routes"], list) or not decision["routes"]:
        raise ValueError("Expected nonempty routes and boolean formchk")
    script = resource_directives(decision, profile)
    pairs = []
    chunks = []
    for i, raw in enumerate(decision["routes"]):
        route = route_line(raw, generate=True)
        sig = route_signature(route)
        method, basis = next(k.split("/") for k in sig if "/" in k)
        if method not in _METHODS or basis not in _BASES:
            raise ValueError(f"Unsupported recipe method/basis: {method}/{basis}")
        pairs.append((_METHODS[method], _BASES[basis]))
        route = re.sub(re.escape(method + "/" + basis),
                       lambda _: _METHODS[method] + "/" + _BASES[basis], route, count=1, flags=re.I)
        if i == 0 and ("geom" in sig or "read" in sig.get("guess", ())):
            raise ValueError("The first generation step requires explicit geometry")
        if i and (sig.get("geom") != {"allcheck"} or "read" not in sig.get("guess", ())):
            raise ValueError("A later generation step must use Geom=AllCheck Guess=Read")
        chk = f"step-{i+1}.chk"
        link = f"%oldchk=step-{i}.chk\n" if i else ""
        link += f"%chk={chk}\n%nprocshared={decision['cpus']}\n%mem={decision['gaussian_gb']}GB\n"
        body = "" if i else f"\nGaussian calculation\n\n{decision['charge']} {decision['multiplicity']}\n@CARTESIAN@\n"
        chunks.append(f"{link}{route}\n{body}\n")
    check_generation_request(request, pairs)
    if decision["formchk"]:
        script += f"formchk {chk} {chk[:-4]}.fchk\n"
    return {"gjf": "--Link1--\n".join(chunks), "slurm": script}


def repair_input(decision, original, slurm, profile):
    if set(decision) != {"route_updates", "resources"} or not isinstance(decision["route_updates"], list):
        raise ValueError("Unexpected or missing repair decision fields")
    changes = decision["resources"]
    if not isinstance(changes, dict) or set(changes) - _RESOURCE_KEYS:
        raise ValueError("Unsupported resource adjustment")
    if not decision["route_updates"] and not changes:
        raise ValueError("No repair proposed")
    if "gaussian_gb" in changes and (type(changes["gaussian_gb"]) is not int or changes["gaussian_gb"] <= 0):
        raise ValueError("Invalid Gaussian memory")
    prev = parse_slurm(slurm)
    if prev["has_cubegen"] or prev["partition"] not in profile.partitions or prev["account"] != profile.account:
        raise ValueError("Unsupported original Slurm profile or postprocessor")
    if set(prev["directives"]) - {"account", "partition", "job-name", "nodes", "ntasks", "cpus-per-task", "mem", "time", "output", "error"}:
        raise ValueError("Original Slurm script requires extra scheduling directives")
    resources = dict(cpus=prev["cpus"], slurm_gb=prev["mem_gb"], walltime=prev["time"])
    if resources["slurm_gb"] is not None and float(resources["slurm_gb"]).is_integer():
        resources["slurm_gb"] = int(resources["slurm_gb"])
    resources.update(changes)
    scheduler = resource_directives(resources, profile)
    for chk in prev["formchk_inputs"]:
        scheduler += f"formchk {chk} {chk[:-4]}.fchk\n"
    chunks = _LINK.split(original)
    seen = set()
    before = parse_gjf(original)
    if len(before) != len(chunks[::2]):
        raise ValueError("Unrecognized Gaussian Link1 separator")
    for edit in decision["route_updates"]:
        if not isinstance(edit, dict) or set(edit) != {"step", "route"} or type(edit["step"]) is not int:
            raise ValueError("Expected a numbered route replacement")
        i = edit["step"] - 1
        if not 0 <= i < len(before) or i in seen:
            raise ValueError("Unknown or duplicate repair step")
        seen.add(i)
        route = route_line(edit["route"], generate=False)
        old, new = before[i]["signature"], route_signature(route)
        for key in set(old) | set(new):
            if key not in {"scf", "opt"} and old.get(key) != new.get(key):
                raise ValueError(f"Unsupported change to {key}; repair scope is numerical SCF or optimization")
        if len(_ROUTE.findall(chunks[2*i])) != 1:
            raise ValueError("Could not isolate the original route")
        chunks[2*i] = _ROUTE.sub(lambda _: route, chunks[2*i], count=1)
    if "gaussian_gb" in changes or "cpus" in changes:
        for j in range(0, len(chunks), 2):
            for k, target, suffix in (("gaussian_gb", "mem", "GB"), ("cpus", "nprocshared", "")):
                if k in changes:
                    pattern = rf"(?im)^%{target}=[^\n]*$"
                    if len(re.findall(pattern, chunks[j])) != 1:
                        raise ValueError(f"Missing or repeated %{target}")
                    chunks[j] = re.sub(pattern, f"%{target}={changes[k]}{suffix}", chunks[j], count=1)
    deck = "".join(chunks)
    if scientific_intent(before) != scientific_intent(parse_gjf(deck)):
        raise ValueError("Repair changed scientific intent")
    return {"gjf":deck, "slurm":scheduler}


def deliver_decision(decision, output: Path, profile: ComputeProfile, *, smiles=None, original=None, slurm=None,
                     checkpoint=None, xtb="xtb", geometry_timeout=15, request="", failure_tail=""):
    if output.exists():
        raise FileExistsError(output)
    if original is None:
        return prepare_package(generate_input(decision, profile, request), output, profile, smiles=smiles, xtb=xtb,
                               geometry_timeout=geometry_timeout, require_formchk=decision["formchk"])
    preserve = keep_input_verbatim(request)
    oom = inspect_error_log(failure_tail)["detected_errors"]
    scheduler_oom = bool(re.search(r"\bOUT_OF_MEMORY\b", failure_tail, re.I)) or (
        "MEMORY_OOM_FAILURE" in oom and bool(re.search(r"slurmstepd|slurmctld|oom[-_ ]kill", failure_tail, re.I))
    )
    if decision.get("route_updates") and (preserve or scheduler_oom):
        raise ValueError("A Gaussian route change conflicts with the explicit input-preservation request or scheduler OOM")
    payload = repair_input(decision, original, slurm, profile)
    if preserve and payload["gjf"] != original:
        raise ValueError("Requested unchanged Gaussian input was modified")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "package"
        result = prepare_package(payload, stage, profile, original_gjf=original, original_slurm=slurm,
                                 checkpoint=checkpoint)
        # The generic packager normalizes coordinates. This path patches the
        # original bytes; validate the literal final deck before publishing it.
        rendered_script = (stage / "job.slurm").read_text()
        check = lint_gaussian(payload["gjf"], rendered_script, profile=profile)
        if not check["passed"]:
            raise ValueError("Repaired original failed static checks: " + ", ".join(check["errors"]))
        (stage / "job.gjf").write_text(payload["gjf"])
        stage.rename(output)
    return result


def typed_prompt(request, *, smiles=None, original=None, slurm=None, tail=None):
    if original is None:
        molecule = inspect_molecule(smiles or "")
        if not molecule.get("valid"):
            raise ValueError("A valid SMILES is required")
        system = """Convert the calculation request to one JSON object. Use only these keys:
steps: an ordered array. Each step has method (functional name), basis (basis name), job (one of sp, opt, freq, opt_freq, td, tda), states (integer for td/tda, null otherwise), solvent_model (one of gas, smd, pcm, iefpcm, cpcm), solvent (Gaussian English solvent name, null for gas).
charge, multiplicity, cpus, gaussian_gb, slurm_gb: integers. walltime: HH:MM:SS string. formchk: boolean.
td and tda are vertical absorption jobs. Use the job and number of states requested. Keep separate methods or job steps only when requested. Supply values, not Gaussian syntax. No code fences, comments, native inputs or coordinates."""
        data = {"request": request, "smiles": smiles, "molecular_charge":molecule.get("formal_charge")}
    else:
        if not slurm or not tail:
            raise ValueError("Repair needs the original input and failure log")
        original_steps = parse_gjf(original)
        script = parse_slurm(slurm)
        system = """Choose a numerical Gaussian or scheduler repair from the user's request, original calculation, and failure report. Give JSON with exactly two keys.
changes: array of changes. Each entry has step (1-based integer), keyword (scf or opt), options (array of Gaussian numerical option strings). The host merges the named options into that step and preserves all other steps verbatim. Supported SCF options include QC, XQC, YQC, NoVarAcc, MaxCycle=N, Conver=N. Optimization numerical options include Cartesian, CalcFC, MaxCycles=N, MaxStep=N. Include only changes that address the diagnosed failure.
resources: object. Keep it empty unless the failure needs a resource change. Allowed keys cpus, gaussian_gb, slurm_gb, walltime. Resource-only repairs use an empty changes array. Return unsupported with empty changes and resources if no supported repair is warranted. No coordinates, route strings or explanation."""
        data = {"request":request, "original_steps":[{"step":i+1, "route":s["route"],
                "link0":s["link0"]} for i,s in enumerate(original_steps)],
                "original_slurm":{"cpus":script["cpus"],"slurm_gb":script["mem_gb"],"walltime":script["time"]},
                "failure_tail":tail,"detected_errors":inspect_error_log(tail)["detected_errors"]}
    return [{"role":"system","content":system},{"role":"user","content":json.dumps(data,ensure_ascii=False)}]


def typed_decision(data, *, original=None):
    if original is None:
        if set(data) != _RESOURCE_KEYS | {"charge","multiplicity","formchk","steps"}:
            raise ValueError("Unexpected or missing typed generation fields")
        jobs = {"sp":"SP", "opt":"Opt", "freq":"Freq", "opt_freq":"Opt Freq", "td":"TD", "tda":"TDA"}
        recipes = data["steps"]
        if not isinstance(recipes, list) or not recipes:
            raise ValueError("A workflow requires at least one step")
        solvation = {"gas", "smd", "pcm", "iefpcm", "cpcm"}
        routes = []
        for i, step in enumerate(recipes):
            if not isinstance(step, dict) or set(step) != {"method","basis","job","states","solvent_model","solvent"}:
                raise ValueError("Incomplete typed Gaussian step")
            for key, pattern in (("method",r"[a-zA-Z][a-zA-Z0-9-]*(?:\([tT]\))?"), ("basis",r"[a-zA-Z0-9][a-zA-Z0-9+*,()\-]*")):
                if not isinstance(step[key], str) or not re.fullmatch(pattern, step[key]):
                    raise ValueError(f"Invalid Gaussian {key}")
            job = str(step["job"]).lower()
            if job not in jobs:
                raise ValueError("Unsupported job type")
            keyword = jobs[job]
            states = step["states"]
            if job in {"td","tda"}:
                if type(states) is not int or states < 1:
                    raise ValueError("TD/TDA requires positive states")
                keyword += f"=(NStates={states})"
            elif states is not None:
                raise ValueError("states belongs only to TD/TDA")
            solvent_model = str(step["solvent_model"]).lower()
            solvent = step["solvent"]
            if solvent_model not in solvation or (solvent_model == "gas" and solvent is not None):
                raise ValueError("Unsupported solvation model")
            route = f"#p {step['method']}/{step['basis']} {keyword}"
            if solvent_model != "gas":
                if not isinstance(solvent,str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9-]*",solvent):
                    raise ValueError("Expected a Gaussian solvent name")
                route += f" SCRF=({solvent_model.upper()},Solvent={solvent})"
            if i:
                route += " Geom=AllCheck Guess=Read"
            routes.append(route)
        return {**{k:v for k,v in data.items() if k != "steps"},"routes":routes}

    if set(data) != {"changes","resources"} or not isinstance(data["changes"],list):
        raise ValueError("Expected changes and resources for typed repair")
    before = parse_gjf(original)
    updates = []
    seen = set()
    allowed = {"scf":r"(?:qc|xqc|yqc|novaracc|maxcycle=[1-9]\d*|conver=[1-9]\d*)",
               "opt":r"(?:cartesian|calcfc|maxcycles=[1-9]\d*|maxstep=[1-9]\d*)"}
    for change in data["changes"]:
        if not isinstance(change,dict) or set(change) != {"step","keyword","options"}:
            raise ValueError("Invalid numerical repair")
        n, key, items = change["step"], str(change["keyword"]).lower(), change["options"]
        if type(n) is not int or not 1<=n<=len(before) or n in seen or key not in allowed:
            raise ValueError("Expected one numerical keyword change per selected step")
        seen.add(n)
        if not isinstance(items,list) or not items or any(
            not isinstance(x,str) or not re.fullmatch(allowed[key], x, re.I) for x in items
        ):
            raise ValueError("Unsupported numerical option")
        section = before[n-1]
        sig = section["signature"]
        if key == "opt" and key not in sig:
            raise ValueError("Cannot introduce an optimization during a numerical repair")
        new = [x.lower() for x in items]
        # Mutually exclusive choices replace the same option on the old card.
        def option_kind(option):
            if key=="scf" and option in {"qc","xqc","yqc"}:
                return "scf_algorithm"
            return option.split("=")[0]
        kinds = {option_kind(x) for x in new}
        if len(kinds) != len(new):
            raise ValueError("Incompatible or duplicate numerical options")
        kept = sorted(x for x in sig.get(key, ()) if option_kind(x) not in kinds)
        term = f"{key}=("+",".join([*kept,*new])+")"
        route = section["route"]
        pattern = rf"(?i)(?<!\S){key}(?:\s*=\s*(?:\([^()]*\)|[^\s()]+)|\([^()]*\))?(?=\s|$)"
        if key in sig:
            if len(re.findall(pattern,route)) != 1:
                raise ValueError("Unsupported or repeated numerical route keyword")
            route = re.sub(pattern,term,route)
        else:
            route += " "+term
        updates.append({"step":n,"route":route})
    return {"route_updates":updates,"resources":data["resources"]}
