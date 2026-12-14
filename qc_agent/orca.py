"""Fail-closed, single-node ORCA 6 renderer for the common build_job subset."""
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .job_compiler import _JOB_BASES, _JOB_METHODS, compile_job, resolve_job
from .delivery import coordinates
from .launch import write_launcher
from .supplied_geometry import validate_spin, xyz_atoms
from .job_schema import validate_job

METHOD = {k:k for k in ("HF","CAM-B3LYP","BP86","BLYP","TPSSh","M06","B2PLYP","CCSD(T)","MP2")}
METHOD.update({"B3LYP":"B3LYP/G","PBEPBE":"PBE","PBE1PBE":"PBE0","M062X":"M06-2X","M06L":"M06-L"})
BASES = {v: v.replace("def2","def2-") for v in _JOB_BASES.values()
         if v.startswith(("def2","cc-p","aug-cc-p")) or v in
         ("STO-3G","6-31G","6-31G(d)","6-31G(d,p)","6-311G","6-311G(d,p)")}
SOLVENT = {"water","acetonitrile","ethanol","methanol","toluene","benzene","acetone","chloroform",
           "dichloromethane","tetrahydrofuran","dimethylsulfoxide","hexane"}
OPS = {"sp":"SP","td":"SP","tda":"SP","opt":"Opt","freq":"Freq","opt_freq":"Opt Freq","force":"EnGrad"}


def resources(job):
    r=job["slurm"]
    # ORCA MaxCore is a soft per-process limit. Also respect the JSON engine budget.
    mb=int(min(r["gaussian_mem_gb"],.75*r["slurm_mem_gb"])*1024/r["cpus"])
    if mb<1:
        raise ValueError("ORCA memory per core is too small")
    return r["cpus"],mb


def step_text(step, job):
    op=step["job_type"]
    method=_JOB_METHODS.get(step["method"].lower())
    basis=_JOB_BASES.get(step["basis"].lower())
    if method not in METHOD or basis not in BASES or op not in OPS:
        raise ValueError(f"Unsupported ORCA method, basis or operation: {step['method']}/{step['basis']} {op}")
    if method in {"MP2","CCSD(T)","B2PLYP"} and op!="sp":
        raise ValueError("ORCA correlated and double-hybrid methods currently require sp")
    simple=[METHOD[method],BASES[basis],OPS[op]]
    if step.get("solvent_options"):
        raise ValueError("ORCA does not translate Gaussian solvent_options")
    if step["solvent"]:
        model,solvent=step["solvent_model"].upper(),step["solvent"].lower()
        if model not in {"CPCM","SMD"} or solvent not in SOLVENT:
            raise ValueError("ORCA needs an explicitly supported CPCM or SMD solvent. PCM/IEFPCM are not CPCM.")
        simple.append(f"{model}({solvent})")
    opts={}
    for keyword in step["extra_keywords"]:
        t=keyword.lower()
        if t=="nosymm":
            simple.append("NoUseSym")
        elif t in {"empiricaldispersion=gd3bj","empiricaldispersion=(gd3bj)"}:
            simple.append("D3BJ")
        elif t==op or (op=="opt_freq" and t in {"opt","freq"}):
            continue
        elif op in {"td","tda"} and (m:=re.fullmatch(op+r"=?\(([^()]+)\)",t)):
            for arg in m[1].split(","):
                if arg=="singlets" and job["multiplicity"]==1:
                    continue
                part=re.fullmatch(r"(nstates|root)=([1-9]\d*)",arg)
                if not part or part[1] in opts:
                    raise ValueError(f"Unsupported or repeated ORCA excited-state option: {arg}")
                opts[part[1]]=int(part[2])
        else:
            raise ValueError(f"Unsupported ORCA keyword: {keyword}")
    cpus,mb=resources(job)
    lines=["! "+" ".join(simple),f"%pal nprocs {cpus} end",f"%maxcore {mb}"]
    if op in {"td","tda"}:
        if "nstates" not in opts or opts.get("root",1)>opts["nstates"]:
            raise ValueError("ORCA TD/TDA requires NStates and a root within that range")
        lines.extend(["%tddft",f"  nroots {opts['nstates']}","  tda "+str(op=="tda").lower()])
        if "root" in opts:
            lines.append(f"  iroot {opts['root']}")
        lines.append("end")
    return "\n".join(lines)


def render_orca(decision, xyz, *, multistep="compound"):
    job=validate_job(decision)
    if job["action"]!="build_job" or job["steps"][0]["chk_mode"]!="new":
        raise ValueError("ORCA requires build_job with fresh geometry. Gaussian repair/checkpoints are unsupported.")
    if job["formchk"]:
        raise ValueError("ORCA cannot run Gaussian formchk. Explicitly disable formchk.")
    if multistep not in ("compound","new_job"):
        raise ValueError("Unknown ORCA multistep mode")
    blocks=[step_text(step,job) for step in job["steps"]]
    state=f"{job['charge']} {job['multiplicity']}"
    if xyz is None:  # preflight before potentially expensive embedding
        return
    validate_spin(xyz_atoms(xyz),job["charge"],job["multiplicity"])
    geometry="\n".join([f"* xyz {state}",*xyz.strip().splitlines()[2:],"*"])
    if len(blocks)==1:
        return f"{blocks[0]}\n{geometry}\n"
    if multistep=="new_job":
        # Legacy ORCA propagates options. Allow a narrow opt -> sp/TD series only.
        a,b=job["steps"][:2]
        if (len(blocks)!=2 or a["job_type"]!="opt" or b["job_type"] not in {"sp","tda","td"}
                or a["extra_keywords"] or a["solvent"]):
            raise ValueError("Unsafe $new_job option inheritance. Use compound instead.")
        return f"{blocks[0]}\n{geometry}\n$new_job\n{blocks[1]}\n* xyzfile {state}\n"
    return geometry+"\n%compound\n"+"".join("NewStep\n"+b+"\nStepEnd\n" for b in blocks)+"end\n"


def deliver_orca(decision, output: Path, profile, *, smiles=None, geometry_xyz=None, request="",
                 xtb="xtb", geometry_timeout=15, multistep="compound"):
    if output.exists():
        raise FileExistsError(str(output))
    job=resolve_job(decision,request)
    render_orca(job,None,multistep=multistep)
    payload=compile_job(job,profile,request=request,smiles=smiles,geometry_xyz=geometry_xyz)
    meta={"maxcore_mb":resources(job)[1]}
    if geometry_xyz is None:
        if not smiles:
            raise ValueError("Supply one structure for ORCA")
        body,elapsed=coordinates(smiles,job["charge"],job["multiplicity"],xtb,geometry_timeout)
        geometry_xyz=f"{len(body.strip().splitlines())}\nSMILES\n{body}"
        meta.update(geometry_method="RDKit ETKDGv3 + GFN2-xTB",geometry_seconds=elapsed)
    else:
        meta.update(geometry_method="supplied XYZ")
    inp=render_orca(job,geometry_xyz,multistep=multistep)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage=Path(tmp)/"package"
        stage.mkdir(mode=0o700)
        (stage/"job.inp").write_text(inp)
        write_launcher(stage,profile,payload["slurm"],"orca")
        stage.rename(output)
    if len(job["steps"])>1:
        meta["multistep"]=multistep
        if multistep=="new_job":
            meta["warning"]="ORCA deprecates $new_job due to option inheritance."
    return meta
