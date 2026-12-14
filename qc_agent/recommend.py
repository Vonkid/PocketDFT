"""Conservative suggestions for under-specified single-molecule build requests."""
from copy import deepcopy
import math
import os
import re

from .recipe import _explicit_values
from .resource_locks import explicit_resources
from .supplied_geometry import xyz_atoms
from .tools import inspect_molecule

SOLVENTS={"乙腈":"acetonitrile","甲醇":"methanol","乙醇":"ethanol","甲苯":"toluene",
          "水中":"water","水溶液":"water","水相":"water","二氯甲烷":"dichloromethane",
          "氯仿":"chloroform","四氢呋喃":"tetrahydrofuran","丙酮":"acetone","二甲基亚砜":"dimethylsulfoxide"}


def suggestions(request, smiles, xyz, engine, scheduler="slurm"):
    text=request.lower()
    if not (smiles or xyz):
        return {},{}
    explicit=explicit_resources(request)
    from .job_compiler import _JOB_METHODS, _JOB_BASES
    methods=_explicit_values(request,_JOB_METHODS)
    bases=_explicit_values(request,_JOB_BASES)
    optical=bool(re.search(r"吸收|激发|absorption|uv[- /]?vis|vertical excitation|\btd(?:a|dft)?\b",text))
    orbital=bool(re.search(r"homo|lumo|前线轨道|单点|single point",text))
    linked=bool(re.search(r"link1|steps?\s*\d|[二三两四234]\s*步|优化|optimi[sz]|\bopt\b|频率|freq|force|梯度|stable|irc",text))
    if not (optical or orbital or linked or methods or bases):
        return {},{}
    if smiles:
        mol=inspect_molecule(smiles)
        if not mol["valid"]:
            raise ValueError(mol["error"])
        n=mol["heavy_atoms"]
    else:
        n=sum(a[0]!="H" for a in xyz_atoms(xyz))
    # Resource suggestions apply even when the user gives only one side of the RAM pair.
    tier=0 if n<=15 else 1 if n<=45 else 2
    cpu=(2,4,8)[tier]
    gb=(6,12,20)[tier] + (2 if optical else 0)
    if scheduler=="local":
        cpu=min(cpu,max(1,(os.cpu_count() or 2)//2))
        try:
            physical=os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")/2**30
        except (ValueError,OSError,AttributeError):
            physical=12
        gb=min(gb,math.floor(physical*.65))
    if "gaussian_mem_gb" in explicit:
        g=explicit["gaussian_mem_gb"]
        gb=max(gb,math.ceil(max(g+2,g/.88)))
    gb=explicit.get("slurm_mem_gb",gb)
    g=explicit.get("gaussian_mem_gb",min(gb-2,math.floor(.8*gb)))
    if g<=0 or g>min(gb-2,gb*.88)+1e-9:
        raise ValueError("Insufficient requested memory headroom")
    hours=((8,24,48) if optical or linked else (2,8,24))[tier]
    defaults=dict(cpus=cpu,gaussian_mem_gb=g,slurm_mem_gb=gb,slurm_time=f"{hours:02d}:00:00")
    rec={k:v for k,v in defaults.items() if k not in explicit}
    locks={"slurm":{**defaults,**explicit}}
    if not linked and (optical or orbital or methods or bases):
        if not methods and not re.search(r"[a-z0-9)][a-z0-9()-]*/(?:def2|sto|6-3|cc-|aug-|lanl|sdd)",text):
            rec["method"]="CAM-B3LYP" if optical else "B3LYP"
        if not bases and not re.search(r"(?:def2|6-3|cc-p|sto-|lanl|sdd|genecp|/[^ ]*basis)",text):
            rec["basis"]="def2SVP"
        names={v for k,v in SOLVENTS.items() if k in text or re.search(r"\b"+v+r"\b",text)}
        if re.search(r"\bwater\b",text):
            names.add("water")
        if len(names)>1 or (names and re.search(r"气相|无溶剂|gas phase",text)):
            raise ValueError("Conflicting solvent specifications")
        if names:
            locks["solvent"]=names.pop()
            models=re.findall(r"iefpcm|cpcm|smd|pcm",text)
            if len(set(models))>1:
                raise ValueError("Conflicting solvent models")
            if not models:
                rec["solvent_model"]="SMD"
            locks["solvent_model"]=models[0] if models else rec["solvent_model"]
        if re.search(r"气相|无溶剂|gas phase",text):
            locks.update(solvent=None,solvent_model=None)
        if optical and not re.search(r"nstates|\d+\s*(?:个|态|(?:singlet |triplet )?states)|三重|triplet|root",text):
            rec["nstates"]=10 if tier==0 else 20
        if optical and not re.search(r"\btd(?:a|dft)?\b|tamm|激发态优化",text):
            rec["job_type"]="td"
        if smiles and not re.search(r"(?:多重度|[单双二三四五]重|multiplicity|singlet|triplet|doublet|自由基|开壳)",text):
            from rdkit import Chem
            structure=Chem.MolFromSmiles(smiles)
            if (any(a.GetNumRadicalElectrons() or a.GetAtomicNum()>36 or 21<=a.GetAtomicNum()<=30 for a in structure.GetAtoms())
                    or mol["default_multiplicity"]!=1 or len(Chem.GetMolFrags(structure))!=1):
                raise ValueError("Please specify the spin multiplicity and check the molecular fragments")
            rec["multiplicity"]=1
        if smiles and not re.search(r"电荷|charge|中性|neutral",text):
            rec["charge"]=mol["formal_charge"]
    if len(methods)==1 and not linked:
        locks["method"]=next(iter(methods))
    if len(bases)==1 and not linked:
        locks["basis"]=next(iter(bases))
    if not linked:
        for key,pattern in (("charge",r"(?:电荷|charge)\s*(?:为|=|:)?\s*([+-]?\d+)"),
                            ("multiplicity",r"(?:多重度|multiplicity)\s*(?:为|=|:)?\s*(\d+)")):
            values=set(map(int,re.findall(pattern,text)))
            if len(values)>1:
                raise ValueError(f"Conflicting {key} values")
            if values:
                locks[key]=values.pop()
        if optical:
            values={int(a or b) for a,b in re.findall(
                r"nstates\s*=\s*(\d+)|(\d+)\s*(?:个\s*)?(?:激发态|态|(?:singlet |triplet )?states)",text)}
            if len(values)>1:
                raise ValueError("Conflicting explicit state counts")
            if values:
                locks["nstates"]=values.pop()
                rec.pop("nstates",None)
            if re.search(r"(?<![a-z])tda(?![a-z])|tamm",text):
                locks["job_type"]="tda"
                rec.pop("job_type",None)
            elif re.search(r"(?<![a-z])td(?:-?dft)?(?![a-z])",text):
                locks["job_type"]="td"
    if not linked and not optical and orbital:
        locks["job_type"]="sp"
    if engine=="orca" and not re.search(r"formchk|fchk",text):
        rec["formchk"]=False
    locks.update({k:v for k,v in rec.items() if k not in defaults})
    return rec,locks


def add_recommendations(request, rec):
    if not rec:
        return request
    fields={"cpus":"{} cores","slurm_mem_gb":"Slurm {}GB","gaussian_mem_gb":"Gaussian {}GB",
            "slurm_time":"walltime {}","nstates":"NStates={}","formchk":"no formchk"}
    return request+"\nUse these defaults for omitted settings: "+", ".join(
        fields.get(k,k+"={}").format(v) for k,v in rec.items())+"."


def apply_suggestions(proposal, locks):
    if not locks or proposal.get("action")!="build_job":
        return proposal
    result=deepcopy(proposal)
    if isinstance(result.get("slurm"),dict):
        result["slurm"].update(locks["slurm"])
    for k in ("charge","multiplicity","formchk"):
        if k in locks:
            result[k]=locks[k]
    steps=result.get("steps")
    if not isinstance(steps,list) or not steps:
        return result
    if len(steps)!=1 and set(locks)&{"method","basis","job_type","nstates","solvent"}:
        raise ValueError("Expected one calculation for the requested single-stage task")
    if len(steps)==1 and isinstance(steps[0],dict):
        s=steps[0]
        for k in ("method","basis","solvent","solvent_model"):
            if k in locks:
                s[k]=locks[k]
        if "job_type" in locks and s.get("job_type")!=locks["job_type"]:
            raise ValueError(f"Expected job_type {locks['job_type']}")
        if "nstates" in locks and s.get("job_type") in {"td","tda"}:
            op=s["job_type"]
            extra=s.get("extra_keywords")
            if isinstance(extra,list) and all(isinstance(x,str) for x in extra):
                match=[x for x in extra if re.match(op+r"(?:=|\(|$)",x,re.I)]
                value=f"nstates={locks['nstates']}"
                if not match:
                    extra.append(f"{op}=({value})")
                elif len(match)==1:
                    t=match[0]
                    if re.search(r"nstates=\d+",t,re.I):
                        t=re.sub(r"nstates=\d+",value,t,flags=re.I)
                    elif t.endswith(")"):
                        t=t[:-1]+","+value+")"
                    else:
                        raise ValueError(f"Include {op}=({value})")
                    extra[extra.index(match[0])]=t
    return result
