"""Check only constraints stated in a request or observable in its failed input."""
import re

from .gaussian import gen_basis_digest, memory_gib, parse_gjf, parse_slurm, time_seconds

from .resource_locks import explicit_resources

_COUNTS = {"一":1,"二":2,"两":2,"三":3,"四":4,"one":1,"two":2,"three":3,"four":4}

def expected_count(request):
    pattern=r"([一二两三四\d]+)\s*(?:个)?\s*(?:link1\s*)?(?:步骤|段作业)"
    english=r"\b(one|two|three|four|\d+)\s+(?:linked\s+|link1\s+)?(?:steps|stages)\b"
    counts=set()
    for token in re.findall(pattern,request,re.I)+re.findall(english,request,re.I):
        if token.isdigit():
            counts.add(int(token))
        elif token.lower() in _COUNTS:
            counts.add(_COUNTS[token.lower()])
    return counts.pop() if len(counts)==1 else None

def request_errors(request,gjf,slurm,original_gjf=None,original_slurm=None,log_tail="",*,verified_point=False,allow_stage_memory=False):
    steps=parse_gjf(gjf)
    script=parse_slurm(slurm)
    errors=[]
    try:
        locks=explicit_resources(request,allow_stage_memory=allow_stage_memory)
    except ValueError as exc:
        errors.append(str(exc))
        locks={}
    for engine,actual in (("Slurm",[script.get("mem_gb")]),
                          ("Gaussian",[memory_gib(s["link0"].get("mem","")) for s in steps])):
        wanted=locks.get(engine.lower()+"_mem_gb")
        if wanted is not None and any(x!=wanted for x in actual):
            errors.append(f"{engine} memory differs from the requested {wanted:g} GB.")
    if "cpus" in locks and script.get("cpus")!=locks["cpus"]:
        errors.append("CPU count differs from the explicit request.")
    if "slurm_time" in locks and time_seconds(script.get("time") or "")!=time_seconds(locks["slurm_time"]):
        errors.append("Walltime differs from the explicit request.")
    count=expected_count(request)
    if count is not None and len(steps)!=count:
        errors.append(f"Got {len(steps)} Gaussian stages. The request specifies {count}.")
    # Only enforce this ordered sequence when the request explicitly names it.
    if count==3 and re.search(r"优化.{0,55}(?:稳定性|Stable\s*=\s*Opt).{0,65}(?:频率|振动)|"
                              r"optimi[sz]\w*.{0,55}stability.{0,65}(?:freq|vibrat)",request,re.I|re.S):
        for i,op in enumerate(("opt","stable","freq")):
            if i<len(steps) and op not in steps[i]["signature"]:
                errors.append(f"Stage {i+1} is missing the requested {op} operation.")
    if original_gjf and original_slurm:
        prior=parse_gjf(original_gjf)
        previous=parse_slurm(original_slurm)
        # A filename or title change and the Cartesian placeholder do not repair
        # a native convergence/gradient failure or a scheduler allocation failure.
        relevant=re.search(r"\bl(?:502|716|9999|103)(?:\.exe)?\b|convergence failure|steps exceeded|linear angle in tors|out of memory|time limit",log_tail,re.I)
        route_changed=[s["signature"] for s in prior]!=[s["signature"] for s in steps]
        basis_changed=[gen_basis_digest(s) for s in prior]!=[gen_basis_digest(s) for s in steps]
        resource_changed=any(script.get(k)!=previous.get(k) for k in ("cpus","mem_gb")) or (
            time_seconds(script.get("time") or "") != time_seconds(previous.get("time") or ""))
        def checkpoint_and_memory(section):
            fields = section["link0"]
            return fields.get("oldchk"), memory_gib(fields.get("mem",""))
        link_changed=list(map(checkpoint_and_memory,prior))!=list(map(checkpoint_and_memory,steps))
        if relevant and not (route_changed or basis_changed or resource_changed or link_changed or verified_point):
            errors.append("The failed calculation still has the same route, basis, restart and allocation. Explain or correct the failure.")
    return errors
