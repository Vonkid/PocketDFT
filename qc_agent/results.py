"""Streaming Gaussian log summary. Standard library only, no model or RDKit."""
import argparse
import json
import math
from pathlib import Path
import re

from .physics import summarize

EV = 27.211386245988
NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[DEde][+-]?\d+)?"
MO = re.compile(r"^\s*(Alpha|Beta)\s+(occ|virt)\.\s+eigenvalues\s*--(.*)",re.I)
STATE = re.compile(rf"^\s*Excited State\s+(\d+):\s*(.*?)\s+({NUM})\s+eV\s+({NUM})\s+nm\s+f=\s*({NUM})",re.I)
TRANS = re.compile(rf"^\s*(\d+[AB]?)\s*(->|<-)\s*(\d+[AB]?)\s+({NUM})\s*$",re.I)
ERROR = re.compile(r"Error termination|Convergence failure|out of memory|oom[_ -]kill|time limit|No space left on device|Erroneous write|segmentation violation",re.I)


def num(token):
    value = float(token.replace("D","E").replace("d","e"))
    if not math.isfinite(value):
        raise ValueError("Non-finite Gaussian result")
    return value


def energy(value):
    return {"hartree":value,"eV":value*EV} if value is not None else None


def frontier(occ, virt):
    return dict(homo=energy(occ), lumo=energy(virt),
                gap_eV=None if occ is None or virt is None else (virt-occ)*EV)


def blank():
    return dict(route="",solvent=None,unstable=False,stable=False,optimized=False,status="incomplete",error_code=None,charge=None,multiplicity=None,
                electronic_energy=None,scf_energy=None,energy_type=None,td_total_energy=None,
                orbitals={},excited_states=[],frequencies_cm1=[],s2=None,s2_after=None,warnings=[])


def finish(row, levels):
    for channel, values in levels.items():
        row["orbitals"][channel] = frontier(values.get("occ"),values.get("virt"))
    occ = [x["occ"] for x in levels.values() if "occ" in x]
    virt = [x["virt"] for x in levels.values() if "virt" in x]
    row["frontier"] = frontier(max(occ,default=None), min(virt,default=None))
    negative = [x for x in row["frequencies_cm1"] if x<0]
    row.update(imaginary_frequencies_cm1=negative,imaginary_count=len(negative))
    if negative:
        row["warnings"].append(f"负频率 {len(negative)} 个，请结合振动模式和计算目标复核")
    if row["status"]!="normal":
        row["warnings"].append("本段未正常结束，已有数值仅供诊断")
    if row["s2"] is not None and row["multiplicity"]:
        s=(row["multiplicity"]-1)/2
        row["s2_expected"]=s*(s+1)
        row["s2_delta"]=row["s2"]-row["s2_expected"]
        if abs(row["s2_delta"])>0.1 + 1e-10:
            row["warnings"].append("可能存在自旋污染，湮灭前 <S**2> 偏差超过 0.1")
    for state in row["excited_states"]:
        state["transitions"].sort(key=lambda x:abs(x["coefficient"]),reverse=True)
    return row


def parse_lines(lines, *, transition_state=False, expected=None):
    steps=[]
    row,levels=blank(),{}
    active=None
    last_link=None
    collecting = False
    for line in lines:
        marker = re.match(r"^\s*(?:--Link1--|Link1:|Entering Gaussian System)", line, re.I)
        new_section = re.match(r"^\s*(?:Entering Link 1\s*=|Charge\s*=|SCF Done:|#|Normal termination|Frequencies\s+--|Excited State\s+\d+:)",line,re.I)
        if ((marker and (row["route"] or row["charge"] is not None or row["electronic_energy"]
                         or row["frequencies_cm1"] or row["excited_states"] or row["status"] != "incomplete"))
                or (row["status"] != "incomplete" and new_section)):
            steps.append(finish(row,levels))
            row,levels=blank(),{}
            active=last_link=None
            collecting = False
        if line.lstrip().startswith("#"):
            row["route"] = line.lstrip().rstrip("\r\n")
            collecting = True
            continue
        if collecting:
            if not line.strip() or re.search(r"wave\s*function|Optimization completed|<S\*\*2>|Solvent\s*:", line, re.I) or re.match(r"^\s*-{3,}",line) or new_section or marker or ERROR.search(line):
                collecting = False
            else:
                # Gaussian wraps long cards at fixed columns, even in the middle of a token.
                row["route"] += line[1:].rstrip("\r\n") if line.startswith(" ") else line.rstrip("\r\n")
                continue
        if re.search(r"Optimization completed|Stationary point found",line,re.I):
            row["optimized"] = True
        if re.search(r"wave\s*function\s+(?:is\s+(?:not stable|unstable)|has\s+(?:an?\s+)?[^.]*instability)|(?:RHF|UHF|RKS|UKS|internal)\S* instability", line, re.I):
            row["unstable"] = True
        if re.search(r"wave\s*function is stable",line,re.I):
            row["stable"] = True
        if m:=re.match(r"^\s*Solvent\s*[:=]\s*([\w-]+)",line,re.I):
            row["solvent"] = m[1].lower()
        if m:=re.search(r"Charge\s*=\s*(-?\d+)\s+Multiplicity\s*=\s*(\d+)",line):
            row.update(charge=int(m[1]),multiplicity=int(m[2]))
        if m:=re.search(rf"SCF Done:\s*(E\(.+?\))\s*=\s*({NUM})",line):
            row.update(scf_energy=energy(num(m[2])),electronic_energy=energy(num(m[2])),
                       energy_type=m[1],td_total_energy=None,s2=None,s2_after=None,excited_states=[])
            levels={}
            active=None
        if m:=re.search(rf"\b(E[RU]?MP2|E[RU]?MP3|E\(B2PLYP\)|CCSD\(T\)|E\(CORR\))\s*=\s*({NUM})",line,re.I):
            row.update(electronic_energy=energy(num(m[2])),energy_type=m[1])
        if m:=re.search(rf"Total Energy,\s*E\(TD[^)]*\)\s*=\s*({NUM})",line):
            row["td_total_energy"]=energy(num(m[1]))
        if m:=MO.match(line):
            spin,kind=m[1].lower(),m[2].lower()
            if spin=="alpha" and kind=="occ" and "virt" in levels.get(spin,{}):
                levels={}
            data=levels.setdefault(spin,{})
            vals=[num(v) for v in re.findall(NUM,m[3])]
            if vals and "*" not in m[3]:
                if kind=="occ":
                    data["occ"]=vals[-1]
                else:
                    data.setdefault("virt",vals[0])
            elif "*" in m[3]:
                row["warnings"].append("轨道数值溢出，前线轨道可能不完整")
                data[kind]=None
        if m:=STATE.match(line):
            if int(m[1])==1:
                row["excited_states"]=[]
            active=dict(state=int(m[1]),label=m[2].strip(),energy_eV=num(m[3]),
                        wavelength_nm=num(m[4]),f=num(m[5]),transitions=[])
            row["excited_states"].append(active)
            continue
        if active is not None:
            if m:=TRANS.match(line):
                active["transitions"].append(dict(left=m[1],direction=m[2],right=m[3],coefficient=num(m[4])))
            elif line.strip():
                active=None
        if m:=re.search(r"^\s*Frequencies\s+--+\s+(.+)",line):
            for token in m[1].split():
                if re.fullmatch(NUM, token):
                    row["frequencies_cm1"].append(num(token))
                else:
                    row["incomplete_modes"] = True
        if "Initial guess" not in line and "Excited State" not in line:
            if m:=re.search(rf"<S\*\*2>\s*=\s*({NUM})",line):
                row["s2"]=num(m[1])
            if m:=re.search(rf"S\*\*2 before annihilation\s+({NUM}),\s*after\s+({NUM})",line):
                row.update(s2=num(m[1]),s2_after=num(m[2]))
        if m:=re.search(r"\(Enter\s+.*?l(\d+)\.exe",line,re.I):
            last_link="l"+m[1]
        if re.match(r"^\s*Normal termination",line,re.I):
            row.update(status="normal",error_code=None)
        elif ERROR.search(line):
            code=row["error_code"]
            if m:=re.search(r"\bl(\d+)\.exe|processed by link\s+(\d+)",line,re.I):
                code="l"+(m[1] or m[2])
            for pattern,label in (("out of memory|oom[_ -]kill","OOM"),("time limit","TIMEOUT"),
                                  ("No space left|Erroneous write","FileIO"),("Convergence failure","SCF")):
                if re.search(pattern,line,re.I):
                    code=label
            row.update(status="error",error_code=code or last_link or "error")
    steps.append(finish(row,levels))
    return summarize(steps, transition_state=transition_state, expected=expected)


def parse_log(path, **kwargs):
    with Path(path).open(errors="replace") as stream:
        return parse_lines(stream, **kwargs)


def table(result):
    rows=[]
    for index,step in enumerate(result["steps"],1):
        state={"normal":"Normal termination","incomplete":"Incomplete","error":"Error termination"}[step["status"]]
        rows.append(f"\nStep {index}   {state}   {step['error_code'] or ''}")
        rows.append(f"{'Energy':<23}{'Hartree':>17}{'eV':>16}")
        def show(name,e):
            if e:
                rows.append(f"{name:<23}{e['hartree']:17.10f}{e['eV']:16.5f}")
        show(step["energy_type"],step["electronic_energy"])
        show("TD total",step["td_total_energy"])
        for spin,orb in step["orbitals"].items():
            show(spin+" HOMO",orb["homo"])
            show(spin+" LUMO",orb["lumo"])
            if orb["gap_eV"] is not None:
                rows.append(f"{spin} HOMO-LUMO Gap  {orb['gap_eV']:.5f} eV")
        if len(step["orbitals"])>1 and step["frontier"]["gap_eV"] is not None:
            rows.append(f"Across spins gap    {step['frontier']['gap_eV']:.5f} eV")
        if step["excited_states"]:
            rows.append("State    eV       nm       f      Leading amplitudes")
        for st in step["excited_states"]:
            moves="  ".join(f"{t['left']}{t['direction']}{t['right']} ({t['coefficient']:+.4f})"
                            for t in st["transitions"][:3])
            rows.append(f"{st['state']:>3} {st['energy_eV']:8.4f} {st['wavelength_nm']:8.2f} {st['f']:8.4f}  {moves} {st['label']}")
        if step["frequencies_cm1"]:
            rows.append(f"Imaginary modes {step['imaginary_count']}  {step['imaginary_frequencies_cm1']} cm^-1")
        else:
            rows.append("未见频率数据")
        if step["s2"] is not None:
            rows.append(f"<S**2> {step['s2']}  expected {step.get('s2_expected','?')}  after {step['s2_after']}")
        rows.extend("! "+w for w in step["warnings"])
    rows.append(f"Overall  {result['overall_status']}")
    for f in result["physics_gate"]["findings"]:
        rows.append(f"{f['severity']}  Step {f['step']}  {f['code']}  {f['message']}")
    return "\n".join(rows)


def main(argv):
    parser=argparse.ArgumentParser(prog="pocketdft parse")
    parser.add_argument("log",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--transition-state", action="store_true", help="Expect one imaginary mode in each frequency calculation")
    args=parser.parse_args(argv)
    out=args.output or args.log.with_name("summary.json")
    try:
        if out.resolve()==args.log.resolve() or (out.exists() and out.samefile(args.log)):
            raise ValueError("Choose a different summary path")
        result=parse_log(args.log, transition_state=args.transition_state)
        out.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    except (OSError,ValueError) as error:
        parser.error(str(error))
    print(table(result))
    print(f"\nJSON  {out}")
