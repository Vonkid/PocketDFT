"""Offline integration tests. Mock programs exercise launchers, not physics."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import pytest

from qc_agent.job_compiler import compile_job, deliver_job, resolve_job
from qc_agent.orca import deliver_orca, render_orca
from qc_agent.profile import ComputeProfile
from qc_agent.recommend import suggestions, apply_suggestions
from qc_agent.results import parse_log,parse_lines
from qc_agent.launch import SCRIPT
from qc_agent.delivery import submit_or_command
from qc_agent.recipe import generate_input
from test_job_compiler import build, repair

ROOT=Path(__file__).resolve().parents[1]
FIX=ROOT/"tests/fixtures/gaussian"
XYZ="3\nwater\nO 0.00000000 0 0\nH 0.9572 0 0\nH -0.24 0.927 0\n"


def test_schema_contract_unchanged():
    assert hashlib.sha256((ROOT/"schemas/job-v1.schema.json").read_bytes()).hexdigest()==(
        "583fe0149eb7987ba08306ee6c0f270c0b16d84d01a88ff5fe0d4dbb4fcc6f74")


def test_profile_optional():
    p=ComputeProfile.load(ROOT/"profiles/slurm-example.json")
    default=compile_job(build("sp"))["slurm"]
    for item in (p.account, p.partitions[0],p.module):
        assert item not in default
        assert item in compile_job(build("sp"),p)["slurm"]
    assert "#SBATCH --account" not in default


@pytest.mark.parametrize("bad",[dict(account="x\n#SBATCH --bad"),dict(partitions="gpu"),
    dict(queue="q;echo"),dict(env_setup_cmds="module load bad"),dict(clean_scratch="false"),
    dict(memory_fraction=1),dict(scratch_root="relative"),dict(scheduler="x")])
def test_bad_profiles(bad):
    with pytest.raises(ValueError):
        ComputeProfile(**bad)


@pytest.mark.parametrize("scheduler",list(SCRIPT))
@pytest.mark.parametrize("engine",["orca","gaussian"])
@pytest.mark.parametrize("clean",[True,False])
def test_script_execution(tmp_path,scheduler,engine,clean):
    scratch=tmp_path/"scratch space"
    scratch.mkdir()
    sentinel=scratch/"keep"
    sentinel.write_text("keep")
    package=tmp_path/"output"
    job=build("sp")
    job["formchk"]=False
    job["slurm"]["slurm_time"]="1-03:10:00"
    env=dict(os.environ,PATH=str(tmp_path)+":"+os.environ["PATH"],PBS_O_WORKDIR=str(package),
             SLURM_SUBMIT_DIR=str(package))
    profile=tmp_path/"profile.json"
    profile.write_text(json.dumps(dict(scheduler=scheduler,env_setup_cmds=["export IS_READY=yes"],
                           GAUSS_SCRDIR=str(scratch),partition="compute",queue="workq",
                           account="lab",clean_scratch=clean)))
    p=ComputeProfile.load(profile)
    program=tmp_path/("g16" if engine=="gaussian" else "orca")
    program.write_text("""#!/bin/bash
set -eu
test "$IS_READY" = yes
echo warning >&2
if [[ $# == 0 ]]; then
  test -d "$GAUSS_SCRDIR"
  cat
else
  test "$1" = job.inp
  cat "$1"
  echo "artifact" > job.gbw
fi
""")
    program.chmod(0o700)
    (deliver_job if engine=="gaussian" else deliver_orca)(job,package,p,geometry_xyz=XYZ,xtb="missing")
    path=package/SCRIPT[scheduler]
    text=path.read_text()
    assert os.access(path,os.X_OK)
    assert "#SBATCH" not in text if scheduler!="slurm" else "#SBATCH --account=lab" in text
    if scheduler=="pbs":
        assert "#PBS -q workq" in text and "ncpus=4:mem=8192mb" in text and "walltime=27:10:00" in text
    if scheduler=="local":
        assert "#PBS" not in text and "SUBMIT_DIR" not in text
    subprocess.run([str(path)],cwd=tmp_path,env=env,check=True)
    out=(package/"job.log").read_text()
    assert (package/"job.err").read_text()=="warning\n"
    assert sentinel.read_text()=="keep"
    assert len(list(scratch.glob("chem.*")))==int(not clean)
    if engine=="gaussian":
        assert "O 0.00000000 0.0 0.0" in out and "O 0.00000000 0 0" in (package/"job.gjf").read_text()
    else:
        assert (package/"orca-files/job.gbw").is_file()
        assert "* xyz 0 1" in out and not (package/"job.gjf").exists()
    if scheduler!="local":
        cmd=submit_or_command(package,"host","/tasks",offline=True)["command"]
        assert ("qsub" if scheduler=="pbs" else "sbatch") in cmd
        assert ("job.inp" if engine=="orca" else "job.gjf") in cmd


def test_gaussian_nonzero_and_cleanup(tmp_path):
    fake=tmp_path/"g16"
    fake.write_text("#!/bin/bash\nexit 17\n")
    fake.chmod(0o700)
    out=tmp_path/"run"
    deliver_job(build("sp"),out,ComputeProfile(scheduler="local",scratch_root=str(tmp_path),
                clean_scratch=True),geometry_xyz=XYZ)
    r=subprocess.run([str(out/"run.sh")],env=dict(os.environ,PATH=f"{tmp_path}:"+os.environ["PATH"]))
    assert r.returncode==17 and not list(tmp_path.glob("chem.*"))


@pytest.mark.parametrize("method,basis,route",[
    ("PBE","def2-SVP","PBEPBE/def2SVP"),("PBEPBE","def2-TZVP","PBEPBE/def2TZVP"),
    ("BP86","LANL2DZ","BP86/LANL2DZ"),("CCSD(T)","6-311+G(2d,p)","CCSD(T)/6-311+G(2d,p)"),
    *[(m,"SDD",m+"/SDD") for m in ("BLYP","M06","M06L","MN15","TPSSh","LC-wPBE","B2PLYP")]])
def test_new_catalogue(method,basis,route):
    job=build("sp")
    job["steps"][0].update(method=method,basis=basis)
    req=method+"/"+basis
    assert route in compile_job(job,request=req)["gjf"]
    legacy=dict(cpus=4,gaussian_gb=6,slurm_gb=8,walltime="01:00:00",routes=["#p "+req+" sp"],
                charge=0,multiplicity=1,formchk=False)
    assert route in generate_input(legacy,ComputeProfile(),req)["gjf"]


def test_orca_mapping_and_multistep():
    job=build("opt","td")
    job["formchk"]=False
    job["steps"][1].update(method="PBE",basis="def2-TZVP",solvent_model="smd",solvent="acetonitrile",
                           extra_keywords=["td=(singlets, nstates=12, root=2)"])
    a=render_orca(job,XYZ)
    assert a.count("NewStep")==2 and a.count("StepEnd")==2 and a.count("* xyz ")==1
    assert "B3LYP/G def2-SVP Opt" in a and "PBE def2-TZVP SP SMD(acetonitrile)" in a
    assert "nroots 12" in a and "tda false" in a and "iroot 2" in a
    assert "%pal nprocs 4 end" in a and "%maxcore 1536" in a
    b=render_orca(job,XYZ,multistep="new_job")
    assert b.count("$new_job")==1 and "* xyzfile 0 1" in b
    job["steps"][0]["solvent_model"]="SMD"
    job["steps"][0]["solvent"]="water"
    with pytest.raises(ValueError,match="inheritance"):
        render_orca(job,XYZ,multistep="new_job")


def test_orca_tda():
    job=build("tda")
    job.update(formchk=False)
    job["slurm"].update(gaussian_mem_gb=14,slurm_mem_gb=16)
    job["steps"][0].update(solvent_model="CPCM",solvent="Water",extra_keywords=["tda(nstates=8)"])
    a=render_orca(job,XYZ)
    assert "CPCM(water)" in a and "tda true" in a and "nroots 8" in a and "%maxcore 3072" in a


@pytest.mark.parametrize("edits",[dict(extra_keywords=["IOp(9/40=4)"]),dict(extra_keywords=["SCF=XQC"]),
    dict(solvent_model="iefpcm",solvent="water"),dict(basis="SDD"),dict(chk_mode="checkpoint"),
    dict(job_type="td",extra_keywords=["td=(nstates=1,root=2)"]),dict(job_type="stable")])
def test_unsupported_orca_no_outputs(tmp_path,edits):
    d=build("sp")
    d["formchk"]=False
    d["steps"][0].update(edits)
    with pytest.raises(ValueError):
        deliver_orca(d,tmp_path/"bad",ComputeProfile(),geometry_xyz=XYZ)
    assert not (tmp_path/"bad").exists()


def test_orca_no_formchk_or_repair():
    for d in [build("sp"),repair("oom",slurm_mem_gb=24)]:
        with pytest.raises(ValueError,match="ORCA"):
            render_orca(d,XYZ)


def test_defaults_and_overrides():
    req="帮我算一下这个染料在乙腈里的 HOMO/LUMO 和吸收颜色"
    rec,locks=suggestions(req,"c1ccccc1",None,"gaussian")
    big,_=suggestions(req,"C"*50,None,"gaussian")
    assert big["cpus"]>rec["cpus"] and big["slurm_mem_gb"]>rec["slurm_mem_gb"]
    job=apply_suggestions(build("td"),locks)
    inp=compile_job(job,request=req)["gjf"].lower()
    assert "cam-b3lyp/def2svp" in inp and "acetonitrile" in inp and "nstates=10" in inp
    q=req+" PBE/def2-TZVP，8核，PBS 16GB，Gaussian 12GB，2小时，TD 7态"
    rec,locks=suggestions(q,"CO",None,"gaussian")
    assert not set(rec)&{"method","basis","cpus","slurm_mem_gb","gaussian_mem_gb","nstates","slurm_time"}
    job=resolve_job(apply_suggestions(build("td"),locks),q)
    assert job["slurm"]==dict(cpus=8,slurm_mem_gb=16,gaussian_mem_gb=12,slurm_time="02:00:00")
    assert "PBEPBE/def2TZVP" in compile_job(job,request=q)["gjf"]
    with pytest.raises(ValueError):
        suggestions("算吸收","[CH3]",None,"gaussian")


def test_real_g16_closed_shell():
    d=parse_log(FIX/"water-td.txt")
    assert d["status"]=="normal" and d["electronic_energy"]["hartree"]==-76.4087199598
    assert d["frontier"]["gap_eV"]==pytest.approx(9.72889,abs=.00001)
    assert d["excited_states"][0]["transitions"][0]["coefficient"]==.70714
    assert d["excited_states"][2]["f"]==.0929 and d["excited_states"][1]["wavelength_nm"]==123.02
    assert d["s2"] is None and d["td_total_energy"]["hartree"]==-76.1137634804


def test_real_g16_spin_and_partial():
    d=parse_log(FIX/"oh-sp.txt")
    assert d["multiplicity"]==2 and d["s2"]==.7519 and d["s2_after"]==.75 and not d["warnings"]
    assert d["orbitals"]["beta"]["homo"]["hartree"]==-.30239
    assert d["orbitals"]["alpha"]["lumo"]["hartree"]==.07304
    f=parse_log(FIX/"water-freq.txt")
    assert f["status"]=="incomplete" and len(f["frequencies_cm1"])==3 and f["warnings"]
    assert parse_log(FIX/"integer-coordinate-error.txt")["error_code"]=="l101"


def test_later_link_failure_and_warnings():
    lines=(FIX/"water-td.txt").read_text()+"""
 Charge = 0 Multiplicity = 2
 SCF Done: E(UHF) = -1.0D+02
 S**2 before annihilation 1.233, after 0.77
 Frequencies --  -70.13 -5.3 34.91
 Error termination via Lnk1e in l502.exe
"""
    d=parse_lines(lines.splitlines())
    assert len(d["steps"])==2 and d["error_code"]=="l502" and not d["excited_states"]
    assert d["imaginary_count"]==2 and d["imaginary_frequencies_cm1"]==[-70.13,-5.3]
    assert d["s2_delta"]==pytest.approx(.483) and len(d["warnings"])==3
    assert d["electronic_energy"]["hartree"]==-100


def test_parse_cli_stdlib_only(tmp_path):
    out=tmp_path/"report.json"
    p=subprocess.run(["python3","-S",str(ROOT/"recipe_infer.py"),"parse",str(FIX/"water-td.txt"),
                      "--output",str(out)],text=True,capture_output=True,check=True)
    assert "HOMO-LUMO Gap" in p.stdout and json.loads(out.read_text())["status"]=="normal"


def test_double_hybrid_uses_corrected_energy():
    data=parse_log(FIX/"double-hybrid.txt")
    assert data["electronic_energy"]["hartree"]==pytest.approx(-1.1604066030888)
    assert data["scf_energy"]["hartree"]==pytest.approx(-1.15466861477)


@pytest.mark.parametrize("engine",["gaussian","orca"])
def test_cli_direct_json_with_scheduler_override(engine,tmp_path):
    import sys
    command=[str(ROOT/"qc-agent"),"--engine",engine,"--decision-json",str(ROOT/"examples/portable/absorption.json"),
             "--xyz",str(ROOT/"examples/portable/water.xyz"),"--profile",str(ROOT/"profiles/local-example.json"),
             "--scheduler","pbs","--output",str(tmp_path/"test")]
    r=subprocess.run(command,env=dict(os.environ,QC_AGENT_PYTHON=sys.executable),text=True,capture_output=True,check=True)
    result=json.loads(r.stdout)
    assert result["scheduler"]=="pbs" and result["status"]=="offline" and result["engine"]==engine
    assert "qsub job.pbs" in result["command"] and (tmp_path/"test/job.pbs").exists()


def test_gaussian_mixed_wall_time_resources():
    d=build("sp")
    x=resolve_job(d,"2 cores, 10 GiB total memory, %mem=6000MB, 2h")
    assert x["slurm"]["slurm_mem_gb"]==10 and x["slurm"]["gaussian_mem_gb"]==6000/1024
