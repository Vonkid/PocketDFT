"""Synthetic contracts only. No model, xTB process, SSH, archive or Gaussian is needed."""
import json
import sys

import pytest

import recipe_infer
from qc_agent.gaussian import parse_gjf, parse_slurm
from qc_agent.job_compiler import compile_job, deliver_job
from qc_agent.profile import ComputeProfile


def build(*kinds):
    return dict(action="build_job", charge=0, multiplicity=1, formchk=True,
                slurm=dict(cpus=4, gaussian_mem_gb=6, slurm_mem_gb=8, slurm_time="02:00:00"),
                steps=[dict(job_type=kind, method="B3LYP", basis="def2SVP", solvent_model=None,
                            solvent=None, extra_keywords=[], chk_mode="previous" if i else "new")
                       for i, kind in enumerate(kinds)])


def failed(*kinds):
    payload = compile_job(build(*kinds))
    return dict(original=payload["gjf"].replace("@CARTESIAN@", "He 0 0 0"), slurm=payload["slurm"])


def repair(code, **edits):
    return dict(action="repair_job", diagnosis=code, patch=dict(
        {"step": 1, "add_route_keywords": [], "remove_route_keywords": [], "use_last_geom_or_chk": "original"},
        **edits))


def test_tda_is_single_step():
    job = build("tda")
    job["steps"][0].update(method="CAM-B3LYP", basis="6-31G(d)", solvent_model="SMD", solvent="Acetonitrile",
                           extra_keywords=["TDA=(NStates=10)", "IOp(9/40=4)"])
    result = compile_job(job, smiles="[He]", request="单步 CAM-B3LYP/6-31G(d)，4 核，Gaussian 6GB")
    assert "SCRF=(SMD,Solvent=Acetonitrile)" in result["gjf"]
    assert "TDA=(NStates=10)" in result["gjf"] and "--Link1--" not in result["gjf"]
    assert result["gjf"].count("@CARTESIAN@") == 1 and "@CARTESIAN@" not in result["slurm"]
    assert "GAUSS_SCRDIR" in result["slurm"] and "formchk step-1.chk" in result["slurm"]


def test_chained_job():
    job = build("opt", "stable", "freq")
    job["steps"][1].update(extra_keywords=["Stable=Opt"])
    result = compile_job(job, request="三步骤，依次优化、稳定性、频率")
    assert result["gjf"].count("--Link1--") == 2
    assert result["gjf"].count("Geom=AllCheck Guess=Read") == 2
    assert result["gjf"].count("@CARTESIAN@") == 1
    assert "formchk step-3.chk" in result["slurm"]
    steps = parse_gjf(result["gjf"])
    for i in (1, 2):
        assert steps[i]["link0"]["oldchk"] == steps[i-1]["link0"]["chk"]
    with pytest.raises(ValueError):
        compile_job(job, request="单步")


@pytest.mark.parametrize("kw", ["Opt", "Geom=AllCheck", "Guess=Read", "%chk=x.chk", "SCF=XQC\n--Link1--", "SCF=XQC Opt"])
def test_reject_hidden_operations(kw):
    job = build("td")
    job["steps"][0]["extra_keywords"] = [kw]
    with pytest.raises(ValueError):
        compile_job(job)


def test_exceed_memory_or_wrong_request():
    job = build("sp")
    for request in ("Slurm 16GB", "12 核", "06:00:00", "Gaussian 7 GB", "HF/STO-3G"):
        with pytest.raises(ValueError):
            compile_job(job, request=request)
    job["slurm"].update(gaussian_mem_gb=17, slurm_mem_gb=20)
    compile_job(job)
    job["slurm"].update(gaussian_mem_gb=18)
    with pytest.raises(ValueError):
        compile_job(job)


def test_oom_and_timeout():
    case = failed("sp")
    oom = compile_job(repair("oom", slurm_mem_gb=12), **case)
    assert oom["gjf"] == case["original"] and parse_slurm(oom["slurm"])["mem_gb"] == 12
    longer = compile_job(repair("timeout", slurm_time="04:00:00"), **case)
    assert longer["gjf"] == case["original"] and parse_slurm(longer["slurm"])["time"] == "04:00:00"
    for edits in ({"slurm_mem_gb": 8}, {"slurm_mem_gb": 12, "gaussian_mem_gb": 8},
                  {"slurm_mem_gb": 12, "add_route_keywords": ["SCF=XQC"]}):
        with pytest.raises(ValueError):
            compile_job(repair("oom", **edits), **case)


def test_patch_only_second_step_and_reject_retry():
    case = failed("opt", "freq")
    case["original"] = case["original"].replace(" Freq", " Freq SCF=QC")
    patch = repair("l502", step=2, add_route_keywords=["SCF=(XQC,MaxCycle=512)"], remove_route_keywords=["scf"])
    result = compile_job(patch, **case)
    assert result["gjf"].split("--Link1--")[0] == case["original"].split("--Link1--")[0]
    assert result["slurm"] == case["slurm"]
    assert "SCF=(XQC,MaxCycle=512)" in result["gjf"] and "SCF=QC" not in result["gjf"]
    with pytest.raises(ValueError):
        compile_job(patch, original=result["gjf"], slurm=case["slurm"])


def test_last_geometry(tmp_path):
    case = failed("opt")
    patch = repair("l9999", use_last_geom_or_chk="last_geometry")
    tail = """ Standard orientation:
 -----
 Coordinates (Angstroms)
 -----
 1 2 0 0.0 0.125 0.0
 -----
 l9999.exe"""
    output = tmp_path / "local"
    deliver_job(patch, output, ComputeProfile(), failure_tail=tail, **case)
    assert parse_gjf((output / "job.gjf").read_text())[0]["atoms"] == [("He", 0., .125, 0.)]
    with pytest.raises(ValueError):
        compile_job(patch, failure_tail=tail.replace("1 2 0", "1 3 0"), **case)


def test_checkpoint_required(tmp_path):
    case = failed("opt")
    patch = repair("l9999", use_last_geom_or_chk="checkpoint")
    out = tmp_path / "retry"
    with pytest.raises(ValueError, match="checkpoint"):
        deliver_job(patch, out, ComputeProfile(), **case)
    assert not out.exists()
    checkpoint = tmp_path / "original.chk"
    checkpoint.write_bytes(b"fixture")
    deliver_job(patch, out, ComputeProfile(), checkpoint=checkpoint, **case)
    assert (out / "seed.chk").read_bytes() == b"fixture"
    contents = (out / "job.gjf").read_text()
    assert "Geom=AllCheck Guess=Read" in contents and "He 0" not in contents


def test_cli_offline_skips_model(monkeypatch, tmp_path, capsys):
    case = failed("sp")
    argv = ["recipe_infer.py", "保留原 Gaussian 输入，Slurm 12GB", "--offline", "--output", str(tmp_path / "out")]
    for opt, body in (("decision-json", json.dumps(repair("oom", slurm_mem_gb=12))),
                      ("original-gjf", case["original"]), ("original-slurm", case["slurm"]),
                      ("log", "Out of memory")):
        path = tmp_path / opt
        path.write_text(body)
        argv.extend(["--" + opt, str(path)])
    monkeypatch.setattr(sys, "argv", argv)
    recipe_infer.main()
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "offline" and "sbatch" in out["command"]
    assert (tmp_path / "out" / "job.gjf").read_text() == case["original"]


@pytest.mark.parametrize("mode", ["checkpoint", "check", "guess_checkpoint"])
def test_build_external_checkpoint(mode, monkeypatch, tmp_path):
    job = build("sp", "freq")
    job["steps"][0].update(chk_mode=mode, basis="ChkBasis")
    if mode == "checkpoint":
        job.update(charge=None, multiplicity=None)
    payload = compile_job(job, request="B3LYP/ChkBasis 后 B3LYP/def2SVP")
    first = parse_gjf(payload["gjf"])[0]
    assert first["link0"]["oldchk"] == "seed.chk" and first["link0"]["chk"] == "step-1.chk"
    assert first["placeholder"] == (mode == "guess_checkpoint")
    assert ("allcheck" in first["signature"].get("geom", ())) == (mode == "checkpoint")
    assert ("check" in first["signature"].get("geom", ())) == (mode == "check")
    assert first["charge"] == (None if mode == "checkpoint" else 0)
    path = tmp_path / "local"
    with pytest.raises(ValueError, match="--checkpoint"):
        deliver_job(job, path, ComputeProfile())
    source = tmp_path / "source.chk"
    source.write_bytes(b"fixture")
    monkeypatch.setattr("qc_agent.job_compiler.coordinates", lambda *args: ("He 0 0 0", .1))
    deliver_job(job, path, ComputeProfile(), checkpoint=source, smiles="[He]" if mode == "guess_checkpoint" else None)
    assert (path / "seed.chk").read_bytes() == source.read_bytes()
    assert "@CARTESIAN@" not in (path / "job.gjf").read_text()


def test_basis_catalogue():
    job = build("sp")
    job["steps"][0]["basis"] = "3-21G"
    assert "B3LYP/3-21G" in compile_job(job, request="B3LYP/3-21G")["gjf"]
    job["steps"][0]["basis"] = "ChkBasis"
    with pytest.raises(ValueError, match="external checkpoint"):
        compile_job(job)


@pytest.mark.parametrize("basis", ["6-311++G(2d,p)", "6-31+G(d,p)"])
def test_thermo_options(basis):
    job = build("freq")
    job["steps"][0].update(basis=basis,
                           extra_keywords=["GFINPUT", "Temperature=298.15", "Pressure=1", "Units=Angstroms"])
    deck = compile_job(job, request=f"B3LYP/{basis}")["gjf"]
    assert "GFINPUT Temperature=298.15 Pressure=1 Units=Angstroms" in deck


@pytest.mark.parametrize("change", [{"slurm_time":"05:00:00"}, {"slurm_mem_gb": 15}, {"cpus": 9},
                                     {"gaussian_mem_gb": 4}, {"formchk": False}])
def test_unrequested_edits_rejected(change):
    with pytest.raises(ValueError, match="Unrequested"):
        compile_job(repair("l502", add_route_keywords=["SCF=XQC"], **change), **failed("sp"))


def test_scheduler_misdiagnosed_as_scf():
    with pytest.raises(ValueError, match="diagnosis"):
        compile_job(repair("l502", add_route_keywords=["SCF=XQC"]), failure_tail="OUT_OF_MEMORY", **failed("sp"))


@pytest.mark.parametrize("code,step", [("file_io", 1), ("l301", 2)])
def test_isolated_gen_comment_patch(code, step):
    from qc_agent.gaussian import gen_basis_digest
    from qc_agent.job_compiler import job_prompt

    case = failed(*(["sp"] * step))
    comment = "! Gaussian94 basis\n  ! comment with several lines\n \n"
    basis = "He 0\nS 2 1.000\n  1.5D+00 0.345  ! inline comment\n  1.23 0.15\n****\n\n"
    prefix, suffix = case["original"].rsplit("/def2SVP", 1)
    deck = (prefix + "/Gen" + suffix).replace("Gaussian calculation", "! Gaussian94 basis")
    case["original"] = deck + comment + basis + "! preserve trailing input\n\n"
    ready = deck + basis + "! preserve trailing input\n\n"
    prompt = job_prompt("repair", **case)
    assert json.loads(prompt[-1]["content"])["original_steps"][step - 1]["isolated_gen_comment"]
    assert json.loads(prompt[-1]["content"])["gen_basis_header"] == "standalone_comment_paragraph_before_first_center"
    assert "remove_gen_comment" in prompt[0]["content"]
    patch = repair(code, step=step, remove_gen_comment=True)
    result = compile_job(patch, failure_tail="Error termination in l301.exe", **case)
    assert result == {"gjf": ready, "slurm": case["slurm"]}
    old, new = (parse_gjf(s)[step-1] for s in (case["original"], result["gjf"]))
    assert gen_basis_digest(old) is None
    assert gen_basis_digest(new) == gen_basis_digest(old, recover_header=True) is not None
    with pytest.raises(ValueError):
        compile_job(patch, original=ready, slurm=case["slurm"])


@pytest.mark.parametrize("basis,body", [
    ("def2SVP", "! comment\n\nHe 0\nS 1 1.0\n1.5 0.345\n****"),
    ("Gen", "! comment\n\nHe 0\nS 1 1.0\n1.5 0.345"),
    ("Gen", "! comment\nnot a comment\n\nHe 0\nS 1 1.0\n1.5 0.345\n****"),
    ("Gen", "! comment\n\n! another paragraph\n\nHe 0\nS 1 1.0\n1.5 0.345\n****"),
    ("Gen", "! comment\nHe 0\nS 1 1.0\n1.5 0.345\n****"),
])
def test_gen_comment_never_removes_active_cards(basis, body):
    case = failed("sp")
    case["original"] = case["original"].replace("def2SVP", basis) + body + "\n\n"
    with pytest.raises(ValueError):
        compile_job(repair("l301", remove_gen_comment=True), **case)


@pytest.mark.parametrize("gaussian,slurm,ok", [(14,16,True),(22,25,True),(7,8,False),(15,17,False),(1,2,False)])
def test_memory_margin_in_both_actions_and_linter(gaussian, slurm, ok):
    from qc_agent.job_schema import validate_job
    from qc_agent.tools import lint_gaussian
    job=build("sp")
    files=compile_job(job)
    gjf=files["gjf"].replace("%mem=6GB",f"%mem={gaussian}GB")
    script=files["slurm"].replace("--mem=8G",f"--mem={slurm}G")
    errors=lint_gaussian(gjf,script,allow_placeholder=True)["errors"]
    assert (not errors)==ok
    job["slurm"].update(gaussian_mem_gb=gaussian,slurm_mem_gb=slurm)
    patch=repair("oom",gaussian_mem_gb=gaussian,slurm_mem_gb=slurm)
    if ok:
        compile_job(job)
        validate_job(patch)
    else:
        with pytest.raises(ValueError):
            compile_job(job)
        with pytest.raises(ValueError):
            validate_job(patch)


def test_link1_not_a_step_count():
    chain=build("opt","stable","freq")
    req="三个 Link1 步骤，先优化，再做稳定性，最后算频率。后两步读上一步。"
    compile_job(chain,request=req)
    with pytest.raises(ValueError):
        compile_job(build("freq"),request=req)
    with pytest.raises(ValueError):
        compile_job(chain,request="只给我一步")


@pytest.mark.parametrize("invalid",["%oldchk","noymm"])
def test_exact_correction_once(invalid):
    from qc_agent.structured_retry import validated_decision
    from qc_agent.job_compiler import job_prompt
    request="两个 Link1 步骤，优化后算频率"
    messages=job_prompt(request,smiles="[He]")
    bad=build("opt","freq")
    bad["steps"][1]["extra_keywords"]=[invalid]
    with pytest.raises(ValueError) as err:
        compile_job(bad,request=request)
    prompts=[]
    def correction(messages):
        prompts.append(messages)
        return json.dumps(build("opt","freq"))
    raw=json.dumps(bad)
    decision,_=validated_decision(raw,messages,request,{},retry=correction)
    assert decision==build("opt","freq")
    assert len(prompts)==1 and prompts[0][:-2]==messages
    assert prompts[0][-2]==dict(role="assistant",content=raw)
    diagnostic=json.loads(prompts[0][-1]["content"])["validation_error"]
    assert diagnostic==str(err.value) and invalid in diagnostic
    attempts=[]
    with pytest.raises(ValueError):
        validated_decision(raw,messages,request,{},retry=lambda _:raw,attempts=attempts)
    assert len(attempts)==2 and all("error" in a for a in attempts)


@pytest.mark.parametrize("retry,valid", [(True,True),(False,False),(True,False)])
def test_local_cli_first_or_retry_only_then_delivery(monkeypatch,tmp_path,capsys,retry,valid):
    from types import SimpleNamespace
    case=failed("sp")
    gjf=tmp_path/"job.gjf"
    gjf.write_text(case["original"])
    gjf.with_suffix(".slurm").write_text(case["slurm"])
    log=tmp_path/"g.log"
    log.write_text("Out of memory")
    output,trace=tmp_path/"out",tmp_path/"trace.json"
    argv=["recipe_infer.py","请把 Slurm 调到 12GB","--model","fixture","--original-gjf",str(gjf),
          "--log",str(log),"--trace",str(trace),"--output",str(output)]
    if not retry:
        argv.append("--no-retry")
    monkeypatch.setattr(sys,"argv",argv)
    monkeypatch.setattr("qc_agent.mlx_backend.load_mlx",lambda *a,**kw:(SimpleNamespace(eval=lambda:None),None))
    calls=[]
    def predict(m,t,prompt,n,info):
        calls.append(prompt)
        info["raw"]=json.dumps(repair("oom",slurm_mem_gb=12)) if len(calls)==2 and valid else "{}"
        return info["raw"]
    monkeypatch.setattr(recipe_infer,"generate_one",predict)
    if valid:
        recipe_infer.main()
        obj=json.loads(capsys.readouterr().out)
        assert obj["status"]=="offline" and obj["attempts"]==2 and (output/"job.gjf").exists()
    else:
        with pytest.raises(SystemExit):
            recipe_infer.main()
        assert not output.exists()
    assert len(calls)==len(json.loads(trace.read_text())["attempts"])==1+int(retry)
