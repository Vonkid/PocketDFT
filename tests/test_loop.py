"""Offline acceptance, including the negative property that TD must never start."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from qc_agent import loop
from qc_agent.monitor import LocalRunner, Outcome
from qc_agent.results import parse_lines

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "examples/portable/water-loop.json"
XYZ = PLAN.with_name("water.xyz")
END = " Normal termination of Gaussian 16\n"
SCF = " Charge = 0 Multiplicity = 1\n SCF Done: E(RB3LYP) = -76.4 A.U.\n"
OPT = "#p B3LYP/6-31G(d) Opt Freq\n\n" + SCF + " Optimization completed.\n"
FREQ = " Frequencies -- 1700.0 3700.0 3800.0\n"
GOOD = OPT + FREQ + END
BAD = GOOD.replace("1700.0", "-242.0")
TD = "#p TD=(NStates=3)\n\n" + (ROOT / "tests/fixtures/gaussian/water-td.txt").read_text()
ERROR = OPT + " Convergence failure\n Error termination via Lnk1e in l502.exe\n"


def parse(text):
    return parse_lines(text.splitlines())


def codes(summary):
    return {f["code"] for f in summary["physics_gate"]["findings"]}


@pytest.mark.parametrize("first,reason", [(BAD, "imaginary_frequency"), (ERROR, "termination"),
                                           (OPT + FREQ, "termination"), (OPT + END, "missing_frequency")])
def test_late_normal_never_masks_anomaly(first, reason):
    r = parse(first + "--Link1--\n" + TD)
    assert r["status"] != "normal" and r["overall_status"] == "FAIL"
    assert reason in codes(r) and not r["physics_gate"]["allow_next"]
    assert len(r["steps"]) == 2 and len(r["steps"][1]["excited_states"]) == 3
    if first == BAD:
        assert r["imaginary_frequencies_cm1"] == [-242] and r["warnings"]
    if first == ERROR:
        assert r["error_code"] == "l502"


def test_internal_freq_and_transition_state():
    joined = OPT + END + "Link1: Proceeding to internal job step number 2.\n"
    joined += "#P Geom=AllCheck SCRF=Check Freq\n\n" + SCF + FREQ + END
    assert parse(joined + TD)["overall_status"] == "PASS"
    ts = joined.replace("Opt Freq", "Opt=(TS,CalcFC) Freq").replace("1700.", "-242.")
    assert "imaginary_frequency" not in codes(parse(ts))
    assert "ts_modes" in codes(parse(ts.replace("3700.", "-3700.")))


@pytest.mark.parametrize("change,reason", [
    (("Charge =  0", "Charge =  1"), "charge"),
    (("Multiplicity = 1", "Multiplicity = 2"), "multiplicity"),
    (("TD=", "SCRF=(SMD,Solvent=Water) TD="), "solvent"),
    (("TD=(NStates=3)", "TDA=(NStates=5)"), "state_coverage"),
    (("State   2:", "State   4:"), "state_coverage"),
])
def test_link_consistency(change, reason):
    r = parse(GOOD + TD.replace(*change))
    assert r["overall_status"] == "FAIL" and reason in codes(r)


@pytest.mark.parametrize("s2,status", [("0.85", "PASS"), ("0.851", "WARN"), ("1.233", "WARN")])
def test_spin(s2,status):
    data = SCF.replace("Multiplicity = 1", "Multiplicity = 2")
    r = parse(data + f" S**2 before annihilation {s2}, after 0.7500\n" + END)
    assert r["overall_status"] == status
    assert r["s2_delta"] == pytest.approx(float(s2) - .75)
    assert r["physics_gate"]["allow_next"] == (status == "PASS")


def test_unstable_and_invalid_frequency_block():
    assert "unstable" in codes(parse(SCF + " The wavefunction has an internal instability.\n" + END))
    assert "invalid_frequency" in codes(parse(GOOD.replace("1700.0", "******")))


def patch(n=512):
    return dict(action="repair_job", diagnosis="l502",
                patch=dict(step=1, add_route_keywords=[f"SCF=(XQC,MaxCycle={n})"],
                           remove_route_keywords=[] if n == 512 else ["scf"],
                           use_last_geom_or_chk="original"))


def args(tmp, *extra):
    return loop.parser().parse_args(["--decision-json",str(PLAN),"--xyz",str(XYZ),
                                     "--output",str(tmp / "out"),*map(str,extra)])


def logs(tmp,*texts):
    files = []
    for i,text in enumerate(texts):
        path = tmp / f"log-{i}.txt"
        path.write_text(text)
        files.append(path)
    return files


@pytest.mark.parametrize("text", [BAD, OPT + END, GOOD.replace("0 Multiplicity", "1 Multiplicity"),
                                  GOOD.replace("-76.4", "bad"), GOOD.replace("Optimization completed.", ""),
                                  GOOD.replace(END, " The wavefunction is unstable.\n" + END)])
def test_gate_stops_before_td(tmp_path,text):
    conf = args(tmp_path, "--replay", *logs(tmp_path,text,TD))
    result = loop.run(conf, proposer=lambda *_: pytest.fail("Unexpected model invocation"))
    assert result["status"] == "FAIL" and result["manual_review"]
    assert not (conf.output / "step-02").exists()
    assert result["repair_calls"] == 0 and len(result["attempts"]) == 1


def test_retry_success_archives_failure_and_gates_td(tmp_path,monkeypatch):
    calls = []
    def fake_model(*inputs):
        calls.append(inputs)
        return patch()
    monkeypatch.setattr(loop,"model_patch",fake_model)
    conf = args(tmp_path, "--replay", *logs(tmp_path,ERROR,GOOD,TD), "--model-replay")
    r = loop.run(conf)
    assert r["status"] == "PASS", r
    assert r["completed_steps"] == 2 and len(calls) == 1
    assert [a["step"] for a in r["attempts"]] == [1,1,2]
    assert "l502.exe" in calls[0][2] and "step-1.chk" in calls[0][0]
    archived = conf.output / "step-01/attempt-00"
    assert (archived / "job.log").read_text() == ERROR
    assert (archived / "repair.json").is_file()
    assert "XQC" in (archived.parent / "attempt-01/job.gjf").read_text()


def test_exhausted_is_terminal(tmp_path):
    conf = args(tmp_path,"--replay",*logs(tmp_path,ERROR,ERROR,ERROR,TD))
    proposals = iter([patch(),patch(768)])
    result = loop.run(conf,proposer=lambda *_:next(proposals))
    assert result["repair_calls"] == 2 and "retry limit" in result["reason"]
    assert result["status"] == "FAIL" and result["manual_review"]
    assert len(result["attempts"]) == 3 and not (conf.output / "step-02").exists()
    assert loop.read(conf.output / "report.json") == result


@pytest.mark.parametrize("field,value", [("cpus",64),("add_route_keywords",["SCF=Loose"]),
                                         ("add_route_keywords",["Opt=TS"]),("step",2)])
def test_unsafe_patch_aborts(tmp_path,field,value):
    p = patch()
    p["patch"][field] = value
    conf = args(tmp_path,"--replay",*logs(tmp_path,ERROR,GOOD,TD))
    r = loop.run(conf,proposer=lambda *_:p)
    assert r["status"] == "FAIL" and len(r["attempts"]) == 1
    assert not (conf.output / "step-02").exists()


def test_dry_run_and_offline(tmp_path,monkeypatch):
    monkeypatch.setattr(loop,"model_patch",lambda *_:pytest.fail("offline model call"))
    monkeypatch.setattr(LocalRunner,"run",lambda *_:pytest.fail("offline execution"))
    assert loop.run(args(tmp_path,"--dry-run"))["status"] == "PLANNED"
    replay = args(tmp_path/"offline","--replay",*logs(tmp_path,ERROR))
    assert loop.run(replay)["status"] == "FAIL"
    p = tmp_path / "recorded.json"
    loop.save(p,patch())
    replay = args(tmp_path/"recorded","--replay",*logs(tmp_path,ERROR,GOOD,TD),"--repair-json",p)
    assert loop.run(replay)["status"] == "PASS"


@pytest.mark.parametrize("exit_code,checkpoint", [(0,False),(1,True),(0,True)])
def test_runner_checks_exit_and_checkpoint(tmp_path,exit_code,checkpoint):
    class Fake:
        def run(self,folder,timeout):
            assert "--Link1--" not in (folder/"job.gjf").read_text()
            if "step-01" in str(folder):
                (folder/"job.log").write_text(GOOD)
                if checkpoint:
                    (folder/"step-1.chk").write_bytes(b"accepted")
            else:
                assert (folder/"seed.chk").read_bytes() == b"accepted"
                (folder/"job.log").write_text(TD)
            return Outcome(exit_code)
    conf = args(tmp_path)
    result = loop.run(conf,runner=Fake())
    assert (result["status"]=="PASS") == (checkpoint and not exit_code)
    assert (conf.output/"step-02").exists() == (checkpoint and not exit_code)


def test_monitor_timeout(tmp_path):
    (tmp_path/"run.sh").write_text("sleep 10\n")
    out = LocalRunner(.02).run(tmp_path,.08)
    assert out.signal == "time limit" and out.returncode != 0


def test_orca_convergence_evidence_and_roots(tmp_path):
    common = "Total Charge Charge .... 0\nMultiplicity Mult .... 1\nFINAL SINGLE POINT ENERGY -76.444\n"
    first = common + "THE OPTIMIZATION HAS CONVERGED\n0: 0.00 cm**-1\n6: 1500.0 cm**-1\n"
    second = common + "".join(f"STATE {i}: E= 0.2 au {i}.0 eV\n" for i in range(1,4))
    end = "****ORCA TERMINATED NORMALLY****\n"
    conf = args(tmp_path,"--engine","orca","--replay",*logs(tmp_path, first+end,second+end))
    assert loop.run(conf)["status"] == "PASS"
    bad = args(tmp_path/"bad","--engine","orca","--replay",*logs(tmp_path,common+end,second+end))
    assert loop.run(bad)["status"] == "FAIL"
    assert not (bad.output/"step-02").exists()


@pytest.mark.parametrize("exe",["pocketdft","qc-agent","gauss-m3"])
def test_cli_compatibility(tmp_path,exe):
    path, = logs(tmp_path,BAD+TD)
    env=dict(os.environ,QC_AGENT_PYTHON=sys.executable)
    p=subprocess.run([str(ROOT/exe),"parse",str(path)],env=env,text=True,capture_output=True,check=True)
    assert "Overall  FAIL" in p.stdout
    assert loop.read(tmp_path/"summary.json")["overall_status"] == "FAIL"
    cmd = [str(ROOT/exe),"loop","--decision-json",str(PLAN),"--xyz",str(XYZ),
           "--output",str(tmp_path/"archive"),"--replay",str(path)]
    p=subprocess.run(cmd,env=env,text=True,capture_output=True)
    assert p.returncode == 2 and json.loads(p.stdout)["manual_review"]


def test_real_style_stability_and_open_shell_block(tmp_path):
    plan = loop.read(PLAN)
    plan["multiplicity"] = 2
    loop.save(tmp_path / "radical.json", plan)
    (tmp_path / "radical.xyz").write_text("2\nOH\nO 0 0 0\nH 0 0 0.98\n")
    contaminated = GOOD.replace("Multiplicity = 1", "Multiplicity = 2").replace(
        END, " S**2 before annihilation 1.233, after 0.750\n" + END)
    conf = args(tmp_path, "--replay", *logs(tmp_path, contaminated, TD))
    conf.xyz = tmp_path / "radical.xyz"
    conf.decision_json = tmp_path / "radical.json"
    report = loop.run(conf)
    assert report["status"] == "FAIL" and not (conf.output / "step-02").exists()
    assert report["attempts"][0]["physics_gate"]["status"] == "WARN"


def test_solvent_inheritance_and_conflicting_models():
    first = GOOD.replace("Opt Freq", "SCRF=(SMD,Solvent=Water) Opt Freq")
    assert parse(first + TD.replace("TD=", "SCRF=Check TD="))["overall_status"] == "PASS"
    result = parse(first + TD.replace("TD=", "SCRF=(CPCM,Solvent=water) TD="))
    assert "solvent_model" in codes(result)


def test_no_live_execution_for_cluster_profile(tmp_path):
    loop.save(tmp_path/"cluster.json", {"scheduler":"slurm"})
    assert "local profile" in loop.run(args(tmp_path,"--profile",tmp_path/"cluster.json"))["reason"]


def test_failed_step_two_repair_stays_in_step_two(tmp_path):
    broken_td = "#p TD=(NStates=3)\n\n" + SCF + "Error termination in l502.exe\n"
    conf = args(tmp_path, "--replay", *logs(tmp_path, GOOD, broken_td, TD))
    report = loop.run(conf, proposer=lambda *_: patch())
    assert report["status"] == "PASS", report
    assert [a["step"] for a in report["attempts"]] == [1,2,2]
    assert "%oldchk=seed.chk" in (conf.output/"step-02/attempt-01/job.gjf").read_text()


def test_monitor_stderr_overrides_clean_log(tmp_path):
    (tmp_path/"run.sh").write_text("echo 'Normal termination' > job.log\necho 'Out of memory' > job.err\n")
    outcome = LocalRunner(.02).run(tmp_path, 2)
    assert outcome.signal == "Out of memory"


def test_dry_run_cannot_overwrite_an_existing_report(tmp_path):
    conf = args(tmp_path, "--dry-run")
    loop.run(conf)
    with pytest.raises(FileExistsError):
        loop.run(conf)
