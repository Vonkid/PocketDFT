"""Execute one gated stage at a time. Never run a combined Link1 deck."""
import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import re
import shutil
from types import SimpleNamespace

from .gaussian import time_seconds, options
from .job_compiler import compile_job, deliver_job, job_prompt
from .job_schema import validate_job
from .monitor import LocalRunner, Outcome, Runner
from .orca import deliver_orca, render_orca
from .orca_results import parse_orca
from .physics import route_info
from .profile import ComputeProfile
from .results import parse_log
from .supplied_geometry import xyz_atoms


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def expectations(job, step):
    keywords = " ".join(step["extra_keywords"])
    info = route_info(keywords)
    op = step["job_type"]
    info.update(charge=job["charge"], multiplicity=job["multiplicity"],
                solvent=(step["solvent"] or "gas").lower(), stable=op == "stable",
                solvent_model=(step["solvent_model"] or "").lower() or None,
                opt=op in ("opt", "opt_freq"), freq=op in ("freq", "opt_freq"),
                td=info["td"] or op in ("td", "tda"))
    if op == "guess":
        raise ValueError("Guess-only steps have no energy gate")
    if info["td"] and not info["nstates"]:
        raise ValueError("Specify TD/TDA NStates explicitly for gated execution")
    return info


def model_patch(original, script, tail, request, checkpoint):
    """Import MLX only after a repairable failure, using the local frozen adapter."""
    from recipe_infer import generate_one, local_paths
    from .structured_mlx import load_structured
    from .recipe import parse_decision
    args = SimpleNamespace()
    local_paths(args)
    model, tokenizer = load_structured(args.model, args.adapter)
    messages = job_prompt(request, original=original, slurm=script, tail=tail, has_checkpoint=checkpoint)
    return parse_decision(generate_one(model, tokenizer, messages, 768, {}))


def repair(folder, new, profile, failure, propose, replay):
    from recipe_infer import _last_orientation
    original = (folder / "job.gjf").read_text()
    script = (folder / "allocation.slurm").read_text()
    log = folder / "job.log"
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 7000))
        tail = stream.read().decode(errors="replace")
    request = "请根据报错修复此作业，保持计算目的、资源和无关设置不变。"
    chk = folder / "step-1.chk"
    proposal = validate_job(propose(original, script, tail, request, chk.is_file() and chk.stat().st_size > 0))
    save(folder / "repair.json", proposal)
    if proposal["action"] != "repair_job":
        raise ValueError("Expected a repair_job")
    patch = proposal["patch"]
    allowed = {"step", "add_route_keywords", "remove_route_keywords", "use_last_geom_or_chk"}
    if patch.keys() - allowed or patch["step"] != 1:
        raise ValueError("Automatic repairs cannot change resources, charge, spin or postprocessing")
    if proposal["diagnosis"] not in failure:
        raise ValueError("Repair diagnosis contradicts the observed failure")
    allowed_keys = {
        "l502": {"scf"}, "scf_failure": {"scf"}, "l103": {"opt"},
        "l9999": {"opt"}, "l716": {"force"},
    }[proposal["diagnosis"]]
    changed = patch["add_route_keywords"] + patch["remove_route_keywords"]
    if any(options(k.lower())[0] not in allowed_keys for k in changed):
        raise ValueError("Patch exceeds numerical repair scope")
    safe = r"(?:xqc|qc|yqc|tight|verytight|cartesian|calcfc|calcall|nostep|novaracc|fermi|damp|(?:maxcycles?|maxstep)=[1-9][0-9]{0,3})"
    if any(not re.fullmatch(safe, value) for k in patch["add_route_keywords"]
           for value in options(k.lower())[1]):
        raise ValueError("Unsafe change of optimization target or convergence policy")
    mode = patch["use_last_geom_or_chk"]
    seed = chk if mode == "checkpoint" else folder / "seed.chk"
    if mode == "last_geometry":
        tail = _last_orientation(log) + "\n" + tail
    context = dict(original=original, slurm=script, request=request, failure_tail=tail)
    if replay:
        payload = compile_job(proposal, profile, **context)
        new.mkdir()
        (new / "job.gjf").write_text(payload["gjf"])
    else:
        deliver_job(proposal, new, profile, **context, checkpoint=seed if seed.is_file() else None)
    shutil.copyfile(folder / "allocation.slurm", new / "allocation.slurm")


def repairable(summary):
    # Physical anomalies need scientific review. Never ask a model to overrule them.
    if any(f["code"] in {"imaginary_frequency", "unstable", "spin_contamination", "ts_modes",
                          "charge", "multiplicity", "solvent", "solvent_model", "invalid_frequency", "unknown_solvent"}
           for f in summary["physics_gate"]["findings"]):
        return set()
    for finding in summary["physics_gate"]["findings"]:
        if finding["code"].startswith("expected_"):
            name = finding["code"].removeprefix("expected_")
            if summary.get(name) is not None:
                return set()
    error = summary["error_code"]
    if any(row["status"] == "normal" for row in summary["steps"][1:]):
        return set()
    if error in ("SCF", "l502"):
        return {"l502", "scf_failure"}
    return {error} if error in ("l103", "l9999", "l716") else set()


def stage(job, step, index, engine):
    current = dict(job, steps=[dict(step, chk_mode="new")])
    if index > 1 and engine == "gaussian":
        current.update(charge=None, multiplicity=None)
        current["steps"][0]["chk_mode"] = "checkpoint"
    return current


def run(args, *, runner: Runner | None = None, proposer=None):
    root = args.output
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    replay = args.replay is not None
    report = dict(status="RUNNING", mode="replay" if replay else "dry-run" if args.dry_run else "local",
                  engine=args.engine, attempts=[], completed_steps=0, repair_calls=0, manual_review=False)

    def record():
        save(root / "report.json", report)

    record()
    try:
        job = validate_job(read(args.decision_json))
        if job["action"] != "build_job" or job["steps"][0]["chk_mode"] != "new":
            raise ValueError("Loop requires build_job with an explicit starting structure")
        report["planned_steps"] = len(job["steps"])
        save(root / "plan.json", job)
        profile = ComputeProfile.load(args.profile)
        if args.profile and profile.scheduler != "local":
            raise ValueError("Loop requires an explicit local profile. Remote execution is unsupported")
        profile = replace(profile, scheduler="local", clean_scratch=True)
        xyz = args.xyz.read_text() if args.xyz else None
        compile_job(job, profile, geometry_xyz=xyz, smiles=args.smiles)
        if args.engine == "orca":
            render_orca(job, None)
        checks = [expectations(job, step) for step in job["steps"]]
        if any(item["solvent"] != checks[0]["solvent"] or step["solvent_model"] != job["steps"][0]["solvent_model"]
               for item, step in zip(checks, job["steps"])):
            raise ValueError("Solvent or model change requires manual review")
        if args.dry_run and not replay:
            report.update(status="PLANNED", checks=checks)
            return report
        if args.smiles:
            if replay:
                raise ValueError("Replay needs an XYZ to avoid invoking xTB")
            from .delivery import coordinates
            body, _ = coordinates(args.smiles, job["charge"], job["multiplicity"], args.xtb, args.geometry_timeout)
            xyz = f"{len(body.strip().splitlines())}\nSMILES\n{body}"
        timeout = time_seconds(job["slurm"]["slurm_time"])
        if args.timeout:
            timeout = min(timeout, args.timeout)
        logs = iter(args.replay or [])
        patches = iter(args.repair_json or [])
        runner = runner or LocalRunner(args.poll)
        seed = None
        for i, (step, expected) in enumerate(zip(job["steps"], checks), 1):
            report["current_step"] = i
            record()
            current = stage(job, step, i, args.engine)
            folder = root / f"step-{i:02d}" / "attempt-00"
            if replay:
                folder.mkdir(parents=True)
                if args.engine == "gaussian":
                    payload = compile_job(current, profile, geometry_xyz=xyz if i == 1 else None)
                    deck = payload["gjf"].replace("@CARTESIAN@", "\n".join(xyz.splitlines()[2:]))
                    (folder / "job.gjf").write_text(deck)
            elif args.engine == "gaussian":
                deliver_job(current, folder, profile, geometry_xyz=xyz if i == 1 else None, checkpoint=seed)
            else:
                deliver_orca(current, folder, profile, geometry_xyz=xyz)
            if args.engine == "gaussian":
                allocation = compile_job(current, profile, geometry_xyz=xyz if i == 1 else None)["slurm"]
                (folder / "allocation.slurm").write_text(allocation)
            for attempt in range(args.retries + 1):
                entry = dict(step=i, attempt=attempt, folder=str(folder.relative_to(root)), status="RUNNING")
                report["attempts"].append(entry)
                record()
                log = folder / "job.log"
                if replay:
                    source = next(logs, None)
                    if not source:
                        raise ValueError("Replay ended before the next required attempt")
                    shutil.copyfile(source, log)
                    outcome = Outcome(0)
                else:
                    outcome = runner.run(folder, timeout)
                entry["process"] = asdict(outcome)
                if not log.is_file():
                    raise ValueError(f"No engine output (exit {outcome.returncode}). Inspect launcher.txt")
                summary = (parse_log(log, expected=expected, transition_state=expected["ts"])
                           if args.engine == "gaussian" else parse_orca(log, expected))
                save(folder / "summary.json", summary)
                entry.update(physics_gate=summary["physics_gate"], error_code=summary["error_code"])
                if summary["physics_gate"]["allow_next"] and outcome.returncode == 0 and not outcome.signal:
                    if not replay and i < len(checks):
                        if args.engine == "gaussian":
                            seed = folder / "step-1.chk"
                            if not seed.is_file() or not seed.stat().st_size:
                                raise ValueError("Missing checkpoint for next stage")
                        elif expected["opt"]:
                            updated = (folder / "orca-files/job.xyz").read_text()
                            if [a[0] for a in xyz_atoms(updated)] != [a[0] for a in xyz_atoms(xyz)]:
                                raise ValueError("ORCA optimized atom order changed")
                            xyz = updated
                    entry["status"] = "PASS"
                    report["completed_steps"] = i
                    break
                entry["status"] = "BLOCKED"
                record()
                failure = repairable(summary) if args.engine == "gaussian" else set()
                if not failure or outcome.signal == "time limit":
                    raise ValueError("No safe automatic repair. Inspect process diagnostics and physics_gate")
                if attempt >= args.retries:
                    raise ValueError("Step retry limit reached")
                if proposer is None and replay and not args.model_replay:
                    patch = next(patches, None)
                    if patch is None:
                        raise ValueError("No replay patch. Offline replay does not invoke MLX")
                    propose = lambda *_: read(patch)
                else:
                    propose = proposer or model_patch
                new = folder.parent / f"attempt-{attempt + 1:02d}"
                report["repair_calls"] += 1
                entry["repair_source"] = ("injected" if proposer else
                                          "fixture" if replay and args.repair_json else "local-model")
                record()
                repair(folder, new, profile, failure, propose, replay)
                folder = new
                entry["status"] = "RETRIED"
            else:
                raise RuntimeError("No accepted attempt")
        if next(logs, None) is not None or next(patches, None) is not None:
            raise ValueError("Unexpected unused logs or patches in replay")
        report["status"] = "PASS"
    except (Exception, KeyboardInterrupt) as exc:
        if report["attempts"] and report["attempts"][-1]["status"] == "RUNNING":
            report["attempts"][-1]["status"] = "BLOCKED"
        report.update(status="FAIL", manual_review=True, reason=f"{type(exc).__name__}: {exc}")
    finally:
        record()
    return report


def positive(value):
    n = float(value)
    if not math.isfinite(n) or n <= 0:
        raise argparse.ArgumentTypeError("Expected a positive finite number")
    return n


def parser():
    p = argparse.ArgumentParser(prog="pocketdft loop", description=__doc__)
    p.add_argument("--decision-json", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--profile", type=Path)
    p.add_argument("--engine", choices=["gaussian", "orca"], default="gaussian")
    p.add_argument("--scheduler", choices=["local"], default="local")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--xyz", type=Path)
    group.add_argument("--smiles")
    p.add_argument("--xtb", default="xtb")
    p.add_argument("--geometry-timeout", type=positive, default=15)
    p.add_argument("--poll", type=positive, default=2)
    p.add_argument("--timeout", type=positive, help="Per-attempt seconds, capped by the plan walltime")
    p.add_argument("--retries", type=int, choices=range(4), default=2)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--replay", type=Path, nargs="+", help="One log per attempt, in execution order")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--repair-json", type=Path, nargs="+", help="Replay-only recorded repair decisions")
    group.add_argument("--model-replay", action="store_true", help="Explicitly enable MLX for replay repairs")
    return p


def main(argv):
    p = parser()
    args = p.parse_args(argv)
    if (args.repair_json or args.model_replay) and not args.replay or args.model_replay and args.dry_run:
        p.error("Repair fixtures and --model-replay require replay. Dry runs never load MLX.")
    try:
        report = run(args)
    except OSError as exc:
        p.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["status"] == "FAIL":
        raise SystemExit(2)
