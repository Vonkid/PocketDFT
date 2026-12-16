#!/usr/bin/env python3
"""Render one JSON decision (MLX or supplied file) into a local, Slurm or PBS package."""

import re
import sys
from dataclasses import replace
import argparse
import json
import os
from pathlib import Path
from time import monotonic

def _last_orientation(log: Path):
    """Keep only the last orientation, even in a very large failed optimization log."""
    block, separators = [], 0
    with log.open(errors="replace") as stream:
        for line in stream:
            if line.strip().lower() in {"standard orientation:", "input orientation:"}:
                block, separators = [line], 0
            elif block and separators < 3:
                block.append(line)
                separators += line.strip().startswith("-----")
    return "".join(block)


def generate_one(model, tokenizer, messages, limit, trace):
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                        enable_thinking=False, return_dict=False)
    pieces, response, complete = [], None, False
    for response in stream_generate(model, tokenizer, ids, max_tokens=limit, sampler=make_sampler(temp=0)):
        pieces.append(response.text)
        if '}' in response.text:
            raw=''.join(pieces).strip()
            if raw.startswith('{') and raw.endswith('}'):
                try:
                    json.loads(raw)
                except ValueError:
                    continue
                complete=True
                break
    if response is None:
        raise ValueError("No model output")
    trace.update(raw="".join(pieces), generated_tokens=response.generation_tokens,
                 stop="json" if complete else response.finish_reason, prompt_tokens=response.prompt_tokens)
    return trace["raw"]


def local_paths(args):
    import hashlib
    root = Path(__file__).resolve().parent
    args.model = os.environ.get("QC_AGENT_MODEL_DIR", str(root/"models/Qwen3.5-4B"))
    adapter = root / "adapters/pocketdft-v0.2.0"
    legacy = root / "adapters/qc-workflow-agent-v0.1.1"
    if not adapter.exists() and legacy.is_dir():
        adapter = legacy
    args.adapter = Path(os.environ.get("QC_AGENT_ADAPTER_DIR", adapter))
    if not Path(args.model).is_dir() or not (args.adapter/"selection.json").is_file():
        raise ValueError("Set QC_AGENT_MODEL_DIR and QC_AGENT_ADAPTER_DIR to a local model and frozen adapter, "
                         "or compile without MLX using --decision-json examples/portable/absorption.json")
    manifest = json.loads((args.adapter/'selection.json').read_text())
    frozen = {
        "adapters.safetensors": "bb3d1fc8742b0f7dd826d625349b3dbc77b18fbfe4702e14e4178e4563863702",
        "adapter_config.json": "3b0d708650cceeb31fab158bdc677e66f3618779d33cdb87b1d24ea3a2681f24",
    }
    if any(manifest.get("files", {}).get(name) != digest for name, digest in frozen.items()):
        raise ValueError("Unexpected frozen adapter manifest")
    for filename in frozen:
        if hashlib.sha256((args.adapter/filename).read_bytes()).hexdigest() != manifest['files'][filename]:
            raise ValueError("Frozen adapter failed verification")


def main():
    if sys.argv[1:2]==["loop"]:
        from qc_agent.loop import main as loop
        return loop(sys.argv[2:])
    if sys.argv[1:2]==["parse"]:
        from qc_agent.results import main as parse
        return parse(sys.argv[2:])
    from qc_agent.delivery import submit_or_command
    from qc_agent.job_compiler import deliver_job, job_prompt
    from qc_agent.profile import ComputeProfile
    from qc_agent.structured_retry import validated_decision
    from qc_agent.recommend import suggestions, add_recommendations
    p = argparse.ArgumentParser(description=__doc__,epilog="See also ./pocketdft parse --help and ./pocketdft loop --help")
    p.add_argument("request", nargs="?")
    p.add_argument("--output", type=Path, help="New job folder, defaults to a unique local directory")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--local", action="store_true", help="Use the frozen local adapter")
    source.add_argument("--model")
    source.add_argument("--decision-json", type=Path, help="Read a JSON decision without loading MLX")
    p.add_argument("--adapter", type=Path)
    structure=p.add_mutually_exclusive_group()
    structure.add_argument("--smiles")
    structure.add_argument("--xyz", type=Path, help="Preserve a single supplied XYZ in angstrom without xTB")
    p.add_argument("--original-gjf", type=Path)
    p.add_argument("--original-slurm", type=Path)
    p.add_argument("--log", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--profile", type=Path, help="Trusted JSON profile. env_setup_cmds run as shell commands")
    p.add_argument("--engine",choices=("gaussian","orca"),default="gaussian")
    p.add_argument("--scheduler",choices=("local","slurm","pbs"))
    p.add_argument("--scratch-root", "--gauss-scrdir",type=Path)
    p.add_argument("--clean-scratch",action=argparse.BooleanOptionalAction,default=None)
    p.add_argument("--orca-multistep",choices=("compound","new_job"),default="compound")
    p.add_argument("--xtb", default="xtb")
    p.add_argument("--geometry-timeout", type=float, default=15.0)
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--trace", type=Path, help="Save the raw model decision and validation status")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--offline", dest="offline", action="store_true", default=True)
    mode.add_argument("--submit", dest="offline", action="store_false", help="Opt in to SSH submission")
    p.add_argument("--no-retry", action="store_true", help="Disable the single model correction")
    p.add_argument("--ssh-host", default=os.getenv("QC_AGENT_SSH_HOST", ""))
    p.add_argument("--remote-root", default=os.getenv("QC_AGENT_REMOTE_ROOT", ""))
    p.add_argument("--control-path", default=os.getenv("QC_AGENT_CONTROL_PATH"))
    args = p.parse_args()
    repair = args.original_gjf is not None
    if args.engine=="orca" and re.search(r"(?i)(?:\biop\s*\(|%oldchk|%chk\s*=|\b(?:iefpcm|pcm)\b|\bscf\s*=\s*\(?xqc)",args.request or "",re.ASCII):
        p.error("Gaussian-specific option requested. ORCA does not translate IOp, checkpoints, PCM/IEFPCM or SCF=XQC.")
    if args.engine=="orca" and (repair or args.checkpoint):
        p.error("ORCA supports fresh build_job only. Gaussian repairs and checkpoints are unsupported.")
    if not args.request and args.decision_json and not repair:
        args.request = ""
    elif not args.request:
        if not repair:
            p.error("A job request is required for generation")
        args.request = "请根据报错修复此作业，保持计算目的和无关设置不变。"
    if args.local and args.adapter:
        p.error("The local command uses the frozen adapter only")
    if not args.output:
        from uuid import uuid4
        args.output = Path("gauss-" + uuid4().hex[:10])
    if args.xyz and (repair or args.checkpoint):
        p.error("Use --xyz without a failed job or checkpoint")
    if repair and not args.original_slurm:
        sibling = args.original_gjf.with_suffix(".slurm")
        if not sibling.is_file():
            p.error("Missing matching .slurm file. Supply --original-slurm to preserve original resources.")
        args.original_slurm = sibling
    if (repair != bool(args.original_slurm) or repair != bool(args.log)
            or (repair and args.smiles) or (not repair and not (args.smiles or args.xyz or args.checkpoint))):
        p.error("Supply --xyz, --smiles and/or --checkpoint for builds, or --original-gjf, --original-slurm and --log for repairs")
    if args.decision_json and args.adapter:
        p.error("--adapter requires --model")
    if args.geometry_timeout <= 0:
        p.error("Positive --geometry-timeout required")
    if args.max_tokens <= 0:
        p.error("Positive --max-tokens required")
    if args.output.exists() or (args.trace and args.trace.exists()):
        p.error("Choose new package and trace paths")
    trace = dict(guard_version=3, schema="job-v1", max_tokens=args.max_tokens, temperature=0.0, model=args.model, adapter=str(args.adapter or ""))
    started = monotonic()
    try:
        from qc_agent.resource_locks import explicit_resources
        from qc_agent.supplied_geometry import xyz_atoms
        trace["explicit_resources"]=explicit_resources(args.request)
        geometry_xyz=args.xyz.read_bytes().decode() if args.xyz else None
        if geometry_xyz is not None:
            xyz_atoms(geometry_xyz)
        if args.local:
            local_paths(args)
            trace.update(model=args.model, adapter=str(args.adapter))
        original = args.original_gjf.read_bytes().decode() if repair else None
        slurm = args.original_slurm.read_text() if repair else None
        tail = None
        if repair:
            with args.log.open("rb") as stream:
                stream.seek(max(0, args.log.stat().st_size - 7000))
                tail = stream.read().decode(errors="replace")
        profile = ComputeProfile.load(args.profile)
        profile = replace(profile,scheduler=args.scheduler or profile.scheduler,
                          clean_scratch=profile.clean_scratch if args.clean_scratch is None else args.clean_scratch,
                          scratch_root=str(args.scratch_root.resolve()) if args.scratch_root else profile.scratch_root)
        if not args.offline and (profile.scheduler=="local" or not (args.ssh_host and args.remote_root)):
            raise ValueError("--submit requires slurm/pbs, --ssh-host and --remote-root")
        rec,locks={},{}
        if not (repair or args.checkpoint or args.decision_json):
            rec,locks=suggestions(args.request,args.smiles,geometry_xyz,args.engine,profile.scheduler)
        trace.update(engine=args.engine,scheduler=profile.scheduler,recommendations=rec)
        messages, retry = [], None
        if args.decision_json:
            trace.update(raw=args.decision_json.read_text(), source="decision-json")
        else:
            messages = job_prompt(add_recommendations(args.request,rec), smiles=args.smiles, geometry_xyz=geometry_xyz, original=original, slurm=slurm, tail=tail,
                                  has_checkpoint=bool(args.checkpoint))
            if args.adapter and (args.adapter/'adapter_config.json').exists() and 'quantization' in json.loads((args.adapter/'adapter_config.json').read_text()):
                from qc_agent.structured_mlx import load_structured
                model,tokenizer=load_structured(args.model,args.adapter)
            else:
                from qc_agent.mlx_backend import load_mlx
                model, tokenizer = load_mlx(args.model, adapter=args.adapter)
            model.eval()
            generate_one(model, tokenizer, messages, args.max_tokens, trace)
            if not args.no_retry:
                def retry(prompt):
                    return generate_one(model, tokenizer, prompt, args.max_tokens, trace)
        trace["attempts"] = []
        ctx = dict(smiles=args.smiles, geometry_xyz=geometry_xyz, original=original, slurm=slurm, failure_tail=tail or "")
        decision, ctx = validated_decision(
            trace["raw"], messages, args.request, ctx, retry=retry, profile=profile,
            attempts=trace["attempts"], recommendations=locks, orientation=(lambda: _last_orientation(args.log)) if repair else None)
        if args.engine=="orca":
            from qc_agent.orca import deliver_orca
            result = deliver_orca(decision,args.output,profile,smiles=args.smiles,geometry_xyz=geometry_xyz,
                                  xtb=args.xtb,geometry_timeout=args.geometry_timeout,request=args.request,
                                  multistep=args.orca_multistep)
        else:
            result = deliver_job(decision, args.output, profile, checkpoint=args.checkpoint, xtb=args.xtb,
                             geometry_timeout=args.geometry_timeout, request=args.request, **ctx)
        handoff = submit_or_command(args.output.absolute(), args.ssh_host, args.remote_root, offline=args.offline,
                                    control_path=args.control_path)
        trace.update(status="packaged", decision=decision, **result)
        print(json.dumps({"package": str(args.output), "attempts": len(trace["attempts"]), "engine":args.engine,"scheduler":profile.scheduler, "recommendations":rec, **result, **handoff}, ensure_ascii=False))
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        trace.update(status="failed", error=str(exc))
        p.exit(1, f"Gaussian recipe: {exc}\n")
    finally:
        if args.trace:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            trace["seconds"] = round(monotonic() - started, 3)
            with args.trace.open("x") as fp:
                fp.write(json.dumps(trace, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    os.umask(0o077)
    main()
