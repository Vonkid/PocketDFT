"""Render single-node launchers. Shell setup comes only from trusted profiles."""
from pathlib import Path
import shlex
import re
import subprocess

from .gaussian import parse_slurm, time_seconds
from .resource_locks import memory_literal

SCRIPT = {"slurm":"job.slurm", "local":"run.sh", "pbs":"job.pbs"}


def render(profile, scheduler, engine, allocation):
    cpu, ram = allocation["cpus"], allocation["mem_gb"]
    wall = allocation["time"]
    if not cpu or not ram or not time_seconds(wall or ""):
        raise ValueError("Incomplete job resources")
    lines = ["#!/bin/bash"]
    if scheduler == "slurm":
        lines.extend(["#SBATCH --job-name=chem", profile.headers(allocation.get("partition")).rstrip(),
                      "#SBATCH --nodes=1", "#SBATCH --ntasks=1", f"#SBATCH --cpus-per-task={cpu}",
                      f"#SBATCH --mem={memory_literal(ram,scheduler=True)}", f"#SBATCH --time={wall}",
                      "#SBATCH --output=slurm-%j.out", "#SBATCH --error=slurm-%j.err"])
        where = 'cd -- "${SLURM_SUBMIT_DIR:?}"'
    elif scheduler == "pbs":
        hours, rem = divmod(time_seconds(wall),3600)
        lines.append("#PBS -N chem")
        if profile.account:
            lines.append(f"#PBS -A {profile.account}")
        if profile.queue:
            lines.append(f"#PBS -q {profile.queue}")
        lines += [f"#PBS -l select=1:ncpus={cpu}:mem={int(ram*1024)}mb",
                  f"#PBS -l walltime={hours:02d}:{rem//60:02d}:{rem%60:02d}",
                  "#PBS -o pbs.out","#PBS -e pbs.err"]
        where = 'cd -- "${PBS_O_WORKDIR:?}"'
    elif scheduler == "local":
        where = 'cd -- "$(dirname -- "${BASH_SOURCE[0]}")"'
    else:
        raise ValueError("Unknown scheduler")

    lines.extend(["set -eo pipefail", "umask 077", where])
    if profile.module:
        lines.append(f"module load {profile.module}")
    lines.extend(profile.env_setup_cmds)
    lines.append("set -u")
    if engine == "orca":
        lines.append('exe=$(type -P orca) || { echo "ORCA missing from PATH" >&2; exit 127; }')
    root = shlex.quote(profile.scratch_root) if profile.scratch_root else '"${TMPDIR:-$PWD}"'
    lines.extend(["scratch_root="+root, 'mkdir -p -- "$scratch_root"',
                  'scratch=$(mktemp -d "$scratch_root/chem.XXXXXXXX")',
                  'readonly scratch', 'printf "Scratch: %s\\n" "$scratch" >&2'])
    if engine == "gaussian":
        lines.append('export GAUSS_SCRDIR="$scratch"')
        if profile.clean_scratch:
            lines.append("""trap 'rm -rf -- "$scratch"' EXIT""")
        lines.append("g16 < job.gjf > job.log 2> job.err")
        for chk in dict.fromkeys(allocation["formchk_inputs"]):
            lines.append(f"formchk {shlex.quote(chk)} {shlex.quote(chk[:-4]+'.fchk')} >> formchk.log 2>> job.err")
    elif engine == "orca":
        # ORCA creates intermediates in its working directory. Return all artifacts
        # before cleanup, and retain scratch if copying fails.
        lines += ['workdir="$PWD"', 'mkdir -- orca-files',
                  'exe="$(cd -- "$(dirname -- "$exe")" && pwd -P)/$(basename -- "$exe")"',
                  'cp -- job.inp "$scratch/"', 'cd -- "$scratch"', 'rc=0',
                  '"$exe" job.inp > "$workdir/job.log" 2> "$workdir/job.err" || rc=$?',
                  'cd -- "$workdir"', 'cp -R "$scratch/." orca-files/']
        if profile.clean_scratch:
            lines.append('rm -rf -- "$scratch"')
        lines.append('exit "$rc"')
    else:
        raise ValueError("Unknown engine")
    return "\n".join(x for x in lines if x)+"\n"


def write_launcher(folder: Path, profile, script, engine="gaussian"):
    target = folder / SCRIPT[profile.scheduler]
    text = render(profile, profile.scheduler, engine, parse_slurm(script))
    if engine == "gaussian":
        # Link 101 can read an integer as a freeze code. Keep the user's exact
        # deck and produce a separate, private execution stream when necessary.
        deck = (folder/"job.gjf").read_text()
        if re.search(r"(?m)^[ \t]*[a-zA-Z]{1,2}[ \t]+(?:\S+[ \t]+){0,2}[-+]?\d+(?=[ \t]|$)",deck):
            decimalize = r"""awk '
                NF==2 && $1 ~ /^[+-]?[0-9]+$/ && $2 ~ /^[0-9]+$/ { atoms=1; print; next }
                atoms && NF==4 && $1 ~ /^[A-Za-z][A-Za-z]?$/ {
                    for(i=2;i<=4;i++) if($i ~ /^[+-]?[0-9]+$/) $i=$i ".0"
                    print; next
                }
                { atoms=0; print }
            ' job.gjf > "$scratch/decimal.gjf"
g16 < "$scratch/decimal.gjf" """
            text = text.replace("\ng16 < job.gjf > job.log", "\n"+decimalize+"> job.log")
    result = subprocess.run(["bash","-n"], input=text, capture_output=True, text=True)
    if result.returncode:
        raise ValueError("Invalid Bash launcher: "+result.stderr)
    target.write_text(text)
    target.chmod(0o700)
