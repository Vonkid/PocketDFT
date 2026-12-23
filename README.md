# PocketDFT

![pocketdft demo](docs/demo.svg)

**A Local 4B Physics-Gated Closed-Loop DFT Agent for Gaussian & ORCA**

A local 4B model turns English or Chinese requests into [structured JSON](schemas/job-v1.schema.json). A deterministic Python compiler builds Gaussian or ORCA jobs for a workstation, Slurm or PBS. The `parse` command summarizes Gaussian results.

[中文说明](#中文说明) · [v0.2.0 adapter](#download-the-frozen-adapter) · [Gated execution](#run-a-gated-workflow) · [Validation](docs/acceptance-v0.2.0.md) · [Configuration](#running-jobs) · [Citation](#how-to-cite) · [License](LICENSE)

> **[No Claude](CLAUDE.md)** · Please do not give Claude or Claude Code access to this repository or submit its contents to Anthropic services.

**Source-available license.** Noncommercial use is free. Public academic outputs must cite this project. Commercial use requires prior written permission. [Scope and earlier releases](#license-and-commercial-permission)

**Package generation is offline by default.** Creating a package writes files and prints a command. The separate `loop` command **runs local calculations** unless you select `--dry-run` or `--replay`. Check the structure, route, spin, resource budget and script before running it. No scheduler account, partition or host is built in.

## Three-minute quick start

PocketDFT was previously called QC Workflow Agent. The commands `./qc-agent` and `./gauss-m3` still work. Start in the cloned repository with Bash and Python 3.11 or newer. The first two examples work without model weights, a chemistry engine or a cluster account.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

./pocketdft --decision-json examples/portable/absorption.json \
  --xyz examples/portable/water.xyz --scheduler local --clean-scratch --output jobs/water

./pocketdft --decision-json examples/portable/absorption.json \
  --xyz examples/portable/water.xyz --engine orca --scheduler pbs --output jobs/water-orca
```

Inspect `jobs/water/job.gjf` and `jobs/water/run.sh`. The second command creates `jobs/water-orca/job.inp` and `job.pbs`. Use a fresh output directory for each job.

### Read results with Python alone

```bash
./pocketdft parse tests/fixtures/gaussian/water-td.txt --output summary.json
```

The sample contains only numerical lines from a water calculation. The first excitation is 8.0262 eV at 154.47 nm with oscillator strength 0.0144. To run the Gaussian job on a configured workstation and inspect the actual results, use the following commands.

```bash
./jobs/water/run.sh
./pocketdft parse jobs/water/job.log
```

The parser writes `summary.json` beside the log unless you specify `--output`. Repeated runs replace that summary. It reports termination, electronic energies, frontier orbitals by spin channel, gaps, excited states, signed transition amplitudes, imaginary frequencies and possible spin contamination. Read `overall_status` and `physics_gate.findings` for the whole file. The values of `warnings`, `imaginary_count` and `imaginary_frequencies_cm1` include earlier segments. Energies, frontier orbitals and transitions at the top level describe the final segment. The ordered `steps` array retains every segment, including internal Gaussian jobs. A successful parse can report a failed calculation. Missing frequency data cannot establish a minimum. An orbital gap alone cannot establish a solution color.

## Run a gated workflow

Start with the [two-stage water plan](examples/portable/water-loop.json). One stage requests ground-state optimization and frequencies. The other requests three vertical excitations from the accepted checkpoint. The plan uses the unchanged `job-v1` schema. Inspect it before execution. A package launched as a single Link1 job has no between-stage controller.

```bash
# Validate the plan without launching an engine or loading a model.
./pocketdft loop --decision-json examples/portable/water-loop.json \
  --xyz examples/portable/water.xyz --dry-run --output jobs/preflight

# Execute on a workstation with Gaussian 16 on PATH.
./pocketdft loop --decision-json examples/portable/water-loop.json \
  --xyz examples/portable/water.xyz --retries 2 --output jobs/gated

# Replay the two successful logs offline. Supply one log per attempt.
./pocketdft loop --decision-json examples/portable/water-loop.json \
  --xyz examples/portable/water.xyz --output jobs/replay \
  --replay jobs/gated/step-01/attempt-00/job.log jobs/gated/step-02/attempt-00/job.log
```

Every run needs a new output directory. Read `report.json` there. Each `step-XX/attempt-YY/` keeps its own input, log and `summary.json`. Local attempts also retain launcher diagnostics and engine artifacts. Keep these files private. Gaussian may internally split an Opt Freq stage into two log segments.

| Signal | Action |
| --- | --- |
| `PASS` plus a clean exit and required handoff files | Start the next stage. |
| Negative frequency for a minimum, unstable wavefunction, missing required frequencies, conflicting charge, spin, solvent or requested state count | Stop for review. Explicit transition-state tasks expect exactly one imaginary mode. Use `parse --transition-state` on a TS log lacking a route. Inspect the mode itself. |
| Spin-squared deviation above 0.1 or another `WARN` | Stop for review. Open-shell runs need spin evidence in the loop. |
| Gaussian SCF failure or recognized links 502, 103, 9999 or 716 | Ask the verified local adapter for one numerical repair per retry. Recompile against the failed deck, preserving the scientific task and resource limits. |
| Missing model, unsafe patch, unsupported error, timeout or exhausted retries | Stop with exit code 2 and `manual_review: true`. Inspect the last attempt. |

Monitoring and physics checks use no model tokens. Set `--poll` in seconds (default 2). The plan walltime limits each execution, and `--timeout` can shorten it. The retry limit is per stage, default 2, maximum 3. Use `--retries 0` to disable automatic repairs. Offline replay uses XYZ and optionally `--repair-json patch1.json patch2.json` in retry order. Only explicit `--model-replay` enables local MLX for replay. For real runs, `--smiles` can replace `--xyz` with RDKit and xTB installed.

Use `--engine orca` for supported ORCA 6 plans. The controller reads a limited set of ORCA energy, optimization, frequency, spin and excitation markers. Optimizations pass the resulting XYZ forward. Unrecognized evidence and ORCA failures require manual review. The model only repairs Gaussian. The standalone `parse` command reads Gaussian logs. The loop currently supports local execution and replay. The [runner interface](qc_agent/monitor.py) reserves remote polling for future adapters. Slurm/PBS packaging remains available separately.

`PASS` means the configured checks passed. It does not guarantee the intended electronic state, a correct mode assignment, or the accuracy of a method for a molecule. A standalone log can only be checked against evidence present in that log. The loop additionally checks the requested plan.

## Download the frozen adapter

The v0.2.0 package includes the [project license](LICENSE), citation metadata and a notice of prior rights. It contains the same frozen weights as v0.1.0. The [prior Apache-2.0 grant](#license-and-commercial-permission) still covers those weights.

The natural-language path was tested on Apple Silicon with MLX. The compiler and log reader also work independently of MLX. The optional download below needs network access, GitHub CLI, Hugging Face CLI, `unzip` and `shasum`. Run it from a Git clone whose origin is this repository.

```bash
python -m pip install -r requirements-mlx.txt
hf download Qwen/Qwen3.5-4B --local-dir models/Qwen3.5-4B

(
  set -eu
  mkdir -p adapters/v0.2.0
  gh release download v0.2.0 --dir adapters/v0.2.0 \
    --pattern 'pocketdft-qwen3.5-4b-mlx-lora-v0.2.0.zip' --pattern 'SHA256SUMS.txt'
  cd adapters/v0.2.0
  shasum -a 256 -c SHA256SUMS.txt
  unzip -q pocketdft-qwen3.5-4b-mlx-lora-v0.2.0.zip -d ..
)
```

| Artifact | SHA-256 |
| --- | --- |
| Release ZIP | `0c5ec30457f82af27c8e88f2490258d52c32447eaec20c2e501064c2f1d9e9ad` |
| adapters.safetensors | `bb3d1fc8742b0f7dd826d625349b3dbc77b18fbfe4702e14e4178e4563863702` |
| adapter_config.json | `3b0d708650cceeb31fab158bdc677e66f3618779d33cdb87b1d24ea3a2681f24` |

The default adapter path is `adapters/pocketdft-v0.2.0`. The CLI loads the original Qwen3.5-4B snapshot from `models/Qwen3.5-4B`, applies 4-bit quantization with group size 64, and attaches rank-16 LoRA weights across 32 blocks. It checks the adapter and configuration digests against `selection.json`. Set `QC_AGENT_MODEL_DIR` and `QC_AGENT_ADAPTER_DIR` to use different locations. The latter should point to the extracted directory containing all three files. Do not substitute an already quantized base model.

### Use natural language

SMILES input requires the `xtb` executable on PATH or `--xtb`. RDKit embeds a structure and GFN2-xTB preoptimizes it. The default geometry budget is 15 seconds. A timeout stops package creation. Supply a single XYZ frame in angstroms to preserve a structure and bypass embedding.

```bash
./pocketdft '帮我算一下这个染料在乙腈里的 HOMO/LUMO 和吸收颜色' \
  --smiles 'COc1ccccc1' --scheduler local --output jobs/absorption

./pocketdft 'Estimate the absorption of this molecule in acetonitrile' \
  --smiles 'COc1ccccc1' --engine orca --scheduler local --output jobs/spectrum

./pocketdft 'Neutral singlet. Gas phase B3LYP/6-31G(d) single point. 4 cores, Gaussian 6GB, Slurm 8GB, 2 hours. Run formchk.' \
  --xyz examples/portable/water.xyz --scheduler slurm --output jobs/single-point
```

For simple screening requests, `recommendations` lists settings added for omitted details, including resource limits estimated from molecule size and task. The compiler locks explicit memory, core and walltime requests. A rejected model response can receive one validation retry. Use `--no-retry` to disable it. The model and compiler cannot guarantee convergence or chemical suitability.

### Repair a failed Gaussian job

Provide the original deck, original Slurm allocation and failure log. Add `--checkpoint` only if the chosen restart requires a matching checkpoint.

```bash
./pocketdft 'Fix the SCF convergence failure. Keep the method, basis and resources unchanged.' \
  --original-gjf jobs/failed/job.gjf --original-slurm jobs/failed/job.slurm \
  --log jobs/failed/job.log --scheduler slurm --output jobs/repaired
```

The repair path requires Gaussian inputs and a Slurm source script. ORCA supports fresh `build_job` requests only. Gaussian-only options such as formchk, IOp, checkpoint restarts and unsupported solvent models are rejected. ORCA multi-step jobs use [Compound](https://www.faccts.de/docs/orca/6.1/manual/contents/workflowsautomatization/compounddetails.html) by default. The limited `--orca-multistep new_job` mode exists for compatibility with the [deprecated syntax](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/input.html).

## Running jobs

| Scheduler | Launcher | Invocation in the job directory |
| --- | --- | --- |
| `local` | `run.sh` | `./run.sh` |
| `slurm` (default) | `job.slurm` | `sbatch job.slurm` |
| `pbs` | `job.pbs` | `qsub job.pbs` |

Copy a [profile template](profiles) to an ignored file such as `profiles/site.json`. Replace placeholders or remove optional entries. Supply it using `--profile profiles/site.json`. Only load trusted profiles because `env_setup_cmds` are executed as Bash commands. Use a single-node allocation. PBS uses the OpenPBS/PBS Pro select syntax. Gaussian reserves at least 2 GB and uses at most 88% of the allocation. ORCA caps per-process MaxCore at the smaller of the engine budget and 75% of allocated RAM, divided by the process count.

The launcher separates `job.log` from `job.err`. Use `--scratch-root` for a writable parent and `--clean-scratch` to remove the job-specific temporary directory. ORCA outputs are copied into `orca-files/`. For Gaussian, integer XYZ coordinates are passed as equivalent decimal values at execution time.

The optional `--submit` path requires a configured SSH connection, an explicit host and a remote root. Without a reusable connection it returns an offline command. Keep local profiles, traces, job inputs, generated files and credentials out of version control.

## Validation and limits

Run `python -m pip install pytest` and `python -m pytest -q`. The suite uses small public examples and simulated executables for scheduler tests. See the [v0.2.0 acceptance report](docs/acceptance-v0.2.0.md) for the local Gaussian 16 runs and recovery test. ORCA was tested using fixtures and stand-in executables. Real ORCA, PBS and Slurm runs require validation at your site.

## 中文说明

在仓库目录中安装依赖后，可直接用上方水分子 XYZ 与 JSON 示例生成任务包，也可用 `./pocketdft parse job.log` 提取 Gaussian 结果。自然语言入口需另外下载基座和冻结适配器。SMILES 输入需要 xTB，已有坐标请用 `--xyz`。请核对建议参数、电荷、自旋、溶剂和资源，确认后再执行生成的脚本。普通命令默认离线交付。

`./pocketdft loop` 默认在本机真实运行，建议先用 `--dry-run` 预检，或用 `--replay` 回放日志。每步通过门禁后才会启动下一步。Gaussian 可用冻结模型修复受支持的数值错误，每步默认最多重试 2 次。遇到虚频、自旋异常或证据不足时，查看 `report.json` 和相应步骤的 `summary.json`，由人工复核。

> **[请勿使用 Claude](CLAUDE.md)**　请勿让 Claude 或 Claude Code 访问或使用本仓库，也请勿将仓库内容提交给 Anthropic 服务。

**许可与引用**　适用[本许可](LICENSE)的项目内容可免费用于非商业目的。使用这些内容完成的研究若以论文、预印本、学位论文、会议报告、海报或数据集等形式公开，必须引用本项目，注明所用版本或提交。商业用途须事先另获权利人书面授权。已按 Apache 2.0 发布的 v0.1.0 代码与适配器保留原有授权。v0.2.0 的适配器权重未变，原授权仍适用于相同文件。

## How to cite

For public academic outputs covered by the [citation condition](LICENSE), cite the version you actually used. Use GitHub’s **Cite this repository** button or [CITATION.cff](CITATION.cff) for the project metadata. Replace the brackets in this example.

> PocketDFT contributors. PocketDFT (version or commit [identifier]) [Computer software]. [public repository URL]

Copy the public URL from the project's GitHub page. Use the release tag or the output of `git rev-parse HEAD`. Include the adapter version if applicable and describe any material modifications. Cite the computational methods and engines you used separately.

## License and commercial permission

The [PocketDFT Noncommercial Use and Academic Citation License](LICENSE) covers the project materials distributed under it. This is a custom source-available license. It permits noncommercial use, modification and redistribution under its conditions. A citation does not authorize commercial use.

For commercial licensing, open a licensing inquiry in the **Issues** tab with a brief, nonconfidential description. Issues are public. Do not post private contact details, structures or contracts. Obtain written permission from the applicable rights holders before commercial use.

**Earlier releases.** The original QC Workflow Agent v0.1.0 source and adapter retain their [Apache-2.0 terms](LICENSES/Apache-2.0.txt). The new conditions do not restrict those grants. This includes unchanged copies of the code and weights. The v0.2.0 adapter package expressly adopts the project license and preserves those prior rights. When using materials under Apache-2.0 alone, citation is appreciated.

## Acknowledgments

The adapter is a separately distributed modification for [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), whose model card lists Apache-2.0. Third-party software and models keep their own licenses.

[MolOpt-Agentic-RL](https://github.com/TashanGKD/MolOpt-Agentic-RL) informed the tool-driven workflow. [Computational Chemistry Agent Skills](https://github.com/jinzhezenggroup/computational-chemistry-agent-skills) informed the Gaussian checklist. Structure handling uses [RDKit](https://www.rdkit.org/) and optional [GFN2-xTB](https://github.com/grimme-lab/xtb). Local inference uses [MLX LM](https://github.com/ml-explore/mlx-lm).

[Gaussian](https://gaussian.com/) is commercial software. [ORCA](https://www.faccts.de/orca/) is free for academic use and requires a commercial license for commercial use. Install each external tool separately under its own terms.
