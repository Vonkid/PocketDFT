# QC Workflow Agent

![qc-workflow-agent demo](docs/demo.svg)

The demo shows the original command name. Use `./qc-agent` for all three examples in this repository.

A local 4B model turns English or Chinese requests into [structured JSON](schemas/job-v1.schema.json). A deterministic Python compiler builds Gaussian or ORCA jobs for a workstation, Slurm or PBS. The `parse` command summarizes Gaussian results.

[中文说明](#中文说明) · [v0.1.1 adapter](#download-the-frozen-adapter) · [Configuration](#running-jobs) · [Citation](#how-to-cite) · [License](LICENSE)

**Source-available license.** Noncommercial use is free. Public academic outputs must cite this project. Commercial use requires prior written permission. [Scope and earlier releases](#license-and-commercial-permission)

**Offline by default.** Creating a package writes files and prints a command. Check the structure, route, spin, resource budget and script before running it. No scheduler account, partition or host is built in.

## Three-minute quick start

Start in the cloned repository with Bash and Python 3.11 or newer. The first two examples work without model weights, a chemistry engine or a cluster account.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

./qc-agent --decision-json examples/portable/absorption.json \
  --xyz examples/portable/water.xyz --scheduler local --clean-scratch --output jobs/water

./qc-agent --decision-json examples/portable/absorption.json \
  --xyz examples/portable/water.xyz --engine orca --scheduler pbs --output jobs/water-orca
```

Inspect `jobs/water/job.gjf` and `jobs/water/run.sh`. The second command creates `jobs/water-orca/job.inp` and `job.pbs`. Use a fresh output directory for each job.

### Read results with Python alone

```bash
./qc-agent parse tests/fixtures/gaussian/water-td.txt --output summary.json
```

The sample contains only numerical lines from a water calculation. The first excitation is 8.0262 eV at 154.47 nm with oscillator strength 0.0144. To run the Gaussian job on a configured workstation and inspect the actual results, use the following commands.

```bash
./jobs/water/run.sh
./qc-agent parse jobs/water/job.log
```

The parser writes `summary.json` beside the log unless you specify `--output`. Repeated runs replace that summary. It reports termination, electronic energies, frontier orbitals by spin channel, gaps, excited states, signed transition amplitudes, imaginary frequencies and possible spin contamination. The top level describes the last step. Check `steps` for earlier segments. Missing frequency data cannot establish a minimum. An orbital gap alone cannot establish a solution color.

## Download the frozen adapter

The v0.1.1 package includes the [project license](LICENSE), citation metadata and a notice of prior rights. It contains the same frozen weights as v0.1.0. The [prior Apache-2.0 grant](#license-and-commercial-permission) still covers those weights.

The natural-language path was tested on Apple Silicon with MLX. The compiler and log reader also work independently of MLX. The optional download below needs network access, GitHub CLI, Hugging Face CLI, `unzip` and `shasum`. Run it from a Git clone whose origin is this repository.

```bash
python -m pip install -r requirements-mlx.txt
hf download Qwen/Qwen3.5-4B --local-dir models/Qwen3.5-4B

(
  set -eu
  mkdir -p adapters/v0.1.1
  gh release download v0.1.1 --dir adapters/v0.1.1 \
    --pattern 'qc-workflow-agent-qwen3.5-4b-mlx-lora-v0.1.1.zip' --pattern 'SHA256SUMS.txt'
  cd adapters/v0.1.1
  shasum -a 256 -c SHA256SUMS.txt
  unzip -q qc-workflow-agent-qwen3.5-4b-mlx-lora-v0.1.1.zip -d ..
)
```

| Artifact | SHA-256 |
| --- | --- |
| Release ZIP | `fda57b6e373ec50f057b9d8e59be90d6aae29ccf449a78a74f1019dce43b0f95` |
| adapters.safetensors | `bb3d1fc8742b0f7dd826d625349b3dbc77b18fbfe4702e14e4178e4563863702` |
| adapter_config.json | `3b0d708650cceeb31fab158bdc677e66f3618779d33cdb87b1d24ea3a2681f24` |

The default adapter path is `adapters/qc-workflow-agent-v0.1.1`. The CLI loads the original Qwen3.5-4B snapshot from `models/Qwen3.5-4B`, applies 4-bit quantization with group size 64, and attaches rank-16 LoRA weights across 32 blocks. It checks the adapter and configuration digests against `selection.json`. Set `QC_AGENT_MODEL_DIR` and `QC_AGENT_ADAPTER_DIR` to use different locations. The latter should point to the extracted directory containing all three files. Do not substitute an already quantized base model.

### Use natural language

SMILES input requires the `xtb` executable on PATH or `--xtb`. RDKit embeds a structure and GFN2-xTB preoptimizes it. The default geometry budget is 15 seconds. A timeout stops package creation. Supply a single XYZ frame in angstroms to preserve a structure and bypass embedding.

```bash
./qc-agent '帮我算一下这个染料在乙腈里的 HOMO/LUMO 和吸收颜色' \
  --smiles 'COc1ccccc1' --scheduler local --output jobs/absorption

./qc-agent 'Estimate the absorption of this molecule in acetonitrile' \
  --smiles 'COc1ccccc1' --engine orca --scheduler local --output jobs/spectrum

./qc-agent 'Neutral singlet. Gas phase B3LYP/6-31G(d) single point. 4 cores, Gaussian 6GB, Slurm 8GB, 2 hours. Run formchk.' \
  --xyz examples/portable/water.xyz --scheduler slurm --output jobs/single-point
```

For simple screening requests, `recommendations` lists settings added for omitted details, including resource limits estimated from molecule size and task. The compiler locks explicit memory, core and walltime requests. A rejected model response can receive one validation retry. Use `--no-retry` to disable it. The model and compiler cannot guarantee convergence or chemical suitability.

### Repair a failed Gaussian job

Provide the original deck, original Slurm allocation and failure log. Add `--checkpoint` only if the chosen restart requires a matching checkpoint.

```bash
./qc-agent 'Fix the SCF convergence failure. Keep the method, basis and resources unchanged.' \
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

Run `python -m pip install pytest` and `python -m pytest -q`. The suite uses small public examples and simulated executables for scheduler tests. Gaussian calculations were checked locally for selected small molecules. ORCA input and launchers were checked statically and with stand-in executables. Real ORCA, PBS and Slurm runs require validation at your site. Gaussian log parsing supports incomplete and failed jobs. ORCA output parsing is outside this release.

## 中文说明

在仓库目录中安装依赖后，可直接用上方水分子 XYZ 与 JSON 示例生成任务包，也可用 `./qc-agent parse job.log` 提取 Gaussian 结果。自然语言入口需另外下载基座和冻结适配器。SMILES 输入需要 xTB，已有坐标请用 `--xyz`。请核对建议参数、电荷、自旋、溶剂和资源，确认后再执行生成的脚本。程序默认离线交付。

**许可与引用**　适用[本许可](LICENSE)的项目内容可免费用于非商业目的。使用这些内容完成的研究若以论文、预印本、学位论文、会议报告、海报或数据集等形式公开，必须引用本项目，注明所用版本或提交。商业用途须事先另获权利人书面授权。已按 Apache 2.0 发布的 v0.1.0 代码与适配器保留原有授权。v0.1.1 的适配器权重未变，原授权仍适用于相同文件。

## How to cite

For public academic outputs covered by the [citation condition](LICENSE), cite the version you actually used. Use GitHub’s **Cite this repository** button or [CITATION.cff](CITATION.cff) for the project metadata. Replace the brackets in this example.

> QC Workflow Agent contributors. QC Workflow Agent (version or commit [identifier]) [Computer software]. [public repository URL]

Copy the public URL from the project's GitHub page. Use the release tag or the output of `git rev-parse HEAD`. Include the adapter version if applicable and describe any material modifications. Cite the computational methods and engines you used separately.

## License and commercial permission

The [QC Workflow Agent Noncommercial Use and Academic Citation License](LICENSE) covers the project materials distributed under it. This is a custom source-available license. It permits noncommercial use, modification and redistribution under its conditions. A citation does not authorize commercial use.

For commercial licensing, open a licensing inquiry in the **Issues** tab with a brief, nonconfidential description. Issues are public. Do not post private contact details, structures or contracts. Obtain written permission from the applicable rights holders before commercial use.

**Earlier releases.** The v0.1.0 source and v0.1.0 adapter retain their [Apache-2.0 terms](LICENSES/Apache-2.0.txt). The new conditions do not restrict those grants. This includes unchanged copies of the code and weights. The v0.1.1 adapter package expressly adopts the project license and preserves those prior rights. When using materials under Apache-2.0 alone, citation is appreciated.

## Acknowledgments

The adapter is a separately distributed modification for [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), whose model card lists Apache-2.0. Third-party software and models keep their own licenses.

[MolOpt-Agentic-RL](https://github.com/TashanGKD/MolOpt-Agentic-RL) informed the tool-driven workflow. [Computational Chemistry Agent Skills](https://github.com/jinzhezenggroup/computational-chemistry-agent-skills) informed the Gaussian checklist. Structure handling uses [RDKit](https://www.rdkit.org/) and optional [GFN2-xTB](https://github.com/grimme-lab/xtb). Local inference uses [MLX LM](https://github.com/ml-explore/mlx-lm).

[Gaussian](https://gaussian.com/) is commercial software. [ORCA](https://www.faccts.de/orca/) is free for academic use and requires a commercial license for commercial use. Install each external tool separately under its own terms.
