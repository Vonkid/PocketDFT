# PocketDFT v0.2.0 acceptance report

Tested on 17 December 2026 with Gaussian 16 Revision A.03 and the local Qwen3.5-4B MLX adapter. Inputs were the public [water geometry](../examples/portable/water.xyz) and [two-stage plan](../examples/portable/water-loop.json). The neutral singlet used gas-phase B3LYP/6-31G(d), one CPU and 1 GiB of Gaussian memory. Both real runs used separate Gaussian processes for the two planned stages. The controller polled every 0.5 seconds.

## Local Gaussian execution

| Run | First attempt | Recovery | Final outcome |
| --- | --- | --- | --- |
| Water Opt Freq → TD | Passed | No model calls | Both stages passed |
| Same input with SCF restricted to one cycle | Gaussian returned exit 1 and link 502 | One frozen 4B call and one successful retry | Both stages passed |

For the second run, the only change to the input plan was setting the first step's `extra_keywords` to `["SCF=(MaxCycle=1)"]`. The numerical failure was intentional. Gaussian generated the error and the local model generated the patch. The release archive was extracted locally for this run.

```json
{
  "action": "repair_job",
  "diagnosis": "l502",
  "patch": {
    "step": 1,
    "add_route_keywords": ["scf=(xqc,maxcycle=512)"],
    "remove_route_keywords": ["scf"],
    "use_last_geom_or_chk": "original"
  }
}
```

The failed directory remained intact. In both runs, the accepted checkpoint and the seed passed to TD matched byte for byte. The converged ground-state electronic energy was −76.4089539056 Hartree. The three frequencies were 1713.6257, 3727.3803 and 3848.9374 cm⁻¹. Both calculations returned the following vertical excitations at the printed precision.

| State | Energy (eV) | Wavelength (nm) | Oscillator strength |
| --- | ---: | ---: | ---: |
| 1 | 7.9162 | 156.62 | 0.0136 |
| 2 | 9.9398 | 124.73 | 0.0000 |
| 3 | 10.5023 | 118.05 | 0.0947 |

## Offline checks

The unchanged two-log replay passed. A separate **synthetic negative control** replaced the first frequency in a copy of the real log with −242.0000 cm⁻¹. Gaussian emitted two internal log segments for the first planned stage. With the normal TD output appended, the parser reported FAIL at segment 2 of 3. Replaying the same inputs separately stopped the controller at planned stage 1, set manual review, returned exit 2 and created no stage 2 directory.

The public suite passed 138 tests, including the 97 existing tests and 41 new cases. Retry exhaustion used recorded inputs and test doubles. Spin contamination, unstable wavefunctions, conflicting settings, missing evidence, timeout, failed process exit and missing checkpoint paths were exercised offline. A separate internal regression run passed 336 tests with the updated Gaussian reader and physics checks substituted into an isolated test copy. These suites overlap.

ORCA checks used fixtures and stand-in executables. No real ORCA or remote scheduler run was performed. The two water runs verify control flow for a small closed-shell example. They do not establish chemical accuracy or a general recovery rate.

## Frozen artifacts

| File | SHA-256 |
| --- | --- |
| adapters.safetensors | `bb3d1fc8742b0f7dd826d625349b3dbc77b18fbfe4702e14e4178e4563863702` |
| schemas/job-v1.schema.json | `583fe0149eb7987ba08306ee6c0f270c0b16d84d01a88ff5fe0d4dbb4fcc6f74` |

The frozen adapter and configuration match v0.1.1. The schema is unchanged. Raw engine logs, checkpoints and model snapshots are excluded from this repository.
