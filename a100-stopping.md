# A100 benchmarks for fixed and adaptive JAX runs

The tables compare the original fixed-step solver (`a5d8b45`) with the
adaptive revision (`e76a1ec`, labeled “updated”). The later simplified
backend retains field and DFT decay. Flux decay was an earlier experiment.
Flux measurements remain available with any stopping rule.

Fixed-step performance changed little. On the 4.19-million-cell guide,
the updated solver took 1.209 s per warm solve, down from 1.214 s.
On the medium guide it took 0.238 s, up from 0.233 s. Peak memory
through the gradient calculation stayed the same on both grids.

**Early stopping helps when it saves enough field updates.** On the
medium guide a Fourier-field (DFT) decay check reduced warm time by 24%
relative to running to the cap. Replaying the same steps without checks
was faster still. For inverse design, also check [how the derivative
changes with run time](#does-the-gradient-settle-with-the-flux).

The timed runs used one GPU. See the [CPU comparison](README.md#same-host-comparison)
for speedups relative to native Meep.

## Verification of the simplified backend

All 34 [backend tests](https://github.com/ottozastrow/meep-jax/blob/6104de366a83a02e8f55b1ac149cc7d932e4cd14/python/tests/test_jax_backend.py)
at `6104de3` passed on an NVIDIA A100 PCIe 80 GB and the Apple M3 CPU.
This revision checks field decay using amplitudes to avoid squaring
weak signals in float32. It also rejects invalid DFT time bounds.

In a separate double-precision check, JAX and native Meep independently
stopped the [dispersive guide](#dispersive-waveguide) at step 1,351 of
4,000. Relative L2 error across the three flux bins was 5.94 × 10⁻¹⁵
on the A100 against the host CPU and 6.19 × 10⁻¹⁵ on the M3 CPU.
These are comparisons at the same step. The [longer runs](#how-close-was-the-spectrum-to-a-longer-run)
measure how the spectrum changes with additional steps.

To repeat the check, build `6104de3` in double precision, install JAX 0.6.2
for your device and run from the benchmark repository root.

```sh
JAX_ENABLE_X64=1 python - <<'PY'
import sys
sys.path.insert(0, "python/examples")
import jax
import numpy as np
import meep as mp
from meep import jax_backend
from benchmark_jax_revision import dispersive_guide

sim = dispersive_guide()
stop = mp.stop_when_dft_decayed(tol=1e-4, minimum_run_time=12)
plan = jax_backend.prepare(sim, 4000, dtype=np.float64, until_after_sources=stop)
result = jax.block_until_ready(plan.run())
sim.run(until_after_sources=[stop, lambda s: s.timestep() >= 4000])
ref = np.asarray(mp.get_fluxes(sim.dft_objects[0]))
error = np.linalg.norm(np.asarray(result.flux[0]) - ref) / np.linalg.norm(ref)
print(result.electric.device, int(result.steps), sim.timestep(), error)
assert result.converged and int(result.steps) == sim.timestep()
assert error < 1e-10
PY
```

## Fixed-length runs

Both revisions advanced the same pulse for 1,000 steps and measured
flux at three frequencies. The medium grid is 128 × 80 × 64 and the
large grid is 256 × 256 × 64. The original ran first on medium and
second on large. All times include synchronization. The memory columns
overlap and should not be added.

| Run | Steps | First total (s) | Warm (s) | Flux + gradient (s) | Peak (GiB) | Temporaries (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| Medium, original | 1,000 | 2.420 | 0.233 | 1.294 | 2.14 | 2.11 |
| Medium, updated | 1,000 | 2.471 | 0.238 | 1.293 | 2.14 | 2.11 |
| Large, original | 1,000 | 10.081 | 1.214 | 6.936 | 13.75 | 13.50 |
| Large, updated | 1,000 | 10.296 | 1.209 | 6.938 | 13.75 | 13.50 |

On each grid the relative L2 difference between revisions was zero for
both the three flux values and the full gradient. This tests agreement
at a fixed step. On the large grid the pulse had barely reached the
monitor at step 1,000. The [longer reference runs](#how-close-was-the-spectrum-to-a-longer-run)
show why this timing alone cannot establish accurate transmission.

## Adaptive stopping on the two larger grids

The original PR supports fixed runs only. Each adaptive run used the
updated code with `until_after_sources`, `tol=1e-4` and
`minimum_run_time=12`. A fixed run at the cap measures the cost of
executing every allowed step. A fixed replay measures the cost of
executing exactly the steps chosen by the adaptive run. Dashes in timing
tables indicate forward-only measurements.

| Run | Steps | First total (s) | Warm (s) | Flux + gradient (s) | Peak (GiB) | Temporaries (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| Medium, original at cap | 4,000 | 3.092 | 0.932 | — | — | — |
| Medium, original replay | 1,684 | 2.693 | 0.387 | 1.741 | 5.08 | 5.05 |
| Medium, updated replay | 1,684 | 2.748 | 0.400 | 1.741 | 5.08 | 5.05 |
| Medium, DFT decay | 1,684 | 3.161 | 0.709 | 3.493 | 5.05 | 5.02 |
| Large, original at cap | 6,000 | 16.158 | 7.277 | — | — | — |
| Large, original replay | 3,004 | 12.730 | 3.641 | 20.241 | 20.96 | 20.71 |
| Large, DFT decay | 3,004 | 15.005 | 5.727 | 29.039 | 40.90 | 40.65 |

On the medium guide, DFT decay saved 2,316 updates. The first solve
including setup and compilation was slightly slower than the fixed cap.
Once compiled, it took 0.709 s against 0.932 s at the cap and 0.400 s
for a same-step replay. The gradient cost about twice as much as replay.
The relative L2 differences from replay were 2.0 × 10⁻¹⁵ for flux and
4.6 × 10⁻¹⁵ for the full gradient.

The large guide stopped at 3,004 steps, saving **21%** of the warm
time relative to the 6,000-step cap. Compared with the original PR's
3,004-step replay, relative L2 differences were 7.5 × 10⁻¹⁵ for flux and
1.2 × 10⁻¹⁴ for the gradient. The adaptive gradient took 29.039 s and peaked at
40.90 GiB. Replaying those steps took 20.241 s and peaked at 20.96 GiB.
These runs have different caps, which also change how JAX schedules
checkpoints. The memory difference cannot be attributed to the decay
monitor alone.

## Dispersive waveguide

The 80 × 50 × 40 guide has one damped Lorentz pole and one Drude pole.
The [guide definition](python/examples/benchmark_jax_revision.py) specifies
the source, materials and monitor. The stopping parameters match the
larger guides. The original PR could not run this material, so the
fixed controls here use the updated backend. The draft provides an
additional control for the stopping code before simplification.

| Run | Steps | First total (s) | Warm (s) | Flux + gradient (s) | Peak (GiB) | Temporaries (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| Fixed, DFT replay | 1,351 | 1.854 | 0.164 | 0.659 | 1.69 | 1.68 |
| Draft, DFT decay at cap 4,000 | 1,351 | 2.190 | 0.417 | 1.904 | 2.01 | 1.97 |
| Updated, DFT decay at cap 4,000 | 1,351 | 2.255 | 0.414 | 1.824 | 2.01 | 1.96 |
| Updated, DFT decay at cap 12,000 | 1,351 | 2.201 | 0.422 | 1.809 | 3.00 | 2.99 |
| Fixed, DFT limit | 4,000 | 1.941 | 0.484 | — | — | — |
| Fixed, flux replay | 4,500 | 2.690 | 0.547 | 2.669 | 1.11 | 1.10 |
| Updated, flux decay at cap 8,000 | 4,500 | 3.079 | 1.348 | 5.814 | 2.56 | 2.55 |
| Fixed, flux limit | 8,000 | 2.448 | 0.972 | — | — | — |

DFT decay reduced warm time by **14%** relative to 4,000 steps. For a
single solve including setup and compilation, the fixed run was faster.
Tripling the cap left the stopping step unchanged at 1,351, but peak
gradient memory increased by 49%, from 2.01 to 3.00 GiB. The upper
bound determines the checkpoint schedule even when many updates are
skipped.

Flux decay skipped 3,500 of 8,000 updates and still took **39% longer**
than running to the cap. Both adaptive rules took about 2.5 times as long
as a fixed replay once compiled. This includes control flow, condition
evaluation and checkpoint scheduling. The timings do not isolate the
cost of a single monitor operation.

The draft and updated DFT runs at a cap of 4,000 gave identical flux
and gradient arrays on this case. Relative L2 differences from fixed
replay were about 10⁻¹⁵ or less for both rules.

For repeated designs, an adaptive pilot can help choose a fixed
duration. Check the most slowly decaying designs and the derivatives
of interest before reusing that duration across a sweep.

## How close was the spectrum to a longer run?

I also ran native double-precision Meep on the M3 CPU. I recorded the
three transmitted flux values at fixed times and whenever each stopping
rule first fired. Differences below are relative L2 norms across all
three bins, on the same spatial grid. The reference runs measure sensitivity to
duration. Spatial discretization error requires a separate study.

| Guide | Long run | At 1,000 steps | DFT decay at 1e-4 | Difference at DFT stop | Flux decay at 1e-4 | Difference at flux stop |
|---|---:|---:|---:|---:|---:|---:|
| Medium | 12,000 | 81.12% | 1,684 | 0.253% | — | — |
| Large | 6,000 | 99.99% | 3,004 | 0.0530% | — | — |
| Dispersive | 12,000 | 0.106% | 1,351 | 0.0425% | 4,500 | 0.00607% |

A dash means the condition did not fire by the reference step. The large
guide's center-frequency flux was 0.000109 at 1,000 steps and 0.792 at
6,000. The original fixed workload is useful for timing identical updates
and comparing solver outputs at a known step. For transmission or design
gradients, check the run duration for the specific geometry.

Both rules use a minimum run time of 12 Meep units. DFT decay checks
changes in the norm of the accumulated Fourier fields. Flux decay checks
changes at each frequency of the selected monitor. Each rule compares
the change with the largest change seen so far. A tolerance
of `1e-4` on either change does not guarantee 0.01% error in transmitted
power. For example, the medium guide's DFT rule at that tolerance left
a 0.253% difference. See the [native snapshots](native-stopping.jsonl)
for all tested tolerances and the [grid refinement study](README.md#3d-grid-run-time-and-pml-convergence)
for a separate spatial check.

## Does the gradient settle with the flux?

I ran a separate finite-difference check in native Meep. The quantity
here is the change in center-frequency flux per unit change in the
medium guide's core permittivity. I varied that scalar about 3.48² in
both directions and held the step count fixed in each pair of runs.
This tests sensitivity to duration independently of JAX backpropagation.

The slope is the difference between the two fluxes divided by twice
the perturbation h. Halving h changed the slope by less than 0.3% at
every recorded step.

| Steps | Center flux | Slope at h = 0.001 | Slope at h = 0.0005 |
|---:|---:|---:|---:|
| 1,000 | 0.149813 | -0.030290 | -0.030289 |
| 1,684 | 0.807340 | 0.147352 | 0.147357 |
| 4,000 | 0.805788 | 0.147715 | 0.147724 |
| 8,000 | 0.805545 | 0.087482 | 0.087430 |
| 9,780 | 0.805549 | 0.130317 | 0.130309 |
| 12,000 | 0.805510 | 0.149520 | 0.149564 |
| 16,000 | 0.805922 | 0.086637 | 0.086421 |
| 20,000 | 0.805689 | 0.117746 | 0.117615 |
| 24,000 | 0.805859 | 0.124629 | 0.124524 |

The slope changed sign between 1,000 and 1,684 steps. From 12,000 to
24,000 steps, the center flux differed by just **0.043%** while the
slope differed by **20%**, using the 24,000-step values as denominators
and h = 0.0005. The slope still varied over the last three samples.
The longest run is a reference, and the derivative has yet to show
convergence. For inverse design, test the derivative at several durations
even when the power appears stable.

## Method

- All timed GPU comparisons ran on the same NVIDIA A100 PCIe 80 GB. Each row ran in
  a fresh process with serial Meep 1.37.0-beta, JAX 0.6.2, CUDA 12 and double
  precision. All revisions used the same build of the native C++ solver with their
  corresponding Python bindings.
- The original PR is `a5d8b45`. The public draft at the time of testing, `00211b5`,
  includes dispersion and stopping conditions. The updated revision is `e76a1ec`.
  The [measurement file](a100-stopping.json) gives the full commits, all warm
  forward times, gradient medians and relative L2 differences.
- First total includes preparation, compilation and the first solve. It excludes
  imports, device discovery, constructing the Python geometry and releasing the
  native grid. Forward timings include readback of all three flux values.
- Warm and gradient times are medians of three synchronized calls after a separate
  first call. The gradient objective is center-frequency flux. The input is the full
  diagonal inverse-permittivity array. Both the scalar value and the gradient remain
  on the GPU during timing. After timing I copied the gradients to the host for
  numerical comparison.
- **Peak** is JAX's allocator high-water mark through the gradient run, including
  inputs and outputs. **Temporaries** is the compiler's estimate of gradient
  workspace. These overlap and neither measures total board memory. Times are
  rounded to milliseconds and memory to MiB before conversion to GiB. Small timing
  differences need more trials.

### Gradient regression

In preliminary A100 runs of `13d3440`, the medium guide returned finite
flux but the gradient contained 1,397,127 NaNs out of 1,966,080 entries
with both a 3,200- and a 4,000-step cap. Fixed replay gave a finite
gradient identical to the original PR. The first decay check occurred
before light reached the monitor. The derivative of a norm at zero is
undefined. The same regression test failed on the public draft on the
Mac CPU. The updated code excludes the stopping decision from
differentiation. It still differentiates the fields and the measured flux
through every executed step. The regression test compares this derivative
with native Meep finite differences at the same step.

## Reproduction

Use serial, double-precision builds of the revisions in the
[measurement file](a100-stopping.json). Rebuild the Python extension
for each revision. `b84a25e` has the same solver and tests as the
measured `e76a1ec` with one documentation edit.
Use Python 3.12 and JAX 0.6.2 with CUDA 12. From the benchmark repository,
point `PYTHONPATH` at the selected build's Python directory and set

```sh
export JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bench=python/examples/benchmark_jax_revision.py
```

For example, on the updated build run

```sh
python "$bench" medium 4000 --stop dft --save-gradient adaptive.npy
python "$bench" medium 1684 --save-gradient replay.npy
```

Use the step count from the first command for replay. Rounding near
the tolerance can shift the stopping step. Compare the two arrays with

```python
import numpy as np

adaptive = np.load("adaptive.npy")
replay = np.load("replay.npy")
print(np.linalg.norm(adaptive - replay) / np.linalg.norm(replay))
```

To repeat every timed row, run this loop once per build, setting
`REVISION` to `original`, `draft` or `updated` to match the active binding.
Each call to [the benchmark](python/examples/benchmark_jax_revision.py)
uses a fresh process. The saved gradients are named by row ID. The
driver now checks for changes in step count or flux across repeats
and validates the gradient before saving it. Checks run outside the timers.

```sh
REVISION=updated python - <<'PY'
import json
import os
import subprocess
import sys

with open("a100-stopping.json") as f:
    results = json.load(f)
for row in results["runs"]:
    if row["revision"] != os.environ["REVISION"]:
        continue
    args = [row["case"], str(row["cap"]), "--stop", row["stop"]]
    if "gradient_median_ms" in row:
        args.extend(["--save-gradient", row["id"] + ".npy"])
    script = "python/examples/benchmark_jax_revision.py"
    subprocess.run([sys.executable, script, *args], check=True)
PY
```

The native [time convergence checks](python/examples/check_decay.py)
and [sensitivity check](python/examples/check_sensitivity.py) also run
without JAX on upstream double-precision Meep with the flux decay rule.
The first script advances each geometry only once.

```sh
for guide in medium large dispersive; do
    python python/examples/check_decay.py "$guide"
done
```

For the material sensitivity check, run
`python python/examples/check_sensitivity.py` on the same double-precision
CPU build. It records the unperturbed guide and four perturbations at
identical steps. The [sensitivity data](native-sensitivity.jsonl)
include both perturbed fluxes so the central differences can be recomputed.
