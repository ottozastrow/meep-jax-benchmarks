# Meep JAX benchmarks

These benchmarks compare [Meep's proposed JAX backend](https://github.com/NanoComp/meep/pull/3394)
with its native serial solver.
The main comparison uses four 3D waveguide grids, from 81,920 to 4,194,304
cells. The table compares each GPU with the CPU in the same machine at
matching precision.

| GPU | CPU baseline | Fields | Warm speedup | Largest relative L2 flux error vs. double-precision Meep |
|---|---|---|---:|---:|
| [NVIDIA RTX 3090](#same-host-comparison) | AMD EPYC 7443 | float64 | 22.8×–28.7× | 3.47e-15 |
| [Apple M3](#apple-m3-gpu-and-cpu) | Apple M3 | float32 | 2.54×–3.38× | 7.66e-7 |

Warm speedup compares solve times after setup and compilation. The tables
below also include first-run costs. For repeated designs, see the
[100-design sweep](#flux-only-sweeps-at-bcd732c) and
[gradient measurements](#memory-and-time-for-a-3d-flux-gradient).
The [grid refinement study](#3d-grid-run-time-and-pml-convergence)
checks sensitivity to discretization separately from solver agreement.

The fixed step counts measure throughput. On the large guide, the pulse
had barely reached the monitor at 1,000 steps. The [A100 comparison](a100-stopping.md)
measures early stopping, gradient memory and agreement with longer runs.
For inverse design, see [how the derivative changes with run time](a100-stopping.md#does-the-gradient-settle-with-the-flux).

## Running the benchmarks

Choose a build for the measurement you want to reproduce.

- **Original fixed-step timings** use `a5d8b45`. The checkout commands below select this revision.
- **Adaptive stopping and dispersion** use newer revisions. Follow the [A100 instructions](a100-stopping.md#reproduction) for the three builds. For the 33-test M3 run, use `b84a25e`. Reproduce flux-decay timings with `e76a1ec`.
- **Complex fields and mirror symmetry** at `b31c0e4` include [CUDA test results, full and reduced grids and reproduction steps](symmetry.md).
- **Earlier validation** covers the [simplified backend](https://github.com/ottozastrow/meep-jax/blob/6104de366a83a02e8f55b1ac149cc7d932e4cd14/doc/docs/JAX_Backend.md) at `6104de3`. It accepts one field or DFT decay condition with a time or step limit. See the [34-test results and three-frequency check](a100-stopping.md#verification-of-the-simplified-backend).
- **Native convergence checks** require double-precision Meep. I checked the dispersive results on upstream `75a4bbf` with JAX disabled.

The [JAX benchmarks](python/examples) require both `meep.jax_backend`
and its `_get_yee_data` binding. Rebuild the serial Python interface
after switching solver revisions.
See the [original backend guide](https://github.com/ottozastrow/meep-jax/blob/a5d8b459ea8fe7b43ba0016889596afe87603b15/doc/docs/JAX_Backend.md)
for JAX installation and device selection. Short revision IDs below
identify development builds used for individual measurements.

From the benchmark repository root, check out the solver in a separate
directory and set `MEEP_SRC` for the 2D fixtures and test suite.

```sh
git clone --branch jax-native https://github.com/ottozastrow/meep-jax.git ../meep-jax
export MEEP_SRC="$(cd ../meep-jax && pwd)"
git -C "$MEEP_SRC" checkout --detach a5d8b459ea8fe7b43ba0016889596afe87603b15
```

You can verify the NVIDIA speedups from the recorded measurements with
Python alone.

```sh
python - <<'PY'
import json
from statistics import median

with open("same-host.jsonl") as measurements:
    for row in map(json.loads, measurements):
        if row["dtype"] == "float64":
            speedup = row["native_solve_s"] / median(row["warm_s"])
            print(row["case"], f"{speedup:.1f}×")
PY
```

Use Python 3.12 with the rebuilt Meep package on its import path. The CPU
and NVIDIA runs used `jax==0.6.2` and `jax[cuda12]==0.6.2`, respectively.
Install `psutil` for sweeps and gradients. For Metal, follow the
[M3 instructions](#reproducing-the-m3-checks). Run commands from this
repository's root in a separate environment for each platform.

For a quick CPU check, run

```sh
python -c 'import meep as mp; from meep import jax_backend; assert hasattr(mp, "_get_yee_data")'
JAX_PLATFORMS=cpu python python/examples/benchmark_jax.py --device cpu --case small
```

For the four 3D cases on NVIDIA, run

```sh
python python/examples/benchmark_jax.py --device gpu \
    --case small --case medium --case large --case refined
```

The 2D cases use fixtures from the matching Meep source checkout. Set
`MEEP_SRC` to its absolute path before running these commands.

```sh
export PYTHONPATH="${MEEP_SRC:?Set MEEP_SRC to your Meep checkout}/python/tests${PYTHONPATH:+:$PYTHONPATH}"
python python/examples/benchmark_jax.py --device cpu \
    --case straight --case bend --case ring --case cavity
JAX_ENABLE_X64=1 python python/examples/benchmark_jax.py --device cpu --double \
    --case straight --case bend --case ring --case cavity
```

The script takes one native reference per case and uses its step count for
JAX. It measures setup, the first synchronized solve (including compilation)
and three synchronized warm solves. It reads the requested spectra back to
the host. It checks device placement, shapes and every monitor against the
reference. The relative L2 limits are 3e-4 for float32 and 1e-9 for float64.
These are regression thresholds for these cases, not general accuracy bounds.
Use a double-precision build of Meep for the double-precision comparisons.

## Same-host comparison

The CPU baseline used Meep’s existing serial `Simulation.run()` solver in double
precision on an AMD EPYC 7443. Both paths used Meep 1.35.0 with the
rebuilt Python binding. JAX 0.6.2 ran on an RTX 3090 in the same Linux instance.
The [eight measurements](same-host.jsonl) share one native reference per
case. Each case used a fresh process. The GPU ran FP32 and then FP64 with
a separate plan and compilation for each. First totals include setup,
stepping and flux readback, plus compilation for JAX. Imports and device
discovery are outside the timer. Warm times are medians of three additional
synchronized solves. All times are seconds.

| Case | Serial Meep CPU total | CPU solve | GPU FP64 first | GPU FP64 warm | FP64 warm speedup | GPU FP32 first | GPU FP32 warm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 1.38 | 1.24 | 0.72 | 0.0486 | 25.4× | 0.82 | 0.0231 |
| Medium | 11.93 | 10.95 | 2.05 | 0.4323 | 25.3× | 1.92 | 0.1994 |
| Refined | 15.91 | 14.87 | 2.22 | 0.5185 | 28.7× | 2.07 | 0.2386 |
| Large | 70.49 | 64.62 | 9.39 | 2.8344 | 22.8× | 7.96 | 1.3227 |

Warm speedup divides the unrounded CPU solve time by the median FP64
GPU solve time. Comparing first totals including setup instead gives
1.9×–7.5×. The FP64 plan was compiled after the FP32 plan, so these
first totals exclude process and GPU initialization.

The largest relative L2 error in three-bin flux was 3.47e-15 for FP64
and below 7.4e-7 for FP32. All 24 tests in the suite at the time of this benchmark passed on the GPU.
The CPU reference is serial. These timings do not compare with MPI or a
multithreaded CPU run. The geometries are defined in the 3D strip section.

```sh
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for case in small medium refined large; do
    python python/examples/benchmark_jax.py --device gpu --both --case "$case"
done
```

<details>
<summary>Why use a separate loop? Comparison with a native CUDA prototype</summary>

I also tested CUDA kernels inside Meep’s native loop. The prototype
preserved CPU continuation and used Meep’s Fourier monitors. Both paths
used float32 fields and the same grids on a single RTX 3090. The
[measurements](native-vs-jax.jsonl) come from an earlier prototype
with Meep 1.35.0 and a JAX 0.6.2 build at `941f2b0`.

| Grid | CUDA first (s) | JAX first (s) | CUDA loop (s) | JAX warm (s) | Reduction in loop time |
|---|---:|---:|---:|---:|---:|
| Small | 0.522 | 1.008 | 0.0434 | 0.0234 | 46.0% |
| Medium | 1.545 | 1.936 | 0.2773 | 0.1998 | 28.0% |
| Large | 9.591 | 8.137 | 1.5262 | 1.3198 | 13.5% |
| Refined | 1.759 | 1.882 | 0.3417 | 0.2396 | 29.9% |

First times include setup and compilation for JAX. Each backend used one
process for all four cases, so only the small case started in a fresh
process. The final two timing columns are medians of three later trials.
The CUDA loop includes sample transfers and CPU Fourier accumulation.
It excludes the first CPU step, upload and final state restoration.
The JAX run returns the spectrum and keeps the final fields on the GPU.

Each raw trial lists setup, first step plus upload (zero for JAX), loop
and total time, in seconds. These are historical measurements. The
prototype kernels are outside this repository.

</details>

## Apple M3 GPU and CPU

All 33 tests at `b84a25e` passed on the M3 GPU (23.785 s) and CPU
(21.925 s), including the case where the first decay check happens
before the pulse reaches the monitor. These times cover the entire test
suite. The simulation timings below are from earlier benchmark runs.

The GPU used `mtl:0` on macOS 26.3 with JAX 0.12.1 and the experimental
`jax-graft` 0.0.5 Metal backend. Both test runs disabled x64, so the
double-precision test checks rejection of float64 requests. The
[measurement records](jax-m3.jsonl) include both sets of test names.

### 3D forward solves

All timed solvers used single-precision fields. The GPU driver checked
that every output stayed on the selected device and compared the three
flux bins with double-precision serial Meep 1.37.0-beta. The CPU timing
baseline was a separate single-precision build of serial Meep
1.35.0+75a4bbf on the same Mac.

| Case | Steps | Native CPU total (s) | GPU first total (s) | Native CPU solve (s) | GPU warm (s) | Warm speedup | Max relative L2 flux error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small, 64 × 40 × 32 | 600 | 0.848 | 0.493 | 0.796 | 0.247 | 3.22× | 8.84e-8 |
| Medium, 128 × 80 × 64 | 1,000 | 5.277 | 2.996 | 4.907 | 1.932 | 2.54× | 2.59e-7 |
| Refined, 128 × 80 × 64 | 1,200 | 8.232 | 3.075 | 7.821 | 2.315 | 3.38× | 4.60e-7 |
| Large, 256 × 256 × 64 | 1,000 | 32.757 | 13.494 | 30.512 | 10.943 | 2.79× | 7.66e-7 |

First totals include setup, the solve and flux readback, plus JIT compilation
for JAX. They exclude imports and device discovery. Warm speedup divides
the CPU solve time by the GPU warm time, excluding setup on both sides.
Each GPU case ran in a fresh process with one first solve followed by three
synchronized repeats. The warm time is their median. The native CPU numbers
are medians of three fresh simulations per grid, except for the small case,
which uses the first total and the median solve time of three further runs.

An earlier small-grid check ran arithmetic tests before timing the first
GPU solve. It took 0.750 s including setup and compilation and 0.258 s
warm. Its three flux values were `[0.4786905, 0.8075161, 0.74742484]`
versus `[0.4786906, 0.80751614, 0.74742485]` from the double-precision
reference. The table uses the same benchmark driver across all four grids.

### Material sweep and gradient

Both checks used the small guide. The sweep timed all 100 designs after
warm-up, including flux readback on each iteration. The gradient benchmark
timed the center-frequency flux and its full gradient with respect to
diagonal inverse permittivity. It reports the median of three synchronized
calls after warm-up.

| Device | JAX | 100 designs (s) | Flux and gradient (s) | Relative error in core derivative |
|---|---|---:|---:|---:|
| M3 GPU | 0.12.1 | 26.18 | 1.031 | 6.24e-7 |
| M3 CPU | 0.12.1 | 47.61 | 15.93 | 9.29e-7 |
| M3 CPU | 0.6.2 | 27.99 | 15.05 | 4.45e-7 |

With JAX 0.12.1 the GPU was 1.82× faster for the sweep and 15.46× faster
for flux and gradient. The older CPU version narrowed the sweep advantage
to 1.07×. Each sweep traced once and reproduced the initial spectrum
exactly. At designs 1, 50 and 100 the largest relative L2 error against
[separately rebuilt native guides](jax-sweep-native.jsonl) was 9.50e-8 on
the GPU and 3.14e-7 across both CPU versions. Projecting the GPU gradient
onto the core perturbation gave 0.39030305 versus 0.39030329 from a
centered difference in native Meep.

### CPU version comparison

JAX 0.6.2 also ran the warm forward solves faster on this CPU. The small
guide took 0.244 s versus 0.493 s with 0.12.1. The medium guide took
5.463 s versus 7.481 s. The small-grid measurements are medians across
three processes per version. The medium case used one process per version.
Both versions used the same Meep solver code.

As a control, I toggled `JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS` on JAX 0.12.1
in four fresh processes (on, off, off, on). Warm medians of five small
solves stayed between 0.463 and 0.470 s. This setting did not explain
the difference.

### Reproducing the M3 checks

Use a separate Python 3.12 environment with the rebuilt double-precision
Meep extension. Set `MEEP_SRC` to the matching Meep checkout for the test
suite. Set `device=cpu` to repeat the JAX CPU controls. The
sweep and gradient read the saved native results for the small and medium
cases. For the native timing baseline, run the guide driver with the
single-precision Meep extension.

```sh
python -m pip install 'jax==0.12.1' 'jax-graft==0.0.5' psutil
device=mtl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export JAX_PLATFORMS="$device" JAX_ENABLE_X64=0
export PYTHONPATH="${MEEP_SRC:?Set MEEP_SRC to your Meep checkout}/python/tests${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest -v test_jax_backend
python python/examples/benchmark_jax_gradient.py --device "$device" --single --case small
python python/examples/benchmark_jax_sweep.py --device "$device" --single --case small
for grid in small medium refined large; do
    python python/examples/benchmark_jax.py --device "$device" --case "$grid"
done
```

## Device calculations on the Apple M3 CPU

The reference was serial double-precision Meep built from 75a4bbf with the
new Python binding. JAX 0.6.2 used the CPU. Relative L2 error is the largest
across monitors. The bend and straight cases compare four 100-frequency flux
spectra. The ring compares complex Ez and Hy along a line. The six-hole
waveguide cavity uses the full domain and compares 500 frequencies.
Native Meep chooses the stop time, then JAX uses the same fixed step count.

| Case | Steps | Native solve (s) | Warm JAX FP32 (s) | FP32 error | FP64 error |
|---|---:|---:|---:|---:|---:|
| Straight guide | 4,002 | 0.460 | 0.659 | 1.21e-6 | 2.20e-15 |
| Bend | 6,003 | 0.672 | 1.119 | 2.80e-6 | 3.35e-15 |
| Ring | 4,000 | 0.328 | 0.426 | 2.54e-7 | 4.15e-15 |
| Cavity | 10,005 | 1.708 | 2.898 | 1.63e-6 | 1.25e-14 |

Native Meep was faster for these four 2D CPU cases. For the small 3D guide
the warm JAX CPU median was 0.226 s versus 0.874 s for native Meep.
JAX setup plus the first solve took 0.730 s. Precision and CPU threading
differ, so these numbers measure the two configurations as run.

## Setup cost on the M3

These are medians of three preparations per implementation, alternating
order on the same serial double-precision Meep 1.35 build. Timing includes
initialization, coefficient extraction and transfer of inverse permittivity
to the JAX CPU device, with synchronization. It excludes JIT compilation.
The previous adapter was commit 466d51a with meep-gpu 1.0.1. Both versions
used the same local Python extension compiled without optimization.

| Grid | Previous adapter (s) | Native extraction (s) | Speedup |
|---|---:|---:|---:|
| 64 × 40 × 32 | 0.305 | 0.065 | 4.71× |
| 128 × 80 × 64 | 1.181 | 0.464 | 2.55× |
| 256 × 256 × 64 | 5.969 | 2.691 | 2.22× |

## 3D oxide-clad strip

The high-index strip is 11/16 units wide and 5/16 thick with core index
3.48, cladding index 1.44 and a 6/16-unit PML. An Ey pulse excites the
guide. Each run records a three-frequency flux spectrum. The refined
case doubles resolution in each dimension on the small device and
doubles the number of steps. Medium and large increase the physical
extent at the original resolution.

Native times below are single measurements on the Apple M3 CPU using the
same source revision, with separate single- and double-precision builds.
They exclude setup. A separate build was running during part of the
double-precision measurements. Treat them as indicative timings.

| Case | Grid | Resolution | Steps | Native FP32 (s) | Native FP64 (s) |
|---|---|---:|---:|---:|---:|
| Small | 64 × 40 × 32 | 16 | 600 | 0.874 | 1.077 |
| Medium | 128 × 80 × 64 | 16 | 1,000 | 5.218 | 8.520 |
| Large | 256 × 256 × 64 | 16 | 1,000 | 28.462 | 48.332 |
| Refined | 128 × 80 × 64 | 32 | 1,200 | 7.712 | 12.518 |

### RTX 3090 on Linux

The GPU run used JAX 0.6.2 with CUDA 12 and float32 fields, a rebuilt
Python extension linked to serial double-precision Meep 1.35, and a 64 MiB
process stack limit. The measurements below used a fresh process per
case and a compact runner with the same geometry, steps and timing
boundaries as the script. The Mac references were compared offline.
The first total includes setup, JIT compilation, the solve and flux
readback. It excludes interpreter startup, imports and device discovery.
Warm time is the median of three more solves on the prepared plan.

| Case | Setup (s) | First total (s) | Warm (s) | Flux error vs FP64 | M3 FP32 / GPU warm |
|---|---:|---:|---:|---:|---:|
| Small | 0.157 | 0.834 | 0.0231 | 1.88e-7 | 37.8× |
| Medium | 1.017 | 1.965 | 0.1984 | 3.23e-7 | 26.3× |
| Large | 6.360 | 8.414 | 1.3223 | 7.34e-7 | 21.5× |
| Refined | 1.113 | 2.097 | 0.2383 | 4.49e-7 | 32.4× |

The last column compares solve times on different machines. For a single
large simulation, including both setups gives (2.258 + 28.462) / 8.414 =
3.65×. Reusing a plan makes the largest difference on repeated runs.

At the time of this earlier comparison, all 19 backend tests and four subtests passed on this GPU with JAX x64
enabled. Running the four cases again in one process with x64 enabled and
float32 fields gave the same flux values and warm medians of 0.0234,
0.2002, 1.3199 and 0.2474 seconds. A previous 3090 host segfaulted while
entering the large case after two successful solves. Changing both the
host and stack limit prevents attributing the failure to either one.
A 4090 attempt timed out during dependency installation and yielded no
measurements for this revision.

## Refinement and memory checks

At normal incidence the analytic power transmission of a vacuum-clad slab
(index 2, thickness 0.5, frequency 0.7) is 0.662785. The test divides the
transmitted flux by a vacuum run at the same resolution. Moving the slab
by half a cell places its interfaces between Ez samples on every grid.

| Pixels per unit | JAX transmission | Absolute error |
|---:|---:|---:|
| 8 | 0.536706 | 0.126079 |
| 16 | 0.633353 | 0.029432 |
| 32 | 0.655573 | 0.007212 |

The error fell by factors of 4.28 and 4.08 on the M3. This is a check of
one aligned interface problem. It does not establish an order of convergence
for curved geometry.

For the large guide, the median peak allocation traced by Python during
plan creation fell from 144.1 to 48.1 MiB (three fresh processes per build
on the M3 CPU, serial double Meep, float32 plan). The native binding now
fills the three diagonal arrays in place at the requested precision. The
96 MiB difference matches the size of three temporary double grids. This
measurement excludes geometry initialization and GPU memory.

To repeat the allocation check, rebuild the binding for each revision
(941f2b0 and 0b03641) and use the same benchmark script for both.

```sh
PYTHONPATH="python/examples${PYTHONPATH:+:$PYTHONPATH}" python - <<'PY'
import tracemalloc
import benchmark_jax as b

sim = b.build("large")
sim.init_sim()
tracemalloc.start()
plan = b.jax_backend.Plan(sim, 1000, b.jax.devices("cpu")[0], b.np.float32)
plan.inverse_epsilon.block_until_ready()
print(tracemalloc.get_traced_memory()[1] / 2**20, "MiB")
PY
```

## CUDA stress and sweep checks

Run each command in a fresh process. The stress script records the stack
limit and last phase reached, checks the requested device, and compares
repeated flux values. Use the reference benchmark above for accuracy.
The optional sweep scales the entire diagonal inverse permittivity map by
0.99, 1.00 and 1.01. It compares the three-bin results from sequential
and batched execution and reports XLA's compiled temporary buffer estimate.

```sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1
python -u python/examples/stress_jax.py --sweep large
(ulimit -s 65536 && python -u python/examples/stress_jax.py --sweep large)
JAX_ENABLE_X64=0 python -u python/examples/stress_jax.py --case large --sweep large
```

### RTX 3090 rerun at 0b03641

The [raw timings and flux](jax-stress.jsonl) come from a separate RTX 3090
running Linux, PyMeep 1.35.0 with the rebuilt binding, JAX 0.6.2 and float32
fields. The first two processes ran the four cases with the default 8 MiB
stack, the third with 64 MiB. The fourth ran only the large case with JAX
x64 disabled. All four processes exited successfully. The GPU suite then passed all 20
tests and four subtests in 31.79 s. The original failing machine was unavailable.

The table covers the three full sequences. Each process timed one cold
solve and three further solves per case. First total includes plan setup,
compilation, stepping and flux readback. Warm time is the median of nine
synchronized solves. Error compares each process's final flux vector with
the serial double-precision M3 reference.

| Grid | Steps | Median first total (s) | Warm (s) | Max relative L2 |
|---|---:|---:|---:|---:|
| 64 × 40 × 32 | 600 | 0.94 | 0.0268 | 1.89e-7 |
| 128 × 80 × 64 | 1,000 | 2.08 | 0.203 | 3.23e-7 |
| 256 × 256 × 64 | 1,000 | 9.16 | 1.332 | 7.35e-7 |
| 128 × 80 × 64 at double resolution | 1,200 | 2.15 | 0.242 | 4.50e-7 |

For three designs on the largest grid, the median second call across
these processes took 3.98 s with `lax.map` and 4.08 s with `vmap`.
The compiled temporary buffers were 416 and 1,248 MiB respectively.
Both methods returned identical center-frequency flux for all three
designs. This result favors sequential evaluation on this grid. Smaller
grids or other devices may benefit from batching.

## Native Meep without JAX

On the M3 CPU, I built serial double-precision Meep from 75a4bbf and
83f5aeb with the same compiler and dependencies. The follow-up at a46d591
changes only the optional Python module, its tests and documentation.
Each process loaded its own build and checked that Python could not find
JAX. I alternated the launch order and discarded one warm-up pair per
session. The table gives medians across 36 pairs (12 and 24).

| Measurement | Upstream | Branch |
|---|---:|---:|
| Import Meep (ms) | 499.27 | 508.53 |
| Initialize grid and flux monitor (ms) | 12.65 | 12.69 |
| Run 600 steps (ms) | 39.37 | 39.38 |
| Peak RSS after import (MiB) | 121.06 | 121.23 |
| Peak RSS after solve (MiB) | 121.16 | 121.28 |

The case used the test cylinder at resolution 30 (150 × 120), with the
x-normal flux monitor only and decimation 1. Every process produced the
same three flux values. Import times varied more than stepping times.
The interquartile ranges were 492–507 ms upstream and 496–526 ms on the
branch. These measurements cannot exclude a small import overhead.

## Stretched PML and partial-axis updates at a46d591

The periodic cylinder regression uses a stretch of 1.25 and an asymptotic
reflection of exp(−16). Halfway through the layer, the two PML coefficients
are 1 and 1.25. Checking only the first incorrectly disabled the update.
Against native double-precision Meep, relative L2 flux errors on the two
planes fell from 1.12% and 2.93% at 83f5aeb to 1.34e-7 and 5.80e-8 with
float32 JAX on the M3 CPU.

For timing, I used the ordinary periodic cylinder with x-only PML at
resolution 48 (240 × 192, 600 steps) and the 3D guides above. Both versions
ran in the same process with JAX 0.6.2 in double precision. I synchronized
each solve, excluded compilation, alternated order and compared all returned
arrays on the first run. Temporary storage comes from the compiled executable's
memory analysis and excludes inputs, outputs and runtime allocations.

| Device and case | 83f5aeb median (ms) | a46d591 median (ms) | Temporary storage before → after (MiB) |
|---|---:|---:|---:|
| M3 CPU, periodic | 104.39 | 57.07 | 4.23 → 2.82 |
| M3 CPU, small | 513.42 | 511.39 | 15.63 → 15.63 |
| RTX 3090, periodic | 29.70 | 21.04 | 3.17 → 2.12 |
| RTX 3090, small | 44.32 | 44.25 | 11.88 → 11.88 |
| RTX 3090, medium | 429.61 | 437.88 | 95.01 → 95.01 |
| RTX 3090, large | 2839.85 | 2863.22 | 672.01 → 672.01 |

The 12 CPU repeats and five GPU repeats per version show a benefit for
the x-only PML case. On the 3D guides all axes have PML. GPU times changed
by under 2% in either direction, with the medium and large cases slower.
The maximum absolute difference across returned arrays was zero for each
before/after pair. This checks consistency between revisions. The separate
native comparisons above check accuracy.

## Flux-only sweeps at bcd732c

The [sweep benchmark](python/examples/benchmark_jax_sweep.py) changes diagonal
inverse permittivity inside the guide without rebuilding the mesh. It scales
the middle half of the guide along x, eight cells across and two cells high,
from 0.98 to 1.02 in 100 evenly spaced samples. Each solve starts at zero.
Timings include the material update and reading three flux bins back to
the host. They exclude preparation, the first compilation and validation.

Run each case in a fresh process with double-precision Meep, JAX 0.6.2
and psutil. Use `--device cpu` for the Mac run.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
for size in small medium; do
    JAX_LOG_COMPILES=1 python python/examples/benchmark_jax_sweep.py \
        --device gpu --case "$size" 2>"$size.log"
    grep -c 'Finished XLA compilation of jit(flux)' "$size.log"
done
```

The benchmark records process RSS and, when available, the JAX device
allocator's live bytes after warm-up and every ten designs. These samples
can reveal persistent growth. They exclude transient peaks between samples.

| Device | Grid | Steps | 100 designs | Median per design | Process RSS range (MiB) | Live GPU memory between solves (MiB) |
|---|---|---:|---:|---:|---:|---:|
| M3 CPU | 64 × 40 × 32 | 600 | 48.72 s | 475.65 ms | 299.16–318.05 | — |
| RTX 3090 | 64 × 40 × 32 | 600 | 4.46 s | 44.58 ms | 828.86–828.89 | 2.00 |
| RTX 3090 | 128 × 80 × 64 | 1,000 | 44.16 s | 441.85 ms | 891.77–891.78 | 16.00 |

In all [three runs](jax-sweep.jsonl), JAX traced and compiled the flux
function once. On the M3, RSS stabilized by design 10. On the GPU, live
device bytes stayed constant across all 11 samples. The unmodified guide
produced identical spectra before and after each sweep. At designs 1, 50
and 100, all three bins matched a full-output JAX solve exactly. These
are repeatability and output-selection checks.

### Independent 3D material checks

I rebuilt the native guide for samples 1, 50 and 100 of the sweep and for
two small perturbations around the unmodified guide. A point-sampled
material block changes the same Yee sites as the array update. Moving
the patch faces a quarter cell from the grid lines puts them between
integer and half-integer sites. The outer guide keeps its original
subpixel smoothing.

On the M3 CPU, I compared the three-bin flux vector from each independent
native solve with the corresponding JAX result in double precision. The
maximum relative L2 error was 1.63e-15 on the small guide and 4.80e-15
on the medium guide. The center-frequency flux changed by 1.89% and
7.44%, respectively, from sample 1 to sample 100.

For a separate derivative check I used the center-frequency flux at
scales 1 ± 1e-5. The native centered differences were 0.3903032890
(small) and 0.2426415927 (medium). These derivatives are with respect
to the fractional change in diagonal inverse permittivity in the patch.

The [native and JAX flux vectors](jax-sweep-native.jsonl) include all
ten comparisons. Run the checks with the same environment as the sweep.

```sh
for size in small medium; do
    python python/examples/benchmark_jax_sweep.py --check-native --case "$size"
done
```

## Memory and time for a 3D flux gradient

I compared the original block checkpoints at bcd732c with grouped
checkpoints at f8734f9 on the same RTX 3090. Both runs used the updated
binding, Meep 1.35.0, JAX 0.6.2 and double precision. The objective is
the center-frequency flux after 1,000 steps. Its gradient has one entry
per diagonal inverse permittivity component per Yee site.

Each case ran in a fresh process. Times are medians of three synchronized
calls after compilation and warm-up. The arrays stayed on the GPU.
Peak memory is the JAX allocator's high-water mark through the timed
calls, including the inputs and outputs. The compiler's temporary storage
estimate excludes inputs, outputs and other allocations.

| Grid and checkpoints | Flux (s) | Flux and gradient (s) | Peak JAX allocation for gradient (GiB) | Estimated gradient temporaries (GiB) |
|---|---:|---:|---:|---:|
| Medium, original | 0.486 | 2.11 | 4.50 | 4.47 |
| Medium, grouped | 0.485 | 2.63 | 2.14 | 2.11 |
| Large, original | — | — | — | 28.62 |
| Large, grouped | 2.951 | 15.74 | 13.78 | 13.53 |

The medium gradient used 52% less peak memory and took 25% longer.
Grouping checkpoints recomputes more steps during the backward pass.
The directional derivative of the medium guide was 0.2426415881 with
both versions. Its relative difference from the independently rebuilt
native simulations above was 1.91e-8. The large original gradient was
only compiled because its estimated temporaries exceeded the 24 GiB card.
On the large guide the grouped gradient agreed with a centered finite
difference of JAX forward solves to 1.02e-10 relative error along the
same patch perturbation. The [raw GPU measurements](jax-gradient.jsonl)
include the derivative and finite difference for each executed case.

Use the [gradient driver](python/examples/benchmark_jax_gradient.py)
with the same environment as the sweep. Add `--compile-only` to check
the temporary storage estimate before running a large case.

```sh
python python/examples/benchmark_jax_gradient.py --device gpu --case medium
python python/examples/benchmark_jax_gradient.py --device gpu --case large
```

## 3D grid, run-time and PML convergence

The small oxide-clad guide has a 4 × 2.5 × 2 cell including the absorbing
layers. The core, current source and flux plane have fixed physical dimensions
and positions. The table shows outgoing flux at three frequencies in Meep
units. It uses a point current and a finite monitor aperture. These flux
values depend on source strength and are unnormalized.

Both solvers used double precision on the M3 CPU with Meep 1.37.0-beta,
the rebuilt Python binding and JAX 0.6.2. Native Meep accumulated flux at
every step and recorded the same monitor at times 18.75, 37.5, 56.25 and 75.
At each grid spacing the Courant factor was 0.5. Halving the spacing doubles
the step count for the same physical duration. JAX was run independently at
18.75 for every configuration, and also at 75 for the 32-cell grid with the
original PML.

### Grid refinement at time 75

| Cells per unit | Flux at 0.60 | Flux at 0.65 | Flux at 0.70 | Largest change from time 56.25 to 75 |
|---:|---:|---:|---:|---:|
| 16 | 0.482833 | 0.807023 | 0.765293 | 0.0372% |
| 24 | 0.487112 | 0.815903 | 0.761525 | 0.0621% |
| 32 | 0.485812 | 0.810838 | 0.752073 | 0.0046% |
| 40 | 0.484867 | 0.807404 | 0.745419 | 0.0219% |
| 48 | 0.482819 | 0.802698 | 0.740689 | 0.0035% |

Going from 40 to 48 cells per unit changed the flux by -0.422%, -0.583%, -0.635% at the three frequencies.

### Absorbing-layer thickness at 32 cells per unit and time 75

The source, core width and thickness, and monitor keep their original
coordinates. The outer cell expands to accommodate thicker PML on each side,
keeping the inner faces of the PML fixed.

| PML thickness | Flux at 0.60 | Flux at 0.65 | Flux at 0.70 | Largest change from time 56.25 to 75 |
|---:|---:|---:|---:|---:|
| 0.375 | 0.485812 | 0.810838 | 0.752073 | 0.0046% |
| 0.5625 | 0.485930 | 0.810933 | 0.751990 | 0.0077% |
| 0.75 | 0.485954 | 0.810949 | 0.751963 | 0.0083% |

Increasing PML thickness from 0.375 to 0.75 changed the flux by +0.029%, +0.014%, -0.015% at the three frequencies.

The largest same-grid relative L2 flux difference was 4.01e-15 over the eight paired solves.

The [raw flux values](guide-refinement.jsonl) and
[driver](python/examples/benchmark_jax_refinement.py) are included here.
Reproduce the study with

```sh
export JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for r in 16 24 40 48; do
    python python/examples/benchmark_jax_refinement.py --resolution "$r" --output "r$r.jsonl"
done
python python/examples/benchmark_jax_refinement.py --resolution 32 --jax-times 18.75 75 --output r32.jsonl
for p in 0.5625 0.75; do
    python python/examples/benchmark_jax_refinement.py --resolution 32 --pml "$p" --output "pml$p.jsonl"
done
```
