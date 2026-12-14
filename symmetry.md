# Complex fields and mirror symmetry on NVIDIA GeForce RTX 3090 Ti

[Meep revision b31c0e4](https://github.com/ottozastrow/meep-jax/tree/b31c0e4d1bf99a97576777e68e752634b94b822a) · [Benchmark script](python/examples/benchmark_jax_symmetry.py) · [All five samples and flux values](symmetry.jsonl)

With two mirrors the larger strip ran 2.01× as fast as the full grid and used 66% less compiler-estimated buffer space. The speedup depends on the grid and the cost of updating its boundaries.

| Pixels per unit | Mirrors | Allocated grid | Steps | Warm median (s) | Speedup vs. full grid | Buffers (MB) | Flux relative L2 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 20 | 0 | 128 × 80 × 64 | 1,000 | 0.1570 | 1.00× | 60.6 | 0 |
| 20 | 1 | 128 × 42 × 64 | 1,000 | 0.1408 | 1.11× | 40.2 | 2.2e-08 |
| 20 | 2 | 128 × 42 × 34 | 1,000 | 0.0949 | 1.65× | 22.8 | 9.2e-08 |
| 40 | 0 | 256 × 160 × 128 | 2,000 | 2.3893 | 1.00× | 483.5 | 0 |
| 40 | 1 | 256 × 82 × 128 | 2,000 | 2.2180 | 1.08× | 323.1 | 9.1e-08 |
| 40 | 2 | 256 × 82 × 66 | 2,000 | 1.1884 | 2.01× | 166.7 | 8.8e-08 |

The cell measures 6.4 × 4 × 3.2 and contains a straight index-2 strip with a 0.6 × 0.4 cross section. A centered Ey pulse travels along the strip toward a plane perpendicular to x. We integrate power at three frequencies with PML on every face. The first mirror is odd in y and the second is even in z. The allocated shape includes the extra boundary samples used for each reduced axis.

Each row is the median of five synchronized float32 JAX solves after compilation and one warm-up. Setup, compilation and host readback are excluded. Speedup divides the full-grid median by the reduced-grid median at the same resolution. Flux error compares the three powers with the full-grid GPU result at the same resolution. It measures agreement under symmetry reduction. Physical convergence requires a separate grid study.

Buffers are XLA's argument, output and temporary bytes less aliasing, in decimal MB. Peak GPU memory can differ because of allocator behavior and other runtime costs.

## Checks against native Meep

All 41 JAX backend tests passed with CUDA. The added comparisons reuse Meep’s Gaussian beam, photonic crystal cavity and periodic waveguide setups. They compare a complex beam field map, 500 cavity transmission values and the stopping step, and three complex Fourier fields at a nonzero wavevector. The periodic test checks the fields before harmonic inversion. Another test checks that two equivalent flux regions combine into one and give the same decay step as native Meep.

The 14 original tests in the five modules below passed separately through native Meep. Four backend tests also passed with JAX double precision disabled. As a separate check, the mirrored flux and 3D mirror tests both passed through four consecutive runs in one process with garbage collection between runs.

### Complex fields and gradients

[Six double-precision comparisons](python/examples/check_jax_periodic.py) covered a 3D anisotropic dispersive block with a nonzero wavevector on all axes, a mirrored off-axis monitor, two representations of out-of-plane propagation in 2D and both signs of a wavevector across a full period. At matching step counts, the largest relative L2 difference across the native and JAX complex Fourier fields was 4.98e-15. For the off-axis monitor, native Meep replayed JAX's 627 steps. This comparison tests field agreement at that time.

A separate 211-step calculation varied permittivity in a mirrored periodic cell. JAX differentiated a flux value with respect to permittivity and returned 1.20634033159. A central difference from native Meep at ε = 2 ± 1e-5 gave 1.20634033181, a relative difference of 1.79e-10.

## Reproduction

Build the linked Meep revision with double precision, serial Python bindings and MPB. Set MEEP_SRC to that checkout and make the built libraries available to the Python extension. This run used Python 3.12, NumPy 2.2 and JAX 0.12.1 with CUDA 12. From the benchmark repository run

```sh
ulimit -s 65536
export PYTHONPATH="$MEEP_SRC/python:$MEEP_SRC/python/tests"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python -m unittest -v test_jax_backend
python -m unittest -v test_gaussianbeam test_holey_wvg_cavity test_bend_flux test_holey_wvg_bands test_dft_fields
JAX_ENABLE_X64=0 python -m unittest -v test_jax_backend.TestJax.test_bloch test_jax_backend.TestJax.test_upstream_bands test_jax_backend.TestJax.test_mirror_flux_decay test_jax_backend.TestJax.test_mirrors_3d
python python/examples/check_jax_periodic.py
python python/examples/benchmark_jax_symmetry.py
```
