"""Measure the memory and time for a single-frequency 3D flux gradient."""

import argparse
import json
from statistics import median
from time import perf_counter

import jax
import numpy as np
from benchmark_jax import GUIDES, build
from benchmark_jax_sweep import core_slice, native_reference

import meep as mp
from meep import jax_backend


def measure(case, platform, compile_only, dtype=np.float64):
    device = jax.devices(platform)[0]
    sim = build(case)
    plan = jax_backend.prepare(sim, GUIDES[case][-1], device=device, dtype=dtype)
    sim.reset_meep()
    base = plan.inverse_epsilon

    def flux(inv):
        return plan.run(inv).flux[0][1]

    stats = {
        "case": case,
        "device": device.device_kind,
        "jax": jax.__version__,
        "dtype": base.dtype.name,
    }

    def benchmark(name, func):
        compiled = jax.jit(func).lower(base).compile()
        if platform != "mtl":
            stats[name + "_temp_bytes"] = compiled.memory_analysis().temp_size_in_bytes
        if compile_only:
            return compiled
        jax.block_until_ready(compiled(base))
        times = []
        for _ in range(3):
            start = perf_counter()
            result = jax.block_until_ready(compiled(base))
            times.append(perf_counter() - start)
            del result
        stats[name + "_seconds"] = median(times)
        memory = device.memory_stats() if platform != "mtl" else None
        if memory and "peak_bytes_in_use" in memory:
            stats[name + "_peak_bytes"] = memory["peak_bytes_in_use"]
        return compiled

    forward = benchmark("forward", flux)
    value_and_grad = benchmark("gradient", jax.value_and_grad(flux))
    if compile_only:
        return stats
    value, gradient = value_and_grad(base)
    if value.device != device or gradient.device != device:
        raise RuntimeError(f"Expected flux and gradient on {device}")
    single = dtype == np.float32
    np.testing.assert_allclose(value, forward(base), rtol=3e-4 if single else 1e-11)
    norm = float(jax.numpy.linalg.norm(gradient))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError(f"Invalid gradient norm {norm}")
    # Differentiate the same fractional core perturbation used in the sweep.
    core = core_slice(plan.shape)
    slope = (gradient[core] * base[core]).sum()
    h = 2e-3 if single else 1e-5
    plus = forward(base.at[core].multiply(1 + h))
    minus = forward(base.at[core].multiply(1 - h))
    difference = (plus - minus) / (2 * h)
    np.testing.assert_allclose(
        slope, difference, rtol=0.005 if single else 1e-5, atol=1e-10
    )
    native = native_reference(case)
    if native:
        ref = native["native_slope"]
        np.testing.assert_allclose(slope, ref, rtol=0.002 if single else 1e-5)
        stats.update(
            native_slope=ref, native_relative_error=abs(float(slope) / ref - 1)
        )
    stats.update(
        flux=float(value),
        slope=float(slope),
        finite_difference=float(difference),
        gradient_norm=norm,
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=GUIDES, default="medium")
    parser.add_argument("--device", choices=("cpu", "gpu", "mtl"), default="cpu")
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    mp.verbosity(0)
    dtype = np.float32 if args.single or args.device == "mtl" else np.float64
    print(json.dumps(measure(args.case, args.device, args.compile_only, dtype)))
