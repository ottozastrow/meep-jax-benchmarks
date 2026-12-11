"""Replay the 3D CUDA sequence and compare sequential and batched sweeps."""

import argparse
import faulthandler
import resource
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from benchmark_jax import GUIDES, build

import meep as mp
from meep import jax_backend


def sweep(plan, reference):
    def solve(inverse, transform):
        def flux(scale):
            return plan.run(inverse * scale).flux[0]

        scales = jnp.array([0.99, 1, 1.01], dtype=inverse.dtype)
        return transform(flux, scales)

    previous = None
    for transform in (jax.lax.map, lambda f, x: jax.vmap(f)(x)):
        compiled = (
            jax.jit(solve, static_argnums=1)
            .lower(plan.inverse_epsilon, transform)
            .compile()
        )
        print(
            "lax.map" if transform is jax.lax.map else "vmap",
            "temporary bytes",
            compiled.memory_analysis().temp_size_in_bytes,
        )
        for trial in range(2):
            start = perf_counter()
            values = np.asarray(compiled(plan.inverse_epsilon))
            print("trial", trial, perf_counter() - start, values[:, 1])
            np.testing.assert_allclose(values[1], reference, rtol=1e-4, equal_nan=False)
            if previous is not None:
                np.testing.assert_allclose(values, previous, rtol=1e-4, equal_nan=False)
            previous = values


if __name__ == "__main__":
    faulthandler.enable()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--case", choices=GUIDES, action="append")
    parser.add_argument("--sweep", choices=GUIDES)
    args = parser.parse_args()
    mp.verbosity(0)
    device = jax.devices(args.device)[0]
    print(device.device_kind, jax.__version__, "x64", jax.config.x64_enabled)
    print("stack bytes", resource.getrlimit(resource.RLIMIT_STACK))
    for name in args.case or GUIDES:
        print("prepare", name, flush=True)
        sim = build(name)
        try:
            plan = jax_backend.prepare(sim, GUIDES[name][-1], device=device)
            plan.inverse_epsilon.block_until_ready()
        finally:
            sim.reset_meep()
        print("solve", name, flush=True)
        first = None
        for trial in range(4):
            start = perf_counter()
            result = jax.block_until_ready(plan.run())
            if result.electric.device != device:
                raise RuntimeError("Unexpected device")
            flux = np.asarray(result.flux[0])
            if not np.isfinite(flux).all() or not np.linalg.norm(flux):
                raise ValueError("Missing or nonfinite flux")
            print(trial, perf_counter() - start, flux, flush=True)
            if first is not None:
                np.testing.assert_allclose(flux, first, rtol=1e-5, equal_nan=False)
            else:
                first = flux
        if name == args.sweep:
            sweep(plan, flux)
