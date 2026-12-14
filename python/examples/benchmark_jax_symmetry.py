"""Compare the same symmetric strip with zero, one and two reduced axes."""

import json
from time import perf_counter

import jax
import meep as mp
import numpy as np
from meep import jax_backend as backend


def strip(resolution, mirrors):
    sim = mp.Simulation(
        resolution=resolution,
        cell_size=mp.Vector3(6.4, 4, 3.2),
        boundary_layers=[mp.PML(0.6)],
        geometry=[
            mp.Block(size=mp.Vector3(mp.inf, 0.6, 0.4), material=mp.Medium(index=2))
        ],
        sources=[
            mp.Source(
                mp.GaussianSource(0.65, fwidth=0.23, cutoff=3), mp.Ey, mp.Vector3(-1.6)
            )
        ],
        symmetries=[mp.Mirror(mp.Y, phase=-1), mp.Mirror(mp.Z)][:mirrors],
    )
    sim.add_flux(
        0.65,
        0.1,
        3,
        mp.FluxRegion(center=mp.Vector3(1.6), size=mp.Vector3(0, 2, 1.6)),
        decimation_factor=1,
    )
    return sim


def measure(resolution, mirrors, device):
    sim = strip(resolution, mirrors)
    plan = backend.prepare(sim, steps=50 * resolution, device=device)
    sim.reset_meep()
    inv = plan.inverse_epsilon
    execute = jax.jit(lambda material: plan.run(material).flux[0]).lower(inv).compile()
    stats = execute.memory_analysis()
    memory = (
        stats.argument_size_in_bytes
        + stats.output_size_in_bytes
        + stats.temp_size_in_bytes
        - stats.alias_size_in_bytes
    )
    first = execute(inv).block_until_ready()
    if first.device != device or not np.all(np.isfinite(first)) or np.min(first) <= 0:
        raise ValueError("Invalid GPU flux")
    times = []
    for _ in range(5):
        start = perf_counter()
        result = execute(inv).block_until_ready()
        times.append(perf_counter() - start)
        np.testing.assert_allclose(result, first, rtol=1e-6)
    return {
        "resolution": resolution,
        "mirrors": mirrors,
        "shape": plan.shape,
        "steps": plan.steps,
        "compiled_bytes": memory,
        "flux": np.asarray(first).tolist(),
        "seconds": times,
        "median_s": float(np.median(times)),
    }


if __name__ == "__main__":
    mp.verbosity(0)
    device = jax.devices("gpu")[0]
    if jax.default_backend() != "gpu" or "NVIDIA" not in device.device_kind:
        raise RuntimeError("Run with JAX_PLATFORMS=cuda")
    for resolution in (20, 40):
        for mirrors in range(3):
            row = measure(resolution, mirrors, device)
            if mirrors == 0:
                baseline = row
            power = np.asarray(baseline["flux"])
            error = float(np.linalg.norm(row["flux"] - power) / np.linalg.norm(power))
            print(
                json.dumps(
                    dict(
                        device=device.device_kind,
                        jax=jax.__version__,
                        **row,
                        relative_l2=error,
                    )
                ),
                flush=True,
            )
            if error > 5e-4:
                raise ValueError(f"Mirror mismatch {error:g}")
