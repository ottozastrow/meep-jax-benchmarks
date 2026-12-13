"""Measure one backend revision per process, including gradient memory."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
from benchmark_jax import GUIDES, build

import meep as mp


def dispersive_guide():
    core = mp.Medium(
        epsilon=3,
        E_susceptibilities=[
            mp.LorentzianSusceptibility(frequency=1.34, sigma=0.9, gamma=0.07),
            mp.DrudeSusceptibility(frequency=0.35, sigma=0.7, gamma=0.12),
        ],
    )
    sim = mp.Simulation(
        cell_size=mp.Vector3(4, 2.5, 2),
        resolution=20,
        Courant=0.4,
        default_material=mp.Medium(index=1.44),
        boundary_layers=[mp.PML(0.4)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, 0.5, 0.22), material=core)],
        sources=[
            mp.Source(
                mp.GaussianSource(1 / 1.55, fwidth=0.48, cutoff=2),
                mp.Ey,
                mp.Vector3(-1.25),
            )
        ],
    )
    sim.add_flux(
        1 / 1.55,
        0.05,
        3,
        mp.FluxRegion(center=mp.Vector3(1.2), size=mp.Vector3(0, 1.25, 1)),
        decimation_factor=2,
    )
    return sim


def measure(case, steps, stop, platform, gradient, repeats, save_gradient):
    import jax

    from meep import jax_backend

    device = jax.devices(platform)[0]
    sim = dispersive_guide() if case == "dispersive" else build(case)
    kwargs = {}
    if stop != "fixed":
        monitor = sim.dft_objects[0]
        rule = (
            mp.stop_when_dft_decayed(tol=1e-4, minimum_run_time=12)
            if stop == "dft"
            else mp.stop_when_flux_decayed(monitor, tol=1e-4, minimum_run_time=12)
        )
        kwargs["until_after_sources"] = rule

    start = perf_counter()
    plan = jax_backend.prepare(sim, steps, device=device, dtype=np.float64, **kwargs)
    base = plan.inverse_epsilon.block_until_ready()
    setup = perf_counter() - start
    sim.reset_meep()
    times = []
    for trial in range(repeats + 1):
        start = perf_counter()
        result = jax.block_until_ready(plan.run())
        current = np.asarray(result.flux[0])
        times.append(perf_counter() - start)
        if result.electric.device != device or not np.all(np.isfinite(current)):
            raise RuntimeError("Invalid result or wrong device")
        count = int(getattr(result, "steps", steps))
        if stop != "fixed" and (not result.converged or count >= steps):
            raise RuntimeError(f"{stop} did not stop before the cap of {steps} steps")
        if trial == 0:
            n, flux = count, current
        else:
            if count != n:
                raise RuntimeError(f"Repeat stopped at step {count}, expected {n}")
            np.testing.assert_allclose(current, flux, rtol=1e-9, atol=1e-12)
        del result

    row = {
        "case": case,
        "grid": plan.shape,
        "stop": stop,
        "cap": steps,
        "steps": n,
        "device": device.device_kind,
        "jax": jax.__version__,
        "dtype": base.dtype.name,
        "meep": mp.__version__,
        "flux": flux.tolist(),
        "setup_s": setup,
        "first_total_s": setup + times[0],
        "warm_s": times[1:],
        "warm_median_s": median(times[1:]),
    }
    if gradient:

        def objective(inverse):
            return plan.run(inverse).flux[0][1]

        compiled = jax.jit(jax.value_and_grad(objective)).lower(base).compile()
        row["gradient_temp_bytes"] = compiled.memory_analysis().temp_size_in_bytes
        times = []
        for _ in range(repeats + 1):
            start = perf_counter()
            value, grad = jax.block_until_ready(compiled(base))
            times.append(perf_counter() - start)
            if grad.device != device:
                raise RuntimeError("Gradient on wrong device")
            if len(times) <= repeats:
                del grad
        row["gradient_s"] = times[1:]
        row["gradient_median_s"] = median(times[1:])
        stats = device.memory_stats() or {}
        row["peak_bytes"] = stats.get("peak_bytes_in_use")
        np.testing.assert_allclose(value, flux[1], rtol=1e-9, atol=1e-12)
        norm = float(jax.numpy.linalg.norm(grad))
        if not np.isfinite(norm) or norm == 0:
            raise RuntimeError(f"Invalid gradient norm {norm} for {case} at step {n}")
        row["gradient_norm"] = norm
        if save_gradient:
            np.save(save_gradient, np.asarray(grad))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[*GUIDES, "dispersive"])
    parser.add_argument("steps", type=int)
    parser.add_argument("--stop", choices=["fixed", "dft", "flux"], default="fixed")
    parser.add_argument("--platform", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--gradient", action="store_true")
    parser.add_argument(
        "--save-gradient", metavar="PATH", help="Save the gradient after timing"
    )
    parser.add_argument("--repeats", type=int, default=3)
    opts = parser.parse_args()
    if opts.save_gradient:
        opts.gradient = True
    if opts.repeats < 1:
        parser.error("--repeats must be positive")
    mp.verbosity(0)
    print(json.dumps(measure(**vars(opts)), allow_nan=False), flush=True)
