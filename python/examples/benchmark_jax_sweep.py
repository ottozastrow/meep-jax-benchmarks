import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
import psutil
from benchmark_jax import GUIDES, build

import meep as mp
from meep import jax_backend


def core_slice(shape):
    x, y, z = (n // 2 for n in shape)
    return np.s_[:, x - x // 2 : x + x // 2, y - 4 : y + 4, z - 1 : z + 1]


def native_reference(case):
    if case not in ("small", "medium"):
        return None
    path = Path(__file__).resolve().parents[2] / "jax-sweep-native.jsonl"
    for line in path.read_text().splitlines():
        data = json.loads(line)
        if data["case"] == case:
            return data
    raise ValueError(f"Missing native reference for {case} in {path}")


def verify_native(case, plan):
    # A point-sampled material function leaves the guide's original interface
    # smoothing intact. The quarter-cell shift places the patch faces between
    # the integer and half-integer Yee coordinates of all three components.
    dx = 1 / GUIDES[case][3]
    core = core_slice(plan.shape)
    base = plan.inverse_epsilon
    flux = jax.jit(lambda scale: plan.run(base.at[core].multiply(scale)).flux[0])
    h = 1e-5
    results = []
    for scale in [*np.linspace(0.98, 1.02, 100)[[0, 49, 99]], 1 - h, 1 + h]:
        sim = build(case)
        material = mp.Medium(epsilon=3.48**2 / scale)
        sim.geometry.append(
            mp.Block(
                center=mp.Vector3(-dx / 4, -dx / 4, -dx / 4),
                size=mp.Vector3(plan.shape[0] * dx / 2, 8 * dx, 2 * dx),
                material=lambda p, mat=material: mat,
            )
        )
        sim.run(until=lambda s: s.timestep() >= plan.steps)
        ref = np.array(mp.get_fluxes(sim.dft_objects[0]))
        sim.reset_meep()
        actual = np.asarray(flux(np.float64(scale)))
        np.testing.assert_allclose(actual, ref, rtol=1e-10, atol=1e-14)
        error = np.linalg.norm(actual - ref) / np.linalg.norm(ref)
        results.append(
            {
                "scale": scale,
                "native": ref.tolist(),
                "jax": actual.tolist(),
                "error": error,
            }
        )
    slope = (results[-1]["native"][1] - results[-2]["native"][1]) / (2 * h)
    print(json.dumps({"case": case, "native_slope": slope, "samples": results}))


def sweep(case, platform, check_native=False, dtype=np.float64):
    device = jax.devices(platform)[0]
    sim = build(case)
    plan = jax_backend.prepare(sim, GUIDES[case][-1], dtype=dtype, device=device)
    sim.reset_meep()
    if check_native:
        return verify_native(case, plan)
    core = core_slice(plan.shape)
    base = plan.inverse_epsilon
    scales = np.linspace(0.98, 1.02, 100, dtype=dtype)
    traces = 0

    @jax.jit
    def flux(inv, scale):
        nonlocal traces
        traces += 1
        return plan.run(inv.at[core].multiply(scale)).flux[0]

    def run(scale):
        result = flux(base, scale)
        if result.device != device:
            raise RuntimeError(f"Expected {device}, got {result.device}")
        return np.asarray(result)

    baseline = run(dtype(1))
    process = psutil.Process()
    samples, gpu_samples, times, spectra = [], [], [], []

    def sample_memory():
        samples.append(round(process.memory_info().rss / 2**20, 2))
        stats = device.memory_stats() if platform != "mtl" else None
        if stats and "bytes_in_use" in stats:
            gpu_samples.append(round(stats["bytes_in_use"] / 2**20, 2))

    for i, scale in enumerate(scales):
        if i % 10 == 0:
            sample_memory()
        start = perf_counter()
        spectra.append(run(scale))
        times.append(perf_counter() - start)
    sample_memory()
    replay = run(dtype(1))
    np.testing.assert_allclose(replay, baseline, rtol=1e-12, atol=1e-15)
    assert np.isfinite(spectra).all() and np.ptp(spectra, axis=0).max() > 0
    assert traces == 1, traces

    errors, native_errors = [], []
    native = native_reference(case)
    rtol = 3e-4 if dtype == np.float32 else 1e-10
    for j, i in enumerate((0, 49, 99)):
        reference = np.asarray(plan.run(base.at[core].multiply(scales[i])).flux[0])
        np.testing.assert_allclose(spectra[i], reference, rtol=rtol, atol=1e-15)
        errors.append(float(np.max(np.abs(spectra[i] - reference))))
        if native:
            sample = native["samples"][j]
            np.testing.assert_equal(scales[i], dtype(sample["scale"]))
            ref = np.array(sample["native"])
            np.testing.assert_allclose(spectra[i], ref, rtol=rtol, atol=1e-14)
            native_errors.append(np.linalg.norm(spectra[i] - ref) / np.linalg.norm(ref))
    print(
        json.dumps(
            {
                "case": case,
                "device": device.device_kind,
                "jax": jax.__version__,
                "dtype": np.dtype(dtype).name,
                "native_relative_l2": native_errors,
                "designs": len(scales),
                "traces": traces,
                "seconds": sum(times),
                "median_ms": np.median(times) * 1000,
                "rss_mib": samples,
                "device_mib": gpu_samples,
                "replay_max_abs": float(np.max(np.abs(replay - baseline))),
                "full_max_abs": max(errors),
                "flux_range": np.ptp(spectra, axis=0).tolist(),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=GUIDES, default="small")
    parser.add_argument("--device", choices=("cpu", "gpu", "mtl"), default="cpu")
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--check-native", action="store_true")
    args = parser.parse_args()
    mp.verbosity(0)
    dtype = np.float32 if args.single or args.device == "mtl" else np.float64
    if args.check_native and dtype == np.float32:
        parser.error("Regenerating native references requires double precision")
    sweep(args.case, args.device, args.check_native, dtype)
