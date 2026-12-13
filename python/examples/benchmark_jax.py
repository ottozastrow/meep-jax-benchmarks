"""Compare a fixed physical 3D guide or an upstream fixture to serial Meep."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np

import meep as mp

# The refined case keeps all physical dimensions and the stop time fixed.
GUIDES = {
    "small": (64, 40, 32, 16, 600),
    "medium": (128, 80, 64, 16, 1000),
    "large": (256, 256, 64, 16, 1000),
    "refined": (64, 40, 32, 32, 1200),
}


def guide(x, y, z, resolution, *, decimation_factor=0):
    sim = mp.Simulation(
        cell_size=mp.Vector3(x / 16, y / 16, z / 16),
        resolution=resolution,
        boundary_layers=[mp.PML(6 / 16)],
        default_material=mp.Medium(index=1.44),
        geometry=[
            mp.Block(
                size=mp.Vector3(mp.inf, 11 / 16, 5 / 16), material=mp.Medium(index=3.48)
            )
        ],
        sources=[
            mp.Source(
                mp.GaussianSource(0.65, fwidth=0.5, cutoff=2),
                mp.Ey,
                mp.Vector3((10 - x // 2) / 16),
            )
        ],
    )
    sim.add_flux(
        0.65,
        0.1,
        3,
        mp.FluxRegion(
            center=mp.Vector3((x // 2 - 11) / 16), size=mp.Vector3(0, 1, 0.75)
        ),
        decimation_factor=decimation_factor,
    )
    return sim


def build(name):
    if name in GUIDES:
        return guide(*GUIDES[name][:-1])
    if name in ("straight", "bend"):
        from test_bend_flux import TestBendFlux

        fixture = TestBendFlux()
        fixture.init(no_bend=name == "straight")
        return fixture.sim
    if name == "ring":
        from test_dft_fields import TestDFTFields

        fixture = TestDFTFields()
        sim = fixture.init()
        sim.add_dft_fields(
            [mp.Ez, mp.Hy],
            fixture.fcen,
            0,
            1,
            where=mp.Volume(
                center=mp.Vector3(0.35 * fixture.sxy),
                size=mp.Vector3(y=0.8 * fixture.sxy),
            ),
        )
        return sim
    from test_holey_wvg_cavity import TestHoleyWvgCavity

    fixture = TestHoleyWvgCavity()
    fixture.setUp()
    sim = fixture.sim
    # Retain the full domain because this backend does not reduce symmetries.
    sim.sources = [
        mp.Source(
            mp.GaussianSource(fixture.fcen, fwidth=fixture.df),
            mp.Ey,
            mp.Vector3(fixture.dpml - 0.5 * fixture.sx),
            size=mp.Vector3(0, fixture.w),
        )
    ]
    sim.add_flux(
        fixture.fcen,
        fixture.df,
        fixture.nfreq,
        mp.FluxRegion(
            center=mp.Vector3(0.5 * fixture.sx - fixture.dpml - 0.5),
            size=mp.Vector3(0, 2 * fixture.w),
        ),
        decimation_factor=1,
    )
    return sim


def reference(name):
    sim = build(name)
    try:
        start = perf_counter()
        sim.init_sim()
        ready = perf_counter()
        if name in GUIDES:
            sim.run(until=GUIDES[name][-1] * sim.fields.dt)
            if sim.timestep() != GUIDES[name][-1]:
                raise RuntimeError("Unexpected number of steps")
        elif name == "ring":
            sim.run(until_after_sources=100)
        elif name == "cavity":
            sim.run(
                until_after_sources=mp.stop_when_fields_decayed(
                    50, mp.Ey, mp.Vector3(4.7), 1e-1
                )
            )
        else:
            sim.run(until_after_sources=mp.stop_when_energy_decayed(100, 1e-3))
        if name == "ring":
            values = [
                np.stack(
                    [
                        sim.get_dft_array(sim.dft_objects[0], c, 0)
                        for c in [mp.Ez, mp.Hy]
                    ]
                )
            ]
        else:
            values = [np.asarray(mp.get_fluxes(m)) for m in sim.dft_objects]
        return sim.timestep(), values, ready - start, perf_counter() - ready
    finally:
        sim.reset_meep()


def run(name, device, dtype, repeats, baseline):
    import jax

    from meep import jax_backend

    steps, ref, native_setup, native_solve = baseline
    sim = build(name)
    try:
        start = perf_counter()
        plan = jax_backend.prepare(sim, steps, device=device, dtype=dtype)
        plan.inverse_epsilon.block_until_ready()
        setup = perf_counter() - start
    finally:
        sim.reset_meep()
    times = []
    errors = []
    for _ in range(repeats + 1):
        start = perf_counter()
        result = jax.block_until_ready(plan.run())
        values = (
            [np.asarray(result.dft[0][:, 0])]
            if name == "ring"
            else list(map(np.asarray, result.flux))
        )
        times.append(perf_counter() - start)
        if any(array.device != device for array in jax.tree.leaves(result)):
            raise RuntimeError("Unexpected JAX device")
        for actual, expected in zip(values, ref, strict=True):
            if actual.shape != expected.shape or not np.linalg.norm(expected) > 0:
                raise ValueError("Mismatched shapes or missing reference signal")
            error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
            if not error < (3e-4 if dtype == np.float32 else 1e-9):
                raise ValueError(f"{name} failed with relative L2 error {error}")
            errors.append(error)
    print(
        json.dumps(
            {
                "case": name,
                "grid": plan.shape,
                "steps": steps,
                "device": device.device_kind,
                "jax": jax.__version__,
                "dtype": np.dtype(dtype).name,
                "native_dtype": "float32" if mp.is_single_precision() else "float64",
                "native_setup_s": native_setup,
                "native_solve_s": native_solve,
                "setup_s": setup,
                "first_s": times[0],
                "first_total_s": setup + times[0],
                "warm_s": times[1:],
                "warm_median_s": median(times[1:]),
                "max_relative_l2": max(errors),
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    import jax

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=[*GUIDES, "straight", "bend", "ring", "cavity"],
        action="append",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu", "mtl"])
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--double", action="store_true")
    precision.add_argument(
        "--both",
        action="store_true",
        help="Compare both JAX precisions to one native run",
    )

    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Choose at least one warm repeat")
    mp.verbosity(0)
    device = jax.devices(args.device)[0]
    if (args.both or args.double) and (
        mp.is_single_precision() or not jax.config.x64_enabled
    ):
        parser.error(
            "Double precision requires JAX_ENABLE_X64=1 and double-precision Meep"
        )
    dtypes = (
        (np.float32, np.float64)
        if args.both
        else (np.float64 if args.double else np.float32,)
    )
    for name in args.case or ["small", "bend", "ring"]:
        baseline = reference(name)
        for dtype in dtypes:
            run(name, device, dtype, args.repeats, baseline)
