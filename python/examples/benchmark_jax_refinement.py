import argparse
import json
from pathlib import Path

import jax
import numpy as np
from benchmark_jax import guide

import meep as mp
from meep import jax_backend


def make_guide(resolution, pml):
    sim = guide(64, 40, 32, resolution, decimation_factor=1)
    # Grow the cell outward so the inner faces of the absorbing layers stay fixed.
    pad = 2 * (pml - sim.boundary_layers[0].thickness)
    sim.cell_size += mp.Vector3(pad, pad, pad)
    sim.boundary_layers = [mp.PML(pml)]
    return sim


def measure(resolution, jax_times, pml):
    sim = make_guide(resolution, pml)
    monitor = sim.dft_objects[0]
    native = {}
    sim.init_sim()
    dt = sim.fields.dt
    for t in (18.75, 37.5, 56.25, 75.0):
        steps = round(t / dt)
        sim.run(until=lambda s, stop=steps: s.timestep() >= stop)
        assert sim.timestep() == steps and np.isclose(sim.meep_time(), t)
        native[t] = np.asarray(mp.get_fluxes(monitor))
    sim.reset_meep()

    rows = []
    for t, flux in native.items():
        row = {
            "resolution": resolution,
            "pml_thickness": pml,
            "time": t,
            "steps": round(t / dt),
            "native_flux": flux.tolist(),
        }
        if t in jax_times:
            sim = make_guide(resolution, pml)
            plan = jax_backend.prepare(
                sim, row["steps"], dtype=np.float64, device=jax.devices("cpu")[0]
            )
            sim.reset_meep()
            actual = np.asarray(plan.run().flux[0])
            err = np.linalg.norm(actual - flux) / np.linalg.norm(flux)
            assert np.isfinite(err) and err < 1e-10, (resolution, t, err)
            row.update(jax_flux=actual.tolist(), relative_l2=float(err))
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolution", required=True, type=int)
    parser.add_argument("--jax-times", nargs="+", type=float, default=[18.75])
    parser.add_argument("--pml", type=float, default=0.375)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    mp.verbosity(0)
    rows = measure(args.resolution, args.jax_times, args.pml)
    args.output.write_text("".join(json.dumps(row) + "\n" for row in rows))
