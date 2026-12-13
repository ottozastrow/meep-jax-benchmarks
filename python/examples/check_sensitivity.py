"""Check how the medium guide's core sensitivity changes with run time."""

import json

from benchmark_jax import build

import meep as mp

STEPS = (1000, 1684, 4000, 8000, 9780, 12000, 16000, 20000, 24000)


def center_flux(offset):
    sim = build("medium")
    sim.geometry[0].material = mp.Medium(epsilon=3.48**2 + offset)
    monitor = sim.dft_objects[0]
    values = {}

    def sample(s):
        t = s.timestep()
        if t in STEPS:
            values[t] = mp.get_fluxes(monitor)[1]
        return t >= STEPS[-1]

    sim.run(until=sample)
    sim.reset_meep()
    return values


if __name__ == "__main__":
    mp.verbosity(0)
    if mp.is_single_precision():
        raise RuntimeError("Use a double-precision build of Meep.")
    nominal = center_flux(0)
    for h in (1e-3, 5e-4):
        lo, hi = center_flux(-h), center_flux(h)
        for t in STEPS:
            row = {
                "steps": t,
                "flux": nominal[t],
                "h": h,
                "lo": lo[t],
                "hi": hi[t],
                "slope": (hi[t] - lo[t]) / (2 * h),
            }
            print(json.dumps(row, allow_nan=False), flush=True)
