"""Record native Meep flux when each stopping criterion first fires."""

import argparse
import json

import numpy as np
from benchmark_jax import build
from benchmark_jax_revision import dispersive_guide

import meep as mp


def check(case):
    limit = 6000 if case == "large" else 12000
    sim = dispersive_guide() if case == "dispersive" else build(case)
    monitor = sim.dft_objects[0]
    pending = {}
    for tol in (1e-3, 1e-4, 1e-5, 1e-6):
        pending["dft", tol] = mp.stop_when_dft_decayed(tol=tol, minimum_run_time=12)
        pending["flux", tol] = mp.stop_when_flux_decayed(
            monitor, tol=tol, minimum_run_time=12
        )

    samples = []

    def record(s):
        # As in until_after_sources, track decay during the pulse too.
        t = s.timestep()
        for key, condition in list(pending.items()):
            if condition(s) and s.round_time() >= s.fields.last_source_time():
                samples.append((*key, t, mp.get_fluxes(monitor)))
                del pending[key]
        if t in (1000, 4000, 8000, limit):
            samples.append(("fixed", None, t, mp.get_fluxes(monitor)))
        return t >= limit

    sim.run(until=record)
    sim.reset_meep()
    reference = np.asarray(samples[-1][-1])
    for rule, tol, steps, flux in samples:
        error = np.linalg.norm(flux - reference) / np.linalg.norm(reference)
        print(
            json.dumps(
                {
                    "case": case,
                    "stop": rule,
                    "tol": tol,
                    "steps": steps,
                    "flux": flux,
                    "reference_steps": limit,
                    "relative_l2": float(error),
                },
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["medium", "large", "dispersive"])
    args = parser.parse_args()
    mp.verbosity(0)
    if mp.is_single_precision():
        raise RuntimeError("Use a double-precision build of Meep.")
    check(args.case)
