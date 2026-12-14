"""Numerical controls for periodic fields, mapped monitors and reverse mode."""

import jax
import meep as mp
import numpy as np
from meep import jax_backend as backend

mp.verbosity(0)
if jax.devices()[0].platform != "gpu" or not jax.config.x64_enabled:
    raise RuntimeError("CUDA and x64 required")


def compare(name, sim, cs, size, center=None, steps=232, decay=None):
    mon = sim.add_dft_fields(
        cs,
        [0.65, 0.8],
        center=mp.Vector3() if center is None else center,
        size=size,
        decimation_factor=2,
    )
    p = backend.prepare(sim, steps=steps, dtype=np.float64, until_after_sources=decay)
    result = p.run()
    sim.run(until=lambda s: s.timestep() >= int(result.steps))
    ref = np.array([[sim.get_dft_array(mon, c, j) for j in (0, 1)] for c in cs])
    diff = np.asarray(result.dft[0]) - ref
    norm = float(np.linalg.norm(diff) / np.linalg.norm(ref))
    print("fields", name, p.shape, ref.shape, int(result.steps), norm, flush=True)
    if not norm < 5e-8:
        raise ValueError(name)
    sim.reset_meep()


def pulse(c, pt):
    return mp.Source(
        mp.GaussianSource(0.7, fwidth=0.6, cutoff=2), c, pt, amplitude=1 + 0.25j
    )


def cases():
    aniso = mp.Medium(
        epsilon_diag=mp.Vector3(3.1, 2.5, 2.7),
        epsilon_offdiag=mp.Vector3(0.17, 0.06, -0.11),
        E_susceptibilities=[
            mp.LorentzianSusceptibility(frequency=1.2, gamma=0.08, sigma=0.73)
        ],
    )
    sim = mp.Simulation(
        cell_size=mp.Vector3(3, 2.5, 2),
        k_point=mp.Vector3(0.12, -0.31, 0.23),
        resolution=10,
        geometry=[mp.Block(size=mp.Vector3(1, 1.2, 0.8), material=aniso)],
        sources=[pulse(mp.Ex, mp.Vector3(0.7, -0.5, 0.25))],
    )
    compare(
        "3d_periodic_dispersive",
        sim,
        [mp.Ex, mp.Ey, mp.Ez, mp.Hx, mp.Hy, mp.Hz],
        mp.Vector3(1.8, 1.6, 0),
    )
    sim = mp.Simulation(
        cell_size=mp.Vector3(4, 4),
        k_point=mp.Vector3(0.137),
        resolution=14,
        geometry=[mp.Cylinder(0.65, material=mp.Medium(epsilon=3))],
        sources=[pulse(mp.Hz, mp.Vector3(0.21, 0))],
        symmetries=[mp.Mirror(mp.Y, phase=-1)],
        boundary_layers=[mp.PML(0.6, direction=mp.Y)],
    )
    compare(
        "off_axis",
        sim,
        [mp.Hz, mp.Ex, mp.Ey],
        mp.Vector3(2, 0),
        center=mp.Vector3(0.05, -0.9),
        steps=1200,
        decay=mp.stop_when_fields_decayed(2, mp.Ey, mp.Vector3(0.2, -0.7), 0.05),
    )
    for kz in ["complex", "real/imag"]:
        sim = mp.Simulation(
            cell_size=mp.Vector3(4, 4),
            resolution=12,
            boundary_layers=[mp.PML(0.5)],
            k_point=mp.Vector3(z=0.23),
            kz_2d=kz,
            sources=[pulse(mp.Ez, mp.Vector3(0.42, 0.29))],
        )
        compare("kz" + kz, sim, [mp.Ez, mp.Hx, mp.Ex, mp.Hz], mp.Vector3(2, 2))
    for k in (0.23, -0.23):
        sim = mp.Simulation(
            cell_size=mp.Vector3(4, 4),
            resolution=12,
            k_point=mp.Vector3(0, k),
            sources=[
                mp.Source(
                    mp.GaussianSource(0.7, fwidth=0.6, cutoff=2),
                    mp.Ez,
                    mp.Vector3(-0.6),
                    size=mp.Vector3(0, 4),
                    amp_func=lambda p, k=k: np.exp(2j * np.pi * k * p.y),
                )
            ],
            boundary_layers=[mp.PML(0.7, direction=mp.X)],
        )
        compare(
            "whole_period",
            sim,
            [mp.Ez, mp.Hx, mp.Hy],
            mp.Vector3(0, 4),
            mp.Vector3(0.8, 0),
        )


def cross(eps):
    sim = mp.Simulation(
        cell_size=mp.Vector3(3, 3),
        resolution=12,
        k_point=mp.Vector3(x=0.21),
        symmetries=[mp.Mirror(mp.Y, phase=-1)],
        geometry=[
            mp.Block(size=mp.Vector3(mp.inf, mp.inf), material=mp.Medium(epsilon=eps))
        ],
        sources=[
            mp.Source(
                mp.GaussianSource(0.73, fwidth=0.6, cutoff=2),
                mp.Hz,
                mp.Vector3(0.37, 0),
            )
        ],
    )
    m = sim.add_flux(
        0.77, 0, 1, mp.FluxRegion(center=mp.Vector3(0.8), size=mp.Vector3(0, 2.2))
    )
    return sim, m


def native(eps):
    sim, m = cross(eps)
    sim.run(until=lambda s: s.timestep() >= 211)
    x = mp.get_fluxes(m)[0]
    sim.reset_meep()
    return x


def gradient():
    sim, _ = cross(2.0)
    plan = backend.prepare(sim, 211, dtype=np.float64)
    sim.reset_meep()

    def objective(eps):
        return plan.run(plan.inverse_epsilon * 2 / eps).flux[0][0]

    value, gradient = jax.value_and_grad(objective)(2.0)
    h = 1.0e-5
    slope = (native(2 + h) - native(2 - h)) / (2 * h)
    print(
        "gradient",
        float(value),
        float(gradient),
        slope,
        float(abs(gradient / slope - 1)),
    )
    np.testing.assert_allclose(value, native(2.0), rtol=1.0e-9, atol=0)
    np.testing.assert_allclose(gradient, slope, rtol=2.0e-6, atol=0)


if __name__ == "__main__":
    cases()
    gradient()
