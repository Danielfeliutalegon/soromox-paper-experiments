"""Generate the spatial gravity validation with PyElastica."""

from __future__ import annotations

import sys
import time as clock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collections import defaultdict

import numpy as np
from elastica import (
    AnalyticalLinearDamper,
    BaseSystemCollection,
    CallBackBaseClass,
    CallBacks,
    Connections,
    Constraints,
    Contact,
    CosseratRod,
    Damping,
    Forcing,
    GravityForces,
    OneEndFixedBC,
    PositionVerlet,
    RodSelfContact,
)


class RodSimulator(
    BaseSystemCollection, Constraints, Connections, Forcing, CallBacks, Damping, Contact
):
    pass


class RodCallBack(CallBackBaseClass):
    def __init__(self, step_skip: int, callback_params: dict):
        super().__init__()
        self.every = int(step_skip)
        self.callback_params = callback_params

    def make_callback(self, system, time, current_step: int):
        if current_step % self.every != 0:
            return
        p = self.callback_params
        p["time"].append(float(time))
        p["step"].append(int(current_step))
        p["position"].append(system.position_collection.copy())


def simulate(
    final_time: float = 3.0,
    dt: float = 1e-4,
    n_elems: int = 12,
    length: float = 0.6,
    radius: float = 0.03,
    density: float = 1000.0,
    youngs_modulus: float = 1e6,
    poisson_ratio: float = 0.5,
    damping_nu: float = 0.048,
    add_gravity: bool = True,
    gravity: np.ndarray = np.array([-9.81 * 1, -9.81 * 1, -9.81 * 0]),
    add_self_contact: bool = False,
    step_skip: int = 20,
):
    sim = RodSimulator()
    stepper = PositionVerlet()

    start = np.array([0.0, 0.0, 0.0])
    direction = np.array([0.0, 0.0, 1.0])
    normal = np.array([0.0, 1.0, 0.0])

    base_radius = np.full(n_elems, radius)
    shear_modulus = youngs_modulus / (2.0 * (1.0 + poisson_ratio))

    rod = CosseratRod.straight_rod(
        n_elements=n_elems,
        start=start,
        direction=direction,
        normal=normal,
        base_length=length,
        base_radius=base_radius,
        density=density,
        youngs_modulus=youngs_modulus,
        shear_modulus=shear_modulus,
    )
    sim.append(rod)

    sim.constrain(rod).using(
        OneEndFixedBC,
        constrained_position_idx=(0,),
        constrained_director_idx=(0,),
    )

    sim.dampen(rod).using(
        AnalyticalLinearDamper,
        damping_constant=damping_nu,
        time_step=dt,
    )

    if add_gravity:
        sim.add_forcing_to(rod).using(
            GravityForces, acc_gravity=np.asarray(gravity, dtype=float)
        )

    if add_self_contact:
        sim.detect_contact_between(rod, rod).using(
            RodSelfContact,
            k=1e4,
            nu=10.0,
        )

    log = defaultdict(list)
    sim.collect_diagnostics(rod).using(
        RodCallBack, step_skip=step_skip, callback_params=log
    )

    sim.finalize()

    n_steps = int(np.round(final_time / dt))
    time = 0.0

    wall_started = clock.perf_counter()
    cpu_started = clock.process_time()
    for _ in range(n_steps):
        time = stepper.step(sim, time, dt)

    log["integration_wall_seconds"] = clock.perf_counter() - wall_started
    log["integration_cpu_seconds"] = clock.process_time() - cpu_started
    return log


def main(argv=None):
    from pyelastica_rollout import run_gravity

    return run_gravity(simulate, "spatial", argv)


if __name__ == "__main__":
    main()
