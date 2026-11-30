"""Generate the tendon validation using COOMM forces in newtons."""

import sys
import time as clock
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from coomm.actuations.muscles.muscle import ApplyMuscleGroups, MuscleGroup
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
from elastica._calculus import _isnan_check
from tendon import Tendon1, Tendon2


class ArmSimulator(
    BaseSystemCollection, Constraints, Connections, Forcing, CallBacks, Damping, Contact
):
    pass


class BaseArmEnvElastica:
    def __init__(
        self,
        *args,
        auto_reset: bool = True,
        seed: int | None = None,
        **kwargs,
    ):

        self.arm_stepper = PositionVerlet()
        self.COLLECT_DATA_FOR_PROCESSING = kwargs.get(
            "COLLECT_DATA_FOR_PROCESSING", False
        )
        self.time_tracker = np.float64(0.0)

        self.num_elems = kwargs.get("num_elems", 100)
        self.poisson_ratio = kwargs.get("poisson_ratio", 0.5)
        self.radius = kwargs.get("radius", 0.03)  # m
        self.length = kwargs.get("length", 0.6)  # m
        self.dt = kwargs.get("dt", 1e-4)  # second
        self.damping_nu = kwargs.get("damping_nu", 0.0048)
        self.density = kwargs.get("density", 1000)  # kg/m^3
        self.youngs_modulus = kwargs.get("youngs_modulus", 1e6)

        self.direction = kwargs.get("direction", np.array([0.0, 0.0, 1.0]))
        self.normal = kwargs.get("normal", np.array([0.0, 1.0, 0.0]))
        self.start = kwargs.get("start", np.array([0.0, 0.0, 0.0]))

        self.step_skip = kwargs.get("step_skip", 1)
        self.sim_duration = kwargs.get("sim_duration", 10)  # second

        self.sim_step = int(
            round(self.sim_duration / self.dt)
        )  # total simulation steps

    def reset_arm(self):

        self.arm_sim = ArmSimulator()

        radius = np.full(self.num_elems, self.radius)

        self.arm = CosseratRod.straight_rod(
            n_elements=self.num_elems,
            start=self.start,
            direction=self.direction,
            normal=self.normal,
            base_length=self.length,
            base_radius=radius,
            density=self.density,
            youngs_modulus=self.youngs_modulus,
            shear_modulus=self.youngs_modulus / (2 * (1 + self.poisson_ratio)),
        )
        self.arm_sim.append(self.arm)

        class ArmCallBack(CallBackBaseClass):
            def __init__(self, step_skip: int, callback_params: dict):
                CallBackBaseClass.__init__(self)
                self.every = step_skip
                self.callback_params = callback_params

            def make_callback(self, system, time, current_step: int):
                if current_step % self.every == 0:
                    self.callback_params["time"].append(time)
                    self.callback_params["step"].append(current_step)
                    self.callback_params["position"].append(
                        system.position_collection.copy()
                    )
                    return

        if self.COLLECT_DATA_FOR_PROCESSING:
            self.arm_post_processing = defaultdict(list)
            self.arm_sim.collect_diagnostics(self.arm).using(
                ArmCallBack,
                step_skip=self.step_skip,
                callback_params=self.arm_post_processing,
            )

        self.arm_sim.dampen(self.arm).using(
            AnalyticalLinearDamper,
            damping_constant=self.damping_nu,
            time_step=self.dt,
        )

        self.arm_sim.detect_contact_between(self.arm, self.arm).using(
            RodSelfContact,
            k=1e4,
            nu=10,
        )

        self.arm_sim.add_forcing_to(self.arm).using(
            GravityForces,
            acc_gravity=np.array([0.0, 0.0, -9.81]),
        )

        def add_tendons(radius_base, arm):

            tendon_groups: list[MuscleGroup] = []

            tendon_ratio_radius = 0.0005 / radius_base
            shearable_rod_area = np.pi * arm.radius**2
            rest_tendon_area = shearable_rod_area * (tendon_ratio_radius**2)
            max_tendon_stress = 1e5

            tendon_groups.append(
                MuscleGroup(
                    muscles=[
                        Tendon1(
                            rest_muscle_area=rest_tendon_area,
                            max_muscle_stress=max_tendon_stress,
                            radius_list=arm.radius,
                        )
                    ],
                    type_name="tendon1",
                )
            )

            tendon_groups.append(
                MuscleGroup(
                    muscles=[
                        Tendon2(
                            rest_muscle_area=rest_tendon_area,
                            max_muscle_stress=max_tendon_stress,
                            radius_list=arm.radius,
                        )
                    ],
                    type_name="tendon2",
                )
            )

            for tendon_group in tendon_groups:
                tendon_group.set_current_length_as_rest_length(arm)

            return tendon_groups

        self.tendon_groups = add_tendons(self.radius, self.arm)
        self.tendon_post_processing_list = [
            defaultdict(list) for _ in self.tendon_groups
        ]

        self.arm_sim.add_forcing_to(self.arm).using(
            ApplyMuscleGroups,
            muscle_groups=self.tendon_groups,
            step_skip=self.step_skip,
            callback_params_list=(
                self.tendon_post_processing_list
                if self.COLLECT_DATA_FOR_PROCESSING
                else None
            ),
        )

        self.arm_sim.constrain(self.arm).using(
            OneEndFixedBC,
            constrained_position_idx=(0,),
            constrained_director_idx=(0,),
        )

    def reset_finalize(self):
        self.arm_sim.finalize()
        self.time_tracker = np.float64(0.0)

    def reset(self):
        self.reset_arm()
        self.reset_finalize()

    def simulate(self, action):
        action = np.array(action[::], dtype=np.float32)

        arm_tip_position = []
        time = []
        wall_started = clock.perf_counter()
        cpu_started = clock.process_time()
        for _ in range(self.sim_step):
            arm_tip_position.append(self.arm.position_collection[..., -1].copy())
            time.append(self.time_tracker)

            for tendon_group, force in zip(self.tendon_groups, action):
                tendon_group.apply_activation(force)

            self.time_tracker = self.arm_stepper.step(
                self.arm_sim,
                self.time_tracker,
                self.dt,
            )

        self.integration_wall_seconds = clock.perf_counter() - wall_started
        self.integration_cpu_seconds = clock.process_time() - cpu_started

        invalid_arm = _isnan_check(self.arm.position_collection) or _isnan_check(
            self.arm.velocity_collection
        )

        if invalid_arm:
            raise RuntimeError(
                "PyElastica produced nonfinite rod positions or velocities"
            )
        else:
            arm_tip_position = np.array(arm_tip_position)
            obs = arm_tip_position
            time = np.array(time)

        return obs, time


def main(argv=None):
    from pyelastica_rollout import run_tendon

    return run_tendon(BaseArmEnvElastica, argv)


if __name__ == "__main__":
    main()
