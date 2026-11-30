"""Generate the tendon_driven_gvs SoRoMoX validation rollout."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
from soromox.actuation import ThreadlikeActuator, ThreadlikeRouting
from soromox.systems import (
    GVS,
    GVSSegment,
    JointSpec,
    LinkSpec,
    RodConstitutiveLaw,
    StrainBasisSpec,
    TorsionRodModel,
    TransverseShearRodModel,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soromox_rollout import run

jax.config.update("jax_enable_x64", True)


def build_robot():
    link1 = LinkSpec.circular(
        constitutive_law=RodConstitutiveLaw(
            transverse_shear=TransverseShearRodModel.UNIFORM,
            torsion=TorsionRodModel.POLAR_MOMENT,
        ),
        length=0.3,
        radius=0.03,
        density=1000.0,
        young_modulus=1000000.0,
        shear_modulus=1000000.0 / (2.0 * (1.0 + 0.5)),
        material_damping_coefficient=10000.0,
        reference_strain=[0, 0, 0, 1, 0, 0],
    )
    link2 = LinkSpec.circular(
        constitutive_law=RodConstitutiveLaw(
            transverse_shear=TransverseShearRodModel.UNIFORM,
            torsion=TorsionRodModel.POLAR_MOMENT,
        ),
        length=0.3,
        radius=0.03,
        density=1000.0,
        young_modulus=1000000.0,
        shear_modulus=1000000.0 / (2.0 * (1.0 + 0.5)),
        material_damping_coefficient=10000.0,
        reference_strain=[0, 0, 0, 1, 0, 0],
    )
    joint1 = JointSpec(type="Fixed")
    joint2 = JointSpec(type="Fixed")
    basis1 = StrainBasisSpec(
        type="legendre",
        strain_selector=[1, 1, 1, 1, 0, 0],
        basis_order=[1, 1, 1, 1, 0, 0],
    )
    basis2 = StrainBasisSpec(
        type="legendre",
        strain_selector=[1, 1, 1, 1, 0, 0],
        basis_order=[1, 1, 1, 1, 0, 0],
    )
    num_gauss_points = [5, 5]
    g = [0.0, 0.0, -9.81]
    active_tendon_routing = ThreadlikeRouting.linear(
        intercept=jnp.array([[0.0, 0.0, 0.02], [0.0, 0.02, 0.0]]),
        start_segment_index=0,
        end_segment_index=(1, 1),
    )
    base_pose = jnp.array([0.0, -0.70710678, 0.0, 0.70710678, 0.0, 0.0, 0.0])
    segments = [
        GVSSegment(
            link=link1, joint=joint1, basis=basis1, num_gauss_points=num_gauss_points[0]
        ),
        GVSSegment(
            link=link2, joint=joint2, basis=basis2, num_gauss_points=num_gauss_points[1]
        ),
    ]
    robot = GVS.from_segments(
        segments,
        backend="jax",
        gravity=jnp.asarray(g),
        base_pose=base_pose,
        actuators=ThreadlikeActuator.tendons(active_tendon_routing),
        scale_rotational_basis_by_length=True,
    )
    return robot


def main(argv=None):
    return run(build_robot, "tendon_driven_gvs", argv)


if __name__ == "__main__":
    main()
