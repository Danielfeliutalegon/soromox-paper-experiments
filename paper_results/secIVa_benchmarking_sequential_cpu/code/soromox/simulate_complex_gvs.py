"""Generate the complex_gvs SoRoMoX validation rollout."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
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
    links: list[LinkSpec] = []
    joints: list[JointSpec] = []
    bases: list[StrainBasisSpec] = []
    num_gauss_points: list[int] = []
    link1 = LinkSpec.circular(
        constitutive_law=RodConstitutiveLaw(
            transverse_shear=TransverseShearRodModel.UNIFORM,
            torsion=TorsionRodModel.POLAR_MOMENT,
        ),
        length=0.3,
        radius=0.03,
        density=1000,
        young_modulus=1000000.0,
        shear_modulus=1000000.0 / (2.0 * (1.0 + 0.5)),
        material_damping_coefficient=10000.0,
        reference_strain=[0, 0, 0, 1, 0, 0],
    )
    links.append(link1)
    joint1 = JointSpec.fixed()
    joints.append(joint1)
    basis1 = StrainBasisSpec(
        type="legendre",
        strain_selector=[0, 1, 1, 1, 0, 0],
        basis_order=[0, 1, 1, 1, 0, 0],
    )
    bases.append(basis1)
    num_gauss_points.append(5)
    link2 = LinkSpec.circular(
        constitutive_law=RodConstitutiveLaw(
            transverse_shear=TransverseShearRodModel.UNIFORM,
            torsion=TorsionRodModel.POLAR_MOMENT,
        ),
        length=0.3,
        radius=0.03,
        density=1000,
        young_modulus=1000000.0,
        shear_modulus=1000000.0 / (2.0 * (1.0 + 0.5)),
        material_damping_coefficient=10000.0,
        reference_strain=[0, 0, 0, 1, 0, 0],
    )
    links.append(link2)
    joint2 = JointSpec.fixed()
    joints.append(joint2)
    basis2 = StrainBasisSpec(
        type="legendre",
        strain_selector=[0, 1, 1, 1, 0, 0],
        basis_order=[0, 1, 1, 1, 0, 0],
    )
    bases.append(basis2)
    num_gauss_points.append(5)
    segments = [
        GVSSegment(link=link, joint=joint, basis=basis, num_gauss_points=n)
        for link, joint, basis, n in zip(links, joints, bases, num_gauss_points)
    ]
    robot = GVS.from_segments(
        segments,
        backend="jax",
        gravity=jnp.array([-9.81, -9.81, 0.0]),
        max_dof=6,
        base_pose=jnp.array([0.5, -0.5, 0.5, 0.5, 0.0, 0.0, 0.0]),
    )
    return robot


def main(argv=None):
    return run(build_robot, "complex_gvs", argv)


if __name__ == "__main__":
    main()
