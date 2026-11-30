"""Generate the planar_pcs SoRoMoX validation rollout."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
from soromox.systems import (
    LinkSpec,
    PlanarPCS,
    RodConstitutiveLaw,
    TorsionRodModel,
    TransverseShearRodModel,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rollout_data import (
    planar_position_from_pose as _planar_position_from_pose,  # noqa: F401
)
from soromox_rollout import run

jax.config.update("jax_enable_x64", True)


def build_robot():
    num_segments = 2
    rho = 1000 * jnp.ones((num_segments,))
    segment_lengths = 0.3 * jnp.ones((num_segments,))
    damping_matrix = 0.01 * jnp.diag(
        (
            jnp.repeat(jnp.array([[2.0, 1000.0, 1000.0]]), num_segments, axis=0)
            * segment_lengths[:, None]
        ).flatten()
    )
    links = [
        LinkSpec.circular(
            constitutive_law=RodConstitutiveLaw(
                transverse_shear=TransverseShearRodModel.UNIFORM,
                torsion=TorsionRodModel.POLAR_MOMENT,
            ),
            length=float(segment_lengths[index]),
            radius=0.03,
            density=float(rho[index]),
            young_modulus=1000000.0,
            shear_modulus=333333.3,
            damping=damping_matrix[
                3 * index : 3 * (index + 1), 3 * index : 3 * (index + 1)
            ],
            reference_strain=[0.0, 1.0, 0.0],
        )
        for index in range(num_segments)
    ]
    params = PlanarPCS.params_from_links(links, gravity=jnp.array([-9.81, 0.0]))
    robot = PlanarPCS(
        backend="jax", params=params, base_pose=jnp.array([jnp.pi / 2, 0.0, 0.0])
    )
    return robot


def main(argv=None):
    return run(build_robot, "planar_pcs", argv)


if __name__ == "__main__":
    main()
