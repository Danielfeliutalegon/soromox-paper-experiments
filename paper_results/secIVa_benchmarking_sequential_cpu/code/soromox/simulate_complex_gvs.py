import time
from functools import partial
from pathlib import Path
import pandas as pd 

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from soromox.rendering import (
    BackboneColorConfig,
    Open3DRenderer,
    RendererColorConfig,
    ViserRenderer,
)
from soromox.rendering.config import (
    GeometryConfig,
    GroundPlaneConfig,
    RendererConfig,
    SceneConfig,
)
from soromox.systems import (
    GVS,
    GVSSegment,
    JointSpec,
    LinkSpec,
    StrainBasisSpec,
    SystemState,
)

jax.config.update("jax_enable_x64", True)
# jax.config.update("jax_platform_name", "gpu")
# print("JAX default backend:", jax.default_backend())
# print("JAX devices:", jax.devices())

jnp.set_printoptions(
    threshold=jnp.inf,
    linewidth=jnp.inf,
    formatter={"float_kind": lambda x: "0" if x == 0 else f"{x:.2e}"},
)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

def _spatial_position_from_pose(chi_ts: jax.Array) -> jax.Array:
    """Extract the three translational coordinates from SE(3) poses."""

    if chi_ts.ndim != 3 or chi_ts.shape[1:] != (4, 4):
        raise ValueError(
            f"Expected spatial poses with shape (T, 4, 4), got {chi_ts.shape}"
        )

    return chi_ts[:, :3, 3]

if __name__ == "__main__":
    # Define model inputs
    links: list[LinkSpec] = []
    joints: list[JointSpec] = []
    bases: list[StrainBasisSpec] = []
    num_gauss_points: list[int] = []

    link1 = LinkSpec.circular(
        length=0.3,
        radius=0.03,
        density=1000,
        young_modulus=1e6,
        shear_modulus=1e6 / (2.0 * (1.0 + 0.5)),
        material_damping_coefficient=1e4,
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
    num_gauss_points.append(5)  # Number of Gauss points for the first link

    link2 = LinkSpec.circular(
        length=0.3,
        radius=0.03,
        density=1000,
        young_modulus=1e6,
        shear_modulus=1e6 / (2.0 * (1.0 + 0.5)),
        material_damping_coefficient=1e4,
        reference_strain=[0, 0, 0, 1, 0, 0],
    )
    links.append(link2)
    joint2 = JointSpec.fixed()
    # joint2 = JointAttributes(jointtype='Revolute', axis='z')
    joints.append(joint2)
    basis2 = StrainBasisSpec(
        type="legendre",
        strain_selector=[0, 1, 1, 1, 0, 0],
        basis_order=[0, 1, 1, 1, 0, 0],
    )
    bases.append(basis2)
    num_gauss_points.append(5)  # Number of Gauss points for the second link

    segments = [
        GVSSegment(link=link, joint=joint, basis=basis, num_gauss_points=n)
        for link, joint, basis, n in zip(links, joints, bases, num_gauss_points)
    ]
    robot = GVS.from_segments(
        segments,
        gravity=jnp.array([-9.81, -9.81, -9.81 * 0]),
        max_dof=6,
        base_pose=jnp.array([0.5, -0.5, 0.5, 0.5, 0.0, 0.0, 0.0]),
    )

    print(f"System initialized with {robot.num_segments} segments")
    print(f"max DOFs: {robot.max_dof}, max Gauss points: {robot.max_num_gauss_points}.")
    print(
        f"Total DOFs: {robot.num_internal_dofs} (chosen), "
        f"{robot.num_padded_dofs} (real)"
    )

    # =====================================================
    # Simulation upon time
    # =====================================================
    # Initial configuration
    q0 = jnp.zeros(robot.num_internal_dofs)
    # Initial velocities
    qd0 = jnp.zeros_like(q0)

    if Open3DRenderer is None:
        raise ImportError("Open3DRenderer is unavailable. Install open3d to run this.")

    # Visualize the initial configuration using Open3DRenderer
    renderer = Open3DRenderer(
        robot,
        config=RendererConfig(
            geometry=GeometryConfig(num_points=50),
            scene=SceneConfig.studio(
                "neutral",
                ground=GroundPlaneConfig(height=-0.06, height_reference="world"),
            ),
        ),
    )
    # renderer.show(q0)

    # Actuation parameters
    rng = jax.random.PRNGKey(0)
    u = jax.random.uniform(rng, shape=q0.shape) * 0.0
    print("u =\n", u)

    # Simulation time parameters
    t0 = 0.0
    t1 = 3
    solver_dt = 1e-4
    skip_step = 10  # how many time steps to skip in between video frames
    save_dt = solver_dt * skip_step

    t_start = time.perf_counter()

    initial_state = SystemState(t=t0, y=jnp.concatenate([q0, qd0]))
    trajectory = robot.rollout_to(
        initial_state=initial_state,
        u=u,
        t1=t1,
        solver_dt=solver_dt,
        save_dt=save_dt,
        max_steps=None,
    )

    ts = trajectory.t
    q_ts, qd_ts = jnp.split(trajectory.y, 2, axis=1)

    t_end = time.perf_counter()
    print(f"Rollout time: {t_end - t_start:.6f} s")

    # print(f"Simulation completed with {len(ts)} time steps.")

    # =====================================================
    # End-effector position upon time
    # =====================================================
    forward_kinematics_end_effector = jax.jit(
        partial(robot.forward_kinematics, s=robot.length)  # end-effector position
    )
    g_ee_ts = jax.vmap(forward_kinematics_end_effector)(q_ts)

    # =====================================================
    # Positions at multiple arc-length points
    # =====================================================
    L_total = float(jnp.sum(robot.length))
    s_points = jnp.linspace(0.0, L_total, 21)  # 21 equally spaced points from 0 to L

    all_positions = []

    for s in s_points:
        fk = jax.jit(partial(robot.forward_kinematics, s=s))
        chi_ts = jax.vmap(fk)(q_ts)
        p_ts = _spatial_position_from_pose(chi_ts)   # shape (T, 2)
        all_positions.append(p_ts)

    # Stack → shape (T, num_points, 2)
    all_positions = jnp.stack(all_positions, axis=1)

    x_all = all_positions[:, :, 0]   # shape (T, num_points)
    y_all = all_positions[:, :, 1]   # shape (T, num_points)
    z_all = all_positions[:, :, 2]   # shape (T, num_points)

    # =====================================================
    # Save to Excel matching your format
    # =====================================================

    s_np = np.array(s_points)

    s_labels_x = [f"x_{s:.2f}m" for s in s_np]   # x_0.00m, x_0.03m, ...
    s_labels_y = [f"y_{s:.2f}m" for s in s_np]   # z_0.00m, z_0.03m, ...
    s_labels_z = [f"z_{s:.2f}m" for s in s_np]   # z_0.00m, z_0.03m, ...

    df = pd.DataFrame(
        np.hstack([
            np.array(ts)[:, None],          # time column
            np.array(x_all),                # x positions
            np.array(y_all),                # y positions
            np.array(z_all),                # z positions
        ]),
        columns=["time"] + s_labels_x + s_labels_y + s_labels_z,
    )

    df.to_excel(
        DATA_DIR / "Positions_21_complex_gvs_soromox.xlsx",
        index=False
    )

    # =====================================================
    # Save generalized coordinates q_ts to Excel
    # =====================================================

    q_np = np.array(q_ts)  # shape (T, num_q)

    # Generate column labels
    q_labels = [f"q_{{{i+1}}}" for i in range(q_np.shape[1])]

    # Create DataFrame
    df_q = pd.DataFrame(
        np.hstack([
            np.array(ts)[:, None],   # time column
            q_np,                    # generalized coordinates
        ]),
        columns=["time"] + q_labels,
    )

    # Save to Excel
    df_q.to_excel(
        DATA_DIR / "Vector_q_complex_gvs_soromox.xlsx",
        index=False
    )

    # =====================================================
    # =====================================================
    # =====================================================    

    # build [t, x, y, z]
    data_jnp = jnp.column_stack(
        (
            ts,
            g_ee_ts[:, 0, 3],
            g_ee_ts[:, 1, 3],
            g_ee_ts[:, 2, 3],
        )
    )

    # convert to numpy before saving
    data_np = np.array(data_jnp)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        DATA_DIR / "end_effector_position_complex_gvs_soromox.csv",
        data_np,
        delimiter=",",
        header="t,x,y,z",
        comments="",
    )

    plt.figure()
    plt.plot(ts, g_ee_ts[:, 0, 3], label="End-effector x [m]")
    plt.plot(ts, g_ee_ts[:, 1, 3], label="End-effector y [m]")
    plt.plot(ts, g_ee_ts[:, 2, 3], label="End-effector z [m]")
    plt.xlabel("Time [s]")
    plt.ylabel("End-effector position [m]")
    plt.legend()
    plt.grid(True)
    plt.box(True)
    plt.tight_layout()
    plt.show()

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    p = ax.scatter(
        g_ee_ts[:, 0, 3], g_ee_ts[:, 1, 3], g_ee_ts[:, 2, 3], c=ts, cmap="viridis"
    )
    ax.axis("equal")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title("End-effector trajectory (3D)")
    fig.colorbar(p, ax=ax, label="Time [s]")
    plt.show()

    # =====================================================
    # Plot the robot configuration upon time
    # =====================================================
    # renderer.render_sequence(ts=ts, q_ts=q_ts, playback_speed=1.0)

    # =====================================================
    # Viser web-based visualization (trajectory + transparent q0 overlay)
    # =====================================================
    if ViserRenderer is None:
        raise ImportError("ViserRenderer is unavailable. Install viser to run this.")

    q0_ts = jnp.repeat(q0[None, :], len(ts), axis=0)
    q_ts_overlay = jnp.stack([q_ts, q0_ts], axis=0)

    # Use robot alpha as the default opacity when point/segment colors omit alpha.
    color_config = RendererColorConfig(
        backbone=BackboneColorConfig(
            robot_colors=[
                [1.0, 1.0, 1.0, 1.0],  # dynamic trajectory (opaque)
                [0.2, 0.6, 0.9, 0.35],  # q0 overlay (transparent)
            ]
        )
    )
    # viser_renderer = ViserRenderer(robot, num_points=50, backbone_style="discrete")
    # viser_renderer.render_sequence(
    #     ts=ts,
    #     q_ts=q_ts_overlay,
    #     multi_robot_layout="overlay",
    #     playback_speed=1.0,
    #     autoplay=True,
    #     loop=True,
    #     color_config=color_config,
    # )
