import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from diffrax import Tsit5
import pandas as pd 

from soromox.rendering import MatplotlibRenderer
from soromox.rendering.config import (
    GeometryConfig,
    GroundPlaneConfig,
    RendererConfig,
    SceneConfig,
)
from soromox.systems import PCS, LinkSpec, SystemState

jax.config.update("jax_enable_x64", True)  # double precision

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
    num_segments = 2
    rho = 1000 * jnp.ones(
        (num_segments,)
    )  # Volumetric density of Dragon Skin 20 [kg/m^3]
    segment_lengths = 3e-1 * jnp.ones((num_segments,))
    damping_matrix = 1e-2 * jnp.diag(
        (
            jnp.repeat(
                jnp.array([[2e0, 2e0, 2e0, 1e3, 1e3, 1e3]]), num_segments, axis=0
            )
            * segment_lengths[:, None]
        ).flatten()
    )
    links = [
        LinkSpec.circular(
            length=float(segment_lengths[index]),
            radius=3e-2,
            density=float(rho[index]),
            young_modulus=1e6,
            shear_modulus=3.333333e5,
            damping=damping_matrix[
                6 * index : 6 * (index + 1),
                6 * index : 6 * (index + 1),
            ],
            reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        )
        for index in range(num_segments)
    ]
    params = PCS.params_from_links(
        links,
        gravity=jnp.array([-9.81 * 1, -9.81 * 1, 9.81 * 0]),  # Gravity vector [m/s^2]
    )

    # ======================================================
    # Robot initialization
    # ======================================================
    robot = PCS(
        params=params,
        base_pose=jnp.array(
            [0.5, -0.5, 0.5, 0.5, 0.0, 0.0, 0.0]
        ),  # Initial position and orientation
    )

    # =====================================================
    # Simulation upon time
    # =====================================================
    # Initial configuration
    q0 = jnp.repeat(
        jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])[None, :],
        num_segments,
        axis=0,
    ).flatten()
    # Initial velocities
    qd0 = jnp.zeros_like(q0)

    # Actuation parameters
    u = jnp.zeros_like(q0)

    # Simulation time parameters
    t0 = 0.0
    t1 = 3.0
    solver_dt = 1e-4
    save_dt = 1e-3

    # Solver
    solver = Tsit5()  # Runge-Kutta 5(4) method

    t_start = time.perf_counter()

    initial_state = SystemState(t=t0, y=jnp.concatenate([q0, qd0]))
    trajectory = robot.rollout_to(
        initial_state=initial_state,
        u=u,
        t1=t1,
        solver_dt=solver_dt,
        save_dt=save_dt,
        solver=solver,
        max_steps=None,
    )
    ts = trajectory.t
    q_ts, qd_ts = jnp.split(trajectory.y, 2, axis=1)

    t_end = time.perf_counter()
    print(f"Rollout time: {t_end - t_start:.6f} s")
    # =====================================================
    # End-effector position upon time
    # =====================================================
    forward_kinematics_end_effector = jax.jit(
        partial(
            robot.forward_kinematics,
            s=jnp.sum(robot.L),  # end-effector position
        )
    )
    g_ee_ts = jax.vmap(forward_kinematics_end_effector)(q_ts)

    # =====================================================
    # Positions at multiple arc-length points
    # =====================================================
    L_total = float(jnp.sum(robot.L))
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
        DATA_DIR / "Positions_21_spatial_pcs_soromox.xlsx",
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
        DATA_DIR / "Vector_q_spatial_pcs_soromox.xlsx",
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
        DATA_DIR / "end_effector_position_spatial_pcs_soromox.csv",
        data_np,
        delimiter=",",
        header="t,x,y,z",
        comments="",
    )

    # plt.figure()
    # plt.plot(ts, g_ee_ts[:, 0, 3], label="End-effector x [m]")
    # plt.plot(ts, g_ee_ts[:, 1, 3], label="End-effector y [m]")
    # plt.plot(ts, g_ee_ts[:, 2, 3], label="End-effector z [m]")
    # plt.xlabel("Time [s]")
    # plt.ylabel("End-effector position [m]")
    # plt.legend()
    # plt.grid(True)
    # plt.box(True)
    # plt.tight_layout()
    # plt.show()

    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection="3d")
    # p = ax.scatter(
    #     g_ee_ts[:, 0, 3], g_ee_ts[:, 1, 3], g_ee_ts[:, 2, 3], c=ts, cmap="viridis"
    # )
    # ax.axis("equal")
    # ax.set_xlabel("X [m]")
    # ax.set_ylabel("Y [m]")
    # ax.set_zlabel("Z [m]")
    # ax.set_title("End-effector trajectory (3D)")
    # fig.colorbar(p, ax=ax, label="Time [s]")
    # plt.show()

    # =====================================================
    # Energy computation upon time
    # =====================================================
    U_ts = jax.vmap(jax.jit(partial(robot.potential_energy)))(q_ts)
    T_ts = jax.vmap(jax.jit(partial(robot.kinetic_energy)))(q_ts, qd_ts)

    # plt.figure()
    # plt.plot(ts, U_ts, label="Potential Energy")
    # plt.plot(ts, T_ts, label="Kinetic Energy")
    # plt.xlabel("Time (s)")
    # plt.ylabel("Energy (J)")
    # plt.legend()
    # plt.title("Energy over Time")
    # plt.grid(True)
    # plt.box(True)
    # plt.tight_layout()
    # plt.show()

    # =====================================================
    # Animate the robot motion
    # =====================================================
    q_demo = q_ts[len(ts) // 2]

    # Color scheme demos (built-in palettes + themes)
    demo_renderer = MatplotlibRenderer(
        robot,
        config=RendererConfig(
            geometry=GeometryConfig(num_points=50),
            scene=SceneConfig.studio(
                "neutral",
                ground=GroundPlaneConfig(height=-0.06, height_reference="world"),
            ),
        ),
    )
    # demo_renderer.show(
    #     q_demo,
    #     color_config=RendererColorConfig(
    #         backbone=BackboneColorConfig(segment_palette="viridis")
    #     ),
    # )
    # demo_renderer.show(q_demo, color_config=get_color_theme("soromox:paper"))
    # demo_renderer.show(
    #     q_demo,
    #     color_config=RendererColorConfig(
    #         backbone=BackboneColorConfig(point_palette="soromox:glacier"),
    #         tendon_color=(0.2, 0.4, 0.8),
    #         base_plate_color=(0.15, 0.15, 0.15),
    #     ),
    # )

    renderer = MatplotlibRenderer(
        robot,
        config=RendererConfig(
            geometry=GeometryConfig(num_points=50),
            scene=SceneConfig.studio(
                "neutral",
                ground=GroundPlaneConfig(height=-0.06, height_reference="world"),
            ),
        ),
    )
    renderer.animate(ts=ts, q_ts=q_ts, interval=100, mode="slider")
    # renderer = Open3DRenderer(robot, num_points=50)
    # renderer.render_sequence(ts, q_ts)

    # =====================================================
    # Viser web-based visualization (opens in browser)
    # =====================================================
    # ViserRenderer provides interactive 3D visualization in the browser
    # with GUI controls for playback, speed, and looping.
    # Plotly plots are automatically added to the GUI at the end of the sidebar
    # viser_renderer = ViserRenderer(robot, num_points=50, backbone_style="discrete")

    # Create custom strain plots for PCS
    # Reshape to (T, num_segments, 6)
    q_reshaped = q_ts.reshape(len(ts), num_segments, 6)

    # Rotational strains (first 3 components)
    # fig_rot = go.Figure()
    # for seg in range(num_segments):
    #     for i, label in enumerate(["κx", "κy", "κz"]):
    #         fig_rot.add_trace(
    #             go.Scatter(
    #                 x=ts,
    #                 y=q_reshaped[:, seg, i],
    #                 mode="lines",
    #                 name=f"Seg {seg} - {label}",
    #             )
    #         )
    # fig_rot.update_layout(
    #     title="PCS - Rotational Strains vs Time",
    #     xaxis_title="Time [s]",
    #     yaxis_title="Rotational Strain [rad/m]",
    #     height=400,
    #     margin={"l": 50, "r": 50, "t": 50, "b": 50},
    # )

    # # Linear strains (last 3 components)
    # fig_lin = go.Figure()
    # for seg in range(num_segments):
    #     for i, label in enumerate(["σx", "σy", "σz"]):
    #         fig_lin.add_trace(
    #             go.Scatter(
    #                 x=ts,
    #                 y=q_reshaped[:, seg, i + 3],
    #                 mode="lines",
    #                 name=f"Seg {seg} - {label}",
    #             )
    #         )
    # fig_lin.update_layout(
    #     title="PCS - Linear Strains vs Time",
    #     xaxis_title="Time [s]",
    #     yaxis_title="Linear Strain [-]",
    #     height=400,
    #     margin={"l": 50, "r": 50, "t": 50, "b": 50},
    # )

    # viser_renderer.render_sequence(
    #     ts,
    #     q_ts,
    #     playback_speed=1.0,
    #     loop=True,
    #     autoplay=True,
    #     plot_configurations=False,
    #     custom_plots={
    #         "Rotational Strains": (fig_rot, 2.0),
    #         "Linear Strains": (fig_lin, 2.0),
    #     },
    #     robot_name="PCS",
    # )
