"""MuJoCo scene: SO-ARM100 + deformable tissue flap on a moving organ bed.

Geometry (world frame, metres; z up, the arm base at the origin reaching
toward -y):

* ``organ_base`` - a body on three slide joints driven by stiff position
  servos.  It carries the organ bed (a box the flap rests on) and the pinned
  edge of the flap, and it is what respiration / cardiac / cough motion moves.
* ``flap`` - a 2-D shell flexcomp (linear elasticity, stiffness-proportional
  damping) whose parameters come from a :class:`TissueSpec`.  The edge nearest
  the robot is attached to the organ (pinned), the far edge is free.
* Grasping is constraint based: one inactive ``connect`` equality per
  graspable vertex; the environment activates one when the jaws close on it
  and rewrites its anchors so activation causes no jump.  The constraint
  force of that equality is the tension carried by the grasp bite.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import mujoco
import numpy as np

from ..tissue.spec import TissueSpec

ARM_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")
JAW_JOINT = "Jaw"
BASE_JOINTS = ("ob_x", "ob_y", "ob_z")


@dataclass(frozen=True)
class FlapLayout:
    nx: int = 7  # vertices across (x)
    ny: int = 9  # vertices along the retraction direction (y)
    spacing: float = 0.01
    center: tuple[float, float, float] = (0.0, -0.215, 0.0)
    bed_top_z: float = 0.0
    graspable_rows: int = 2  # rows from the free edge that can be grasped
    vertex_radius: float = 0.002

    @property
    def length_x(self) -> float:
        return (self.nx - 1) * self.spacing

    @property
    def length_y(self) -> float:
        return (self.ny - 1) * self.spacing

    def vertex_index(self, ix: int, iy: int) -> int:
        return ix * self.ny + iy

    @property
    def pinned_ids(self) -> list[int]:
        # attached edge: largest y (closest to the robot)
        return [self.vertex_index(ix, self.ny - 1) for ix in range(self.nx)]

    @property
    def graspable_ids(self) -> list[int]:
        return [self.vertex_index(ix, iy) for iy in range(self.graspable_rows) for ix in range(self.nx)]

    @property
    def free_edge_center_id(self) -> int:
        return self.vertex_index(self.nx // 2, 0)


@lru_cache(maxsize=1)
def _arm_assets() -> dict[str, bytes]:
    root = resources.files("surgisim").joinpath("assets/so_arm100")
    assets = {"so_arm100.xml": root.joinpath("so_arm100.xml").read_bytes()}
    mesh_dir = root.joinpath("assets")
    for entry in mesh_dir.iterdir():
        if entry.name.lower().endswith(".stl"):
            assets[f"assets/{entry.name}"] = entry.read_bytes()
    return assets


def scene_xml(tissue: TissueSpec, layout: FlapLayout, timestep: float = 0.002) -> str:
    cx, cy, _ = layout.center
    area = layout.length_x * layout.length_y
    mass = tissue.density * area * tissue.thickness
    z_flap = layout.bed_top_z + layout.vertex_radius + 1e-4
    pinned = " ".join(str(i) for i in layout.pinned_ids)
    bed_half = (layout.length_x / 2 + 0.03, layout.length_y / 2 + 0.03, 0.01)
    eqs = "\n".join(
        f'    <connect name="grasp_{vid}" body1="Fixed_Jaw" body2="flap_{vid}" anchor="0 -0.098 0" active="false" '
        f'solref="0.01 1" solimp="0.95 0.99 0.001"/>'
        for vid in layout.graspable_ids
    )
    # target region (to be exposed): the half of the bed under the free side of the flap
    return f"""
<mujoco model="surgisim_retraction">
  <include file="so_arm100.xml"/>
  <option timestep="{timestep}" cone="elliptic" impratio="10" integrator="discrete"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global offwidth="640" offheight="480"/>
  </visual>
  <asset>
    <material name="bed" rgba="0.55 0.25 0.22 1"/>
    <material name="target" rgba="0.95 0.85 0.2 1"/>
  </asset>
  <worldbody>
    <light pos="0 -0.2 0.8" dir="0 0 -1" directional="true"/>
    <geom name="table" type="plane" size="0.6 0.6 0.01" pos="0 0 {layout.bed_top_z - 0.03:.4f}" rgba="0.3 0.35 0.4 1"/>
    <camera name="endoscope" pos="{cx:.4f} {cy + 0.12:.4f} 0.30" xyaxes="1 0 0 0 0.6 0.8" fovy="60"/>
    <body name="organ_base" pos="{cx:.4f} {cy:.4f} {z_flap:.5f}">
      <joint name="ob_x" type="slide" axis="1 0 0" damping="20" range="-0.05 0.05"/>
      <joint name="ob_y" type="slide" axis="0 1 0" damping="20" range="-0.05 0.05"/>
      <joint name="ob_z" type="slide" axis="0 0 1" damping="20" range="-0.05 0.05"/>
      <geom name="bed" type="box" size="{bed_half[0]:.4f} {bed_half[1]:.4f} {bed_half[2]:.4f}"
            pos="0 0 {-(z_flap - layout.bed_top_z) - bed_half[2]:.5f}" material="bed" mass="0.6" friction="0.3 0.005 0.0001"/>
      <site name="target_center" pos="0 {-layout.length_y / 4:.4f} {-(z_flap - layout.bed_top_z) + 0.0005:.5f}"
            size="0.012 0.012 0.0005" type="box" material="target"/>
      <flexcomp name="flap" type="grid" count="{layout.nx} {layout.ny} 1"
                spacing="{layout.spacing} {layout.spacing} {layout.spacing}" dim="2"
                radius="{layout.vertex_radius}" mass="{mass:.6f}" rgba="0.85 0.45 0.45 1">
        <elasticity young="{tissue.sim_youngs_modulus:.3f}" poisson="{tissue.poisson:.4f}"
                    damping="{tissue.sim_damping:.6f}" thickness="{tissue.thickness:.5f}" elastic2d="both"/>
        <contact selfcollide="none" condim="3" friction="0.4 0.005 0.0001" solref="0.005 1"/>
        <pin id="{pinned}"/>
      </flexcomp>
    </body>
  </worldbody>
  <equality>
{eqs}
  </equality>
  <actuator>
    <position name="ob_x" joint="ob_x" kp="3000" dampratio="1" ctrlrange="-0.05 0.05"/>
    <position name="ob_y" joint="ob_y" kp="3000" dampratio="1" ctrlrange="-0.05 0.05"/>
    <position name="ob_z" joint="ob_z" kp="3000" dampratio="1" ctrlrange="-0.05 0.05"/>
  </actuator>
</mujoco>
"""


@dataclass
class SceneIndex:
    """Integer ids resolved once per compiled model."""

    arm_qpos: np.ndarray
    arm_dof: np.ndarray
    arm_act: np.ndarray
    jaw_qpos: int
    jaw_act: int
    base_act: np.ndarray
    base_qpos: np.ndarray
    grasp_site: int
    jaw_body: int
    organ_body: int
    target_site: int
    flex_id: int
    vertex_body: dict[int, int]
    grasp_eq: dict[int, int]
    flex_vert_adr: int


def build_model(tissue: TissueSpec, layout: FlapLayout | None = None, timestep: float = 0.002) -> tuple[mujoco.MjModel, SceneIndex, FlapLayout]:
    layout = layout or FlapLayout()
    model = mujoco.MjModel.from_xml_string(scene_xml(tissue, layout, timestep), _arm_assets())
    name2id = lambda t, n: mujoco.mj_name2id(model, t, n)  # noqa: E731
    J = mujoco.mjtObj.mjOBJ_JOINT
    arm_j = [name2id(J, n) for n in ARM_JOINTS]
    jaw_j = name2id(J, JAW_JOINT)
    base_j = [name2id(J, n) for n in BASE_JOINTS]
    A = mujoco.mjtObj.mjOBJ_ACTUATOR
    flex_id = name2id(mujoco.mjtObj.mjOBJ_FLEX, "flap")
    vb = {}
    for vid in range(layout.nx * layout.ny):
        bid = name2id(mujoco.mjtObj.mjOBJ_BODY, f"flap_{vid}")
        if bid >= 0:
            vb[vid] = bid
    idx = SceneIndex(
        arm_qpos=np.array([model.jnt_qposadr[j] for j in arm_j]),
        arm_dof=np.array([model.jnt_dofadr[j] for j in arm_j]),
        arm_act=np.array([name2id(A, n) for n in ARM_JOINTS]),
        jaw_qpos=int(model.jnt_qposadr[jaw_j]),
        jaw_act=name2id(A, JAW_JOINT),
        base_act=np.array([name2id(A, n) for n in BASE_JOINTS]),
        base_qpos=np.array([model.jnt_qposadr[j] for j in base_j]),
        grasp_site=name2id(mujoco.mjtObj.mjOBJ_SITE, "grasp_site"),
        jaw_body=name2id(mujoco.mjtObj.mjOBJ_BODY, "Fixed_Jaw"),
        organ_body=name2id(mujoco.mjtObj.mjOBJ_BODY, "organ_base"),
        target_site=name2id(mujoco.mjtObj.mjOBJ_SITE, "target_center"),
        flex_id=flex_id,
        vertex_body=vb,
        grasp_eq={vid: name2id(mujoco.mjtObj.mjOBJ_EQUALITY, f"grasp_{vid}") for vid in layout.graspable_ids},
        flex_vert_adr=int(model.flex_vertadr[flex_id]),
    )
    for name, val in (("grasp_site", idx.grasp_site), ("Fixed_Jaw", idx.jaw_body), ("flap", flex_id)):
        if val < 0:
            raise RuntimeError(f"scene is missing '{name}'")
    # Collision groups.  The SO-ARM100 jaws are much bulkier than a
    # laparoscopic grasper; letting them collide with the flap pushes the
    # tissue away before the bite (grasping itself is constraint-based).
    # Jaws (bit 2) therefore collide with the bed and table but not with the
    # flap (bit 1); the rest of the arm collides with everything.
    jaw_bodies = {idx.jaw_body, name2id(mujoco.mjtObj.mjOBJ_BODY, "Moving_Jaw")}
    for g in range(model.ngeom):
        if model.geom_bodyid[g] in jaw_bodies and model.geom_contype[g] != 0:
            model.geom_contype[g] = 2
            model.geom_conaffinity[g] = 2
    for gname in ("bed", "table"):
        g = name2id(mujoco.mjtObj.mjOBJ_GEOM, gname)
        model.geom_contype[g] = 3
        model.geom_conaffinity[g] = 3
    if os.environ.get("SURGISIM_DEBUG_XML"):
        print(scene_xml(tissue, layout, timestep))
    return model, idx, layout
