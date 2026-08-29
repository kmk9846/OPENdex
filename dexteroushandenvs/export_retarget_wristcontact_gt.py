"""Build wrist+contact training GT from regrind retargets (no MANO, no rollout).

For every trajectory in ``assets/<object>/s<traj>/`` this exports
``results/retarget_gt/<object>/<object>_<traj>_retarget_wristcontact_gt.npz``
whose 500 frames are entirely supervised by the retargeted Allegro hands — the
schema is a superset of the
``*_wristcontact_gt.npz`` contract, adding the conditioning arrays so training
needs no rollout data at all:

* ``wrist_cano`` (500, 18): retarget ``base_link`` poses composed with the URDF
  fixed chain to ``wrist`` (0, 0, -0.095), canonicalised with the per-frame
  ARCTIC object base pose (the same pose ``obj_state`` carries, keeping
  conditioning and supervision in one frame). Column-style (BimArt) rot6d,
  left hand first.
* ``contact`` (500, 2048): per object point, nearest Euclidean distance to the
  sampled Allegro collision surface (left 1024 | right 1024). Hands are placed
  by numpy FK of the xArm URDF's Allegro subtree (identical revolute joints to
  the regrind URDF the retarget used); surface sampling matches the 04_01
  robot rollout exactly (same links, seed 314159, 4096-point allocation).
* ``contact_pts`` (500, 1024, 3): the object points articulated with the ARCTIC
  joint angle, in the base-canonical frame.

Any ARCTIC object works as long as it has ``assets/<object>/s<traj>/*_{left,
right}.npz`` retargets, an ``arctic_assets/object_urdf/<object>.urdf`` with
``bottom``/``top`` links and one revolute joint, and a centroid/scale entry in
``assets/arctic_assets/object_cano_stats.json`` (all 11 ARCTIC objects plus
own_microwave qualify; custom objects may reuse their category's constants).
* ``obj_cano_bps`` (500, 1024, 3): ``contact_pts`` mapped through the unit-sphere
  normalisation (same centroid/scale as the rollout export).
* ``obj_state`` (500, 7): layout [articulation, base rotvec3, trans3].
* ``valid`` (500,): all-finite flags.

Timeline: the deployment tracking loop steps the x2-upsampled replay sequence
from ``start_step=30``, so frame ``t`` corresponds to raw ARCTIC frame
``30 + t/2``; the retargets are exact x4 upsamples of the raw sequences
(verified per trajectory against ARCTIC ``mano_joint_coords``), giving::

    retarget_index(t) = 4 * (30 + t/2) = 120 + 2 t          (exact integers)

Multi-embodiment (2026-08-15): ``--robot shadow`` exports the same GT from the
Shadow retargets under ``assets/retarget/shadow/`` into
``results/retarget_gt_shadow/``. Shadow FK was pinned against the retarget
``robot_keypoints`` (0.0mm at every link): base pose = ``forearm`` (wxyz quat,
same as Allegro), 24 joint columns in URDF document order (WRJ2, WRJ1,
FFJ4..1, MFJ4..1, RFJ4..1, LFJ5..1, THJ5..1); ``wrist_cano`` is the ``palm``
link pose, matching the embodiment-token frame. Trajectory keys are aligned to
the Allegro folder convention per object (mixed ``s_XX``/``sXX`` legacy), so
holdout names match across robots in the multi-robot trainer.

Run (objdex env):
    python export_retarget_wristcontact_gt.py --object all
    python export_retarget_wristcontact_gt.py --object all --robot shadow
    python export_retarget_wristcontact_gt.py --object all --robot paxini
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from retarget_wrist_targets import resolve_retarget_files
from rollout_data_utils import (
    CONTACT_WIDTH,
    N_OBJECT_POINTS,
    T,
    atomic_write_json,
    hinge_child_pose,
    load_collision_meshes,
    object_points_world,
    origin_matrix,
    parse_revolute_joint,
    pose_matrix,
    sample_collision_meshes,
)

REPO = Path(__file__).resolve().parents[1]
RIGHT_URDF = REPO / "assets/urdf/xarm6_allegro/xarm6/xarm6_allegro_right.urdf"
LEFT_URDF = REPO / "assets/urdf/xarm6_allegro/xarm6/xarm6_allegro_left.urdf"
OBJECT_URDF_DIR = REPO / "assets/arctic_assets/object_urdf"
CANO_STATS_JSON = REPO / "assets/arctic_assets/object_cano_stats.json"
# Optional consistency anchors from the 04_01 robot rollout (checked if present).
ROLLOUT_DIR = REPO / "dexteroushandenvs/results/rollout_data"

# Frame t <-> raw ARCTIC frame RAW_OFFSET + t/2 <-> retarget index 120 + 2t.
RAW_OFFSET = 30
RETARGET_UPSAMPLE = 4
RETARGET_STRIDE = 2  # RETARGET_UPSAMPLE * raw stride 0.5
HAND_SURFACE_POINTS = 4096  # extract_rollout_data.py --hand_surface_points
HAND_SAMPLE_SEED = 314159
OBJECT_SAMPLE_SEED = 271828  # extract_rollout_data.py object sampling
WRIST_OFFSET = np.array([0.0, 0.0, -0.095])
CONTACT_LINK_SELECTOR = (
    lambda name: name == "base_link"
    or (name.startswith("link_") and name.endswith((".0", ".0_tip")))
)

ROBOTS = {
    "allegro": {
        "left_urdf": LEFT_URDF,
        "right_urdf": RIGHT_URDF,
        "dof": 16,
        "assets_root": REPO / "assets/retarget/allegro",
        "output_root": REPO / "dexteroushandenvs/results/retarget_gt",
    },
    "shadow": {
        "left_urdf": REPO / "assets/urdf/shadow_hand/shadow_hand_left.urdf",
        "right_urdf": REPO / "assets/urdf/shadow_hand/shadow_hand_right.urdf",
        "dof": 24,
        # Pinned by FK-vs-robot_keypoints probe (0.0mm): base = forearm pose,
        # joints in URDF document order. Hand surface = palm subtree; the
        # wrist target is the palm link, matching the embodiment-token frame.
        "root_link": "forearm",
        "wrist_link": "palm",
        "surface_root": "palm",
        "assets_root": REPO / "assets/retarget/shadow",
        "output_root": REPO / "dexteroushandenvs/results/retarget_gt_shadow",
    },
    "paxini": {
        # PaXini DexH13: 4 fingers x 4 DOF = 16 revolute joints, no pinky.
        # Base = URDF root ``base_link`` (the Drake floating base of the
        # retargeter), joints in URDF document order (index, middle, ring,
        # thumb; joint_0..3 each) — confirm via fk_vs_keypoints in the report
        # (expect ~0mm like Shadow). Link names carry the side prefix, hence
        # the ``{side}`` placeholder. wrist_cano = palm link = token frame
        # (export_robot_structure_tokens.py ROBOTS["paxini"]).
        "left_urdf": REPO / "assets/urdf/xarm6_paxini/paxini/dexh13_hand_left_description.urdf",
        "right_urdf": REPO / "assets/urdf/xarm6_paxini/paxini/dexh13_hand_right_description.urdf",
        "dof": 16,
        "root_link": "base_link",
        "wrist_link": "{side}_palm_link",
        "surface_root": "base_link",
        "assets_root": REPO / "assets/retarget/paxini",
        "output_root": REPO / "dexteroushandenvs/results/retarget_gt_paxini",
    },
    "xhand": {
        # XHand: base = URDF root ``{side}_hand_link`` = palm = wrist/token
        # frame (fk_vs_keypoints must be ~0 like the other hands). 12 revolute
        # joints in document order. The retargeter's floating-base frame is the
        # URDF hand_link rotated by a per-side constant 180-deg flip (probed
        # 2026-08-28 via palm-fixed keypoints: right about (1,1,0)/sqrt2, left
        # about (1,-1,0)/sqrt2; FK-vs-keypoints 0.2 mm after the fix), so
        # ``base_fix`` right-multiplies the loaded base pose.
        "base_fix": {
            "right": np.array(
                [[0.0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]
            ),
            "left": np.array(
                [[0.0, -1, 0, 0], [-1, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]
            ),
        },
        "left_urdf": REPO / "assets/urdf/xhand/xhand_left_hand.urdf",
        "right_urdf": REPO / "assets/urdf/xhand/xhand_right_hand.urdf",
        "dof": 12,
        "root_link": "{side}_hand_link",
        "wrist_link": "{side}_hand_link",
        "surface_root": "{side}_hand_link",
        "assets_root": REPO / "assets/retarget/xhand",
        "output_root": REPO / "dexteroushandenvs/results/retarget_gt_xhand",
    },
}


def wxyz_to_xyzw(quaternion: np.ndarray) -> np.ndarray:
    return np.asarray(quaternion, dtype=np.float64)[..., [1, 2, 3, 0]]


class AllegroFK:
    """Vectorised FK for the Allegro subtree (base_link down) of a URDF."""

    def __init__(self, urdf_path: Path):
        root = ET.parse(urdf_path).getroot()
        children: dict[str, list] = {}
        for joint in root.findall("joint"):
            parent = joint.find("parent").get("link")
            child = joint.find("child").get("link")
            joint_type = joint.get("type")
            origin = origin_matrix(joint.find("origin"))
            axis = None
            drake_index = None
            if joint_type == "revolute":
                axis_node = joint.find("axis")
                axis = np.fromstring(axis_node.get("xyz"), sep=" ", dtype=np.float64)
                name = joint.get("name")
                if not name.startswith("joint_"):
                    continue  # arm joint; not part of the hand subtree
                # Drake position order: column j of robot_joints == joint_j.0
                drake_index = int(float(name.split("_", 1)[1]))
            elif joint_type != "fixed":
                continue
            children.setdefault(parent, []).append((child, origin, axis, drake_index))
        # Breadth-first order guarantees parents are computed before children.
        self.edges = []
        queue = ["base_link"]
        while queue:
            parent = queue.pop(0)
            for child, origin, axis, drake_index in children.get(parent, []):
                self.edges.append((parent, child, origin, axis, drake_index))
                queue.append(child)
        if len(self.edges) < 20:
            raise RuntimeError(f"Unexpected Allegro subtree in {urdf_path}")

    def link_poses(
        self, base_pose_mats: np.ndarray, joints_drake: np.ndarray
    ) -> dict[str, np.ndarray]:
        """(F,4,4) base_link poses + (F,16) Drake-order angles -> name->(F,4,4)."""
        poses = {"base_link": base_pose_mats}
        for parent, child, origin, axis, drake_index in self.edges:
            local = poses[parent] @ origin
            if axis is not None:
                spin = np.zeros((len(joints_drake), 4, 4))
                spin[:, 3, 3] = 1.0
                spin[:, :3, :3] = Rotation.from_rotvec(
                    joints_drake[:, drake_index, None] * axis[None]
                ).as_matrix()
                local = local @ spin
            poses[child] = local
        return poses


class GenericHandFK:
    """Vectorised FK below ``root_link``; joint columns in URDF document order.

    The document-order convention was verified against the Shadow retargets:
    with base = forearm every ``robot_keypoints`` entry coincides with a link
    origin to 0.0mm, which pins base frame, quat convention and column order
    simultaneously.
    """

    def __init__(self, urdf_path: Path, root_link: str, dof: int):
        root = ET.parse(urdf_path).getroot()
        order = [
            joint.get("name")
            for joint in root.findall("joint")
            if joint.get("type") == "revolute"
        ]
        if len(order) != dof:
            raise ValueError(
                f"{urdf_path.name}: {len(order)} revolute joints, expected {dof}"
            )
        column = {name: index for index, name in enumerate(order)}
        children: dict[str, list] = {}
        for joint in root.findall("joint"):
            joint_type = joint.get("type")
            if joint_type not in ("fixed", "revolute"):
                continue
            axis = None
            index = None
            if joint_type == "revolute":
                axis = np.fromstring(
                    joint.find("axis").get("xyz"), sep=" ", dtype=np.float64
                )
                index = column[joint.get("name")]
            children.setdefault(joint.find("parent").get("link"), []).append(
                (joint.find("child").get("link"), origin_matrix(joint.find("origin")), axis, index)
            )
        self.edges = []
        queue = [root_link]
        while queue:
            parent = queue.pop(0)
            for child, origin, axis, index in children.get(parent, []):
                self.edges.append((parent, child, origin, axis, index))
                queue.append(child)
        if not self.edges:
            raise RuntimeError(f"No subtree below {root_link!r} in {urdf_path}")
        self.root_link = root_link

    def link_poses(
        self, base_pose_mats: np.ndarray, joints: np.ndarray
    ) -> dict[str, np.ndarray]:
        poses = {self.root_link: base_pose_mats}
        for parent, child, origin, axis, index in self.edges:
            local = poses[parent] @ origin
            if axis is not None:
                spin = np.zeros((len(joints), 4, 4))
                spin[:, 3, 3] = 1.0
                spin[:, :3, :3] = Rotation.from_rotvec(
                    joints[:, index, None] * axis[None]
                ).as_matrix()
                local = local @ spin
            poses[child] = local
        return poses


def descendant_links(urdf_path: Path, root_link: str) -> set:
    """All links at or below ``root_link`` (for the hand-surface selector)."""
    root = ET.parse(urdf_path).getroot()
    children: dict[str, list] = {}
    for joint in root.findall("joint"):
        children.setdefault(joint.find("parent").get("link"), []).append(
            joint.find("child").get("link")
        )
    result, queue = {root_link}, [root_link]
    while queue:
        for child in children.get(queue.pop(0), []):
            if child not in result:
                result.add(child)
                queue.append(child)
    return result


def legacy_traj_key(traj_raw: str, object_name: str) -> str:
    """Align a folder-derived trajectory id to the Allegro naming convention.

    The historical assets used ``s_XX_XX`` folders for some objects (box,
    ketchup, waffleiron) and ``sXX_XX`` for others, and the GT filenames (and
    thus every trainer/holdout key) inherited that mix. Shadow folders are
    uniformly ``s_XX_XX``, so its ids are renamed to whatever the Allegro
    folder for the same object uses; without an Allegro reference the raw id
    passes through.
    """
    allegro_object = ROBOTS["allegro"]["assets_root"] / object_name
    if not allegro_object.is_dir():
        return traj_raw
    uses_underscore = any(
        folder.name.startswith("s_") for folder in allegro_object.iterdir()
    )
    return ("_" if uses_underscore else "") + traj_raw.lstrip("_")


def hand_key(data: "np.lib.npyio.NpzFile", stem: str, side: str) -> str:
    """Support both per-hand ('robot_pos') and suffixed ('robot_pos_left') files."""
    if f"{stem}_{side}" in data.files:
        return f"{stem}_{side}"
    if stem in data.files:
        return stem
    raise KeyError(f"{stem}[_{side}] missing; available: {sorted(data.files)}")


def load_hand(npz_path: Path, side: str, indices: np.ndarray, dof: int = 16):
    with np.load(npz_path, allow_pickle=False) as data:
        position = np.asarray(
            data[hand_key(data, "robot_pos", side)], dtype=np.float64
        )[indices]
        quaternion = wxyz_to_xyzw(data[hand_key(data, "robot_quat", side)][indices])
        joints = np.asarray(
            data[hand_key(data, "robot_joints", side)], dtype=np.float64
        )[indices]
        keypoints = np.asarray(
            data[hand_key(data, "robot_keypoints", side)], dtype=np.float64
        )[indices]
        object_pose = np.concatenate(
            [
                np.asarray(data["object_pos"], dtype=np.float64)[indices],
                wxyz_to_xyzw(data["object_quat"][indices]),
            ],
            axis=1,
        )
        object_joint = np.asarray(data["object_joint"], dtype=np.float64)[indices]
    if joints.shape[1] != dof:
        raise ValueError(f"{side} robot_joints has {joints.shape[1]} DOFs, expected {dof}")
    base_mats = np.zeros((len(indices), 4, 4))
    base_mats[:, 3, 3] = 1.0
    base_mats[:, :3, :3] = Rotation.from_quat(quaternion).as_matrix()
    base_mats[:, :3, 3] = position
    return base_mats, joints, keypoints, object_pose, object_joint


def keypoint_report(link_poses: dict[str, np.ndarray], keypoints: np.ndarray) -> dict:
    """Nearest link-origin distance per retarget keypoint (FK sanity signal)."""
    frames = np.arange(0, keypoints.shape[0], 100)
    origins = np.stack([pose[frames][:, :3, 3] for pose in link_poses.values()], axis=1)
    distance = np.linalg.norm(
        origins[:, :, None, :] - keypoints[frames][:, None, :, :], axis=-1
    ).min(axis=1)
    return {"median_m": float(np.median(distance)), "max_m": float(distance.max())}


def object_urdf(object_name: str) -> Path:
    path = OBJECT_URDF_DIR / f"{object_name}.urdf"
    if not path.is_file():
        raise FileNotFoundError(f"No ARCTIC URDF for {object_name!r}: {path}")
    return path


def available_trajectories(assets_root: Path, object_name: str) -> list[str]:
    result = []
    folder_root = assets_root / object_name
    if not folder_root.is_dir():
        raise FileNotFoundError(f"No asset folder for {object_name!r}: {folder_root}")
    for folder in sorted(folder_root.iterdir()):
        if not folder.is_dir() or not folder.name.startswith("s"):
            continue
        if list(folder.glob("*_left.npz")) and list(folder.glob("*_right.npz")):
            result.append(folder.name[1:])
    if not result:
        raise FileNotFoundError(f"No retarget trajectories under {folder_root}")
    return result


def available_objects(assets_root: Path) -> list[str]:
    """Asset folders that hold at least one complete bimanual retarget."""
    result = []
    for folder in sorted(assets_root.iterdir()):
        if not folder.is_dir():
            continue
        try:
            available_trajectories(assets_root, folder.name)
        except FileNotFoundError:
            continue
        result.append(folder.name)
    if not result:
        raise FileNotFoundError(f"No retarget objects under {assets_root}")
    return result


def export_trajectory(
    object_name: str,
    traj: str,
    output_dir: Path,
    fks: dict,
    hand_samples: dict,
    object_samples,
    hinge: dict,
    mesh_centroid: np.ndarray,
    mesh_scale: float,
    robot: dict,
    traj_key: str | None = None,
) -> dict:
    traj_key = traj if traj_key is None else traj_key
    left_file, right_file = resolve_retarget_files(
        "auto", object_name, traj, assets_root=str(robot["assets_root"])
    )
    indices = RETARGET_UPSAMPLE * RAW_OFFSET + np.arange(T) * RETARGET_STRIDE
    with np.load(right_file) as probe:
        frames = probe[hand_key(probe, "robot_pos", "right")].shape[0]
    if indices[-1] >= frames:
        raise ValueError(f"{traj}: retarget has {frames} frames, need {indices[-1] + 1}")

    report: dict = {"left": str(left_file), "right": str(right_file)}
    hand_world: dict[str, np.ndarray] = {}
    wrist_mats: dict[str, np.ndarray] = {}
    for side, npz_path in (("left", left_file), ("right", right_file)):
        base_mats, joints, keypoints, object_pose, object_joint = load_hand(
            npz_path, side, indices, robot["dof"]
        )
        base_fix = robot.get("base_fix", {}).get(side)
        if base_fix is not None:
            base_mats = base_mats @ base_fix
        link_poses = fks[side].link_poses(base_mats, joints)
        samples = hand_samples[side]
        world = np.empty((T, HAND_SURFACE_POINTS, 3))
        for label, name in enumerate(samples.names):
            mask = samples.labels == label
            pose = link_poses[name]
            world[:, mask] = (
                np.einsum("fij,pj->fpi", pose[:, :3, :3], samples.points[mask])
                + pose[:, None, :3, 3]
            )
        hand_world[side] = world
        if "wrist_link" in robot:
            # Articulated wrist chain (Shadow WRJ1/2): the target frame is the
            # FK pose of the wrist link, matching the embodiment-token frame.
            wrist = link_poses[robot["wrist_link"].format(side=side)].copy()
        else:
            wrist = base_mats.copy()
            wrist[:, :3, 3] += np.einsum("fij,j->fi", base_mats[:, :3, :3], WRIST_OFFSET)
        wrist_mats[side] = wrist
        report[f"fk_vs_keypoints_{side}"] = keypoint_report(link_poses, keypoints)

    # Wrist, contact, conditioning — all in/against the ARCTIC object trajectory.
    wrist_cano = np.empty((T, 18), dtype=np.float32)
    contact = np.empty((T, CONTACT_WIDTH), dtype=np.float32)
    contact_pts = np.empty((T, N_OBJECT_POINTS, 3), dtype=np.float32)
    obj_state = np.empty((T, 7), dtype=np.float32)
    for frame in range(T):
        base_pose = object_pose[frame]
        base = pose_matrix(base_pose)
        base_inverse = np.linalg.inv(base)
        door_pose = hinge_child_pose(base_pose, float(object_joint[frame]), hinge)
        world = object_points_world(
            object_samples.points, object_samples.labels, base_pose, door_pose
        )
        for model_index, side in enumerate(("left", "right")):  # contract: left first
            distances, _ = cKDTree(hand_world[side][frame]).query(world, k=1)
            contact[
                frame, model_index * N_OBJECT_POINTS : (model_index + 1) * N_OBJECT_POINTS
            ] = distances
            relative = base_inverse @ wrist_mats[side][frame]
            offset = model_index * 9
            wrist_cano[frame, offset : offset + 3] = relative[:3, 3]
            wrist_cano[frame, offset + 3 : offset + 9] = np.concatenate(
                (relative[:3, 0], relative[:3, 1])
            )
        contact_pts[frame] = (world - base[:3, 3]) @ base[:3, :3]
        obj_state[frame, 0] = object_joint[frame]
        obj_state[frame, 1:4] = Rotation.from_quat(base_pose[3:7]).as_rotvec()
        obj_state[frame, 4:7] = base_pose[:3]
    obj_cano_bps = ((contact_pts - mesh_centroid) * mesh_scale).astype(np.float32)

    valid = (
        np.isfinite(wrist_cano).all(axis=1)
        & np.isfinite(contact).all(axis=1)
        & np.isfinite(contact_pts).all(axis=(1, 2))
        & np.isfinite(obj_state).all(axis=1)
    )
    if not valid.all() or np.any(contact < 0):
        raise ValueError(f"{traj}: non-finite frames or negative distances")

    output = output_dir / f"{object_name}_{traj_key}_retarget_wristcontact_gt.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        wrist_cano=wrist_cano,
        contact=contact,
        contact_pts=contact_pts,
        obj_cano_bps=obj_cano_bps,
        obj_state=obj_state,
        valid=valid,
    )
    report.update(
        {
            "output": str(output),
            "door_range_rad": [float(object_joint.min()), float(object_joint.max())],
            "contact_near_2cm_fraction": float(np.mean(contact < 0.02)),
        }
    )
    return report


def export_object(
    object_name: str,
    traj_index: str,
    output_root: Path,
    fks: dict,
    hand_samples: dict,
    mesh_dict: dict,
    robot: dict,
) -> int:
    """Export every requested trajectory of one object; returns the count."""
    urdf = object_urdf(object_name)
    trajectories = (
        available_trajectories(robot["assets_root"], object_name)
        if traj_index == "all"
        else [traj_index]
    )
    object_samples = sample_collision_meshes(
        load_collision_meshes(urdf, lambda name: name in {"bottom", "top"}),
        N_OBJECT_POINTS,
        minimum=128,
        seed=OBJECT_SAMPLE_SEED,
    )
    hinge = parse_revolute_joint(urdf)

    # Anchor against the microwave 04_01 rollout artifacts when they exist:
    # identical object sampling guarantees contact compatibility with them.
    # (Allegro only — the anchors were produced with the Allegro rollout.)
    rollout_points = ROLLOUT_DIR / "points_04_01.npy"
    if robot.get("name") == "allegro" and object_name == "microwave" and rollout_points.is_file():
        if not np.allclose(object_samples.points, np.load(rollout_points), atol=1e-6):
            raise AssertionError("Object surface sampling diverged from the rollout export")

    if object_name not in mesh_dict:
        raise KeyError(
            f"{object_name!r} is not in {CANO_STATS_JSON.name}; "
            f"available: {sorted(mesh_dict)}"
        )
    mesh = mesh_dict[object_name]
    mesh_centroid = np.asarray(mesh["centroid"], dtype=np.float32)
    mesh_scale = float(mesh["scale"])

    output_dir = output_root / object_name
    report = {
        "object": object_name,
        "object_urdf": str(urdf),
        "timeline": {
            "raw_offset": RAW_OFFSET,
            "raw_stride": 0.5,
            "retarget_index": "120 + 2t",
        },
        "trajectories": {},
    }
    for traj in trajectories:
        traj_key = legacy_traj_key(traj, object_name)
        entry = export_trajectory(
            object_name, traj, output_dir, fks, hand_samples, object_samples,
            hinge, mesh_centroid, mesh_scale, robot, traj_key,
        )
        report["trajectories"][traj_key] = entry
        fk_max = max(
            entry["fk_vs_keypoints_left"]["max_m"],
            entry["fk_vs_keypoints_right"]["max_m"],
        )
        print(
            f"[{object_name} {traj}] joint {entry['door_range_rad'][0]:.2f}.."
            f"{entry['door_range_rad'][1]:.2f} rad, "
            f"contact<2cm {entry['contact_near_2cm_fraction'] * 100:.1f}%, "
            f"fk-keypoint max {fk_max * 1000:.1f}mm -> {Path(entry['output']).name}"
        )
    atomic_write_json(output_dir / "export_report.json", report)
    return len(trajectories)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--object", default="microwave",
        help="'all' exports every assets/<object>/ folder that has retargets",
    )
    parser.add_argument("--traj_index", default="all", help="'all' or e.g. 04_01")
    parser.add_argument("--robot", default="allegro", choices=sorted(ROBOTS))
    parser.add_argument(
        "--output_dir", type=Path, default=None,
        help="defaults to the robot's output root (retarget_gt[_<robot>])",
    )
    args = parser.parse_args()
    robot = dict(ROBOTS[args.robot], name=args.robot)
    output_root = args.output_dir or robot["output_root"]

    objects = (
        available_objects(robot["assets_root"])
        if args.object == "all"
        else [args.object]
    )
    if args.object == "all" and args.traj_index != "all":
        parser.error("--traj_index must be 'all' when --object is 'all'")

    # Hand geometry is object-independent: sample once, reuse for every object.
    if args.robot == "allegro":
        fks = {"left": AllegroFK(robot["left_urdf"]), "right": AllegroFK(robot["right_urdf"])}
        selectors = {side: CONTACT_LINK_SELECTOR for side in ("left", "right")}
    else:
        fks = {
            side: GenericHandFK(
                robot[f"{side}_urdf"], robot["root_link"].format(side=side), robot["dof"]
            )
            for side in ("left", "right")
        }
        selectors = {
            side: (
                lambda name, links=descendant_links(
                    robot[f"{side}_urdf"], robot["surface_root"].format(side=side)
                ): name in links
            )
            for side in ("left", "right")
        }
    hand_samples = {
        side: sample_collision_meshes(
            load_collision_meshes(robot[f"{side}_urdf"], selectors[side]),
            HAND_SURFACE_POINTS,
            minimum=32,
            seed=HAND_SAMPLE_SEED,
        )
        for side in ("left", "right")
    }
    meta_path = ROLLOUT_DIR / "meta_common.json"
    if args.robot == "allegro" and meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        for side in ("left", "right"):
            if hand_samples[side].allocations != meta["contact"][f"{side}_allocations"]:
                raise AssertionError(f"{side} hand allocations diverged from the rollout")
    mesh_dict = json.loads(CANO_STATS_JSON.read_text())

    total = 0
    for object_name in objects:
        total += export_object(
            object_name, args.traj_index, output_root, fks, hand_samples,
            mesh_dict, robot,
        )
    print(
        f"Exported {total} trajectories across {len(objects)} object(s) "
        f"to {output_root}"
    )


if __name__ == "__main__":
    main()
