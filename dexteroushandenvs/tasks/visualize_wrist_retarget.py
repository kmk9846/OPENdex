"""Isaac Gym viewer for retarget-supervised wrist/contact predictions.

Replays an ARCTIC object trajectory and shows, per frame:
  - Allegro hands (blue = right, red = left) posed at the PREDICTED wrist
    (fingers held flat — only the wrist pose is being inspected)
  - RGB axis triads at the retarget-GT wrist (the training target)
  - the predicted contact heatmap smoothed over the object surface

Data comes from a ``tasks/train_wrist_retarget.py`` run (``pred_<traj>.npz``)
plus the matching ``results/retarget_gt`` GT file (object trajectory).
Everything is kinematic playback.

``--show`` picks what is drawn: ``robot`` (hands + GT triads only, no object),
``map`` (object + contact heatmap), ``both`` (default).

``--wrist_axes`` draws the GT wrist triads as thick axes instead of the default
1-pixel lines, with the same knobs as ``visualize_human.py``.

Run (objdex env, after training):
    python tasks/visualize_wrist_retarget.py --run retarget_all --object microwave --traj 04_01
    python tasks/visualize_wrist_retarget.py --run retarget_all --object microwave --traj 04_01 \
        --wrist_axes --axis_width 0.005 --axis_lines 24 --axis_len 0.1
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from isaacgym import gymapi  # import Isaac Gym before torch/numpy heavy deps
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from rollout_data_utils import (  # noqa: E402
    hinge_child_pose,
    load_collision_meshes,
    object_points_world,
    parse_revolute_joint,
    sample_collision_meshes,
)

OUT_ROOT = REPO / "results/wrist_retarget"
GT_DIR = REPO / "results/retarget_gt"
ASSETS_ROOT = REPO.parent / "assets"
OBJECT_URDF_DIR = ASSETS_ROOT / "arctic_assets/object_urdf"
ALLEGRO_ROOT = Path("/home/david/ICRA_2026/simTest/urdf/allegro")
ALLEGRO_URDFS = {"right": "allegro_hand_right.urdf", "left": "allegro_hand_left.urdf"}
T = 500
N_PTS = 1024
HAND_SLICES = {"left": slice(0, 9), "right": slice(9, 18)}
OBJECT_SAMPLE_SEED = 271828
CONTROL_DT = 1.0 / 60.0
# wrist virtual link sits 9.5 cm down base_link z (palm -0.065, wrist -0.03).
BASE_TO_WRIST = np.eye(4)
BASE_TO_WRIST[2, 3] = -0.095
IDENTITY_POSE = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
# 논문 피규어용 색: 비접촉 = 물체 기본색(살구색). 접촉으로 갈수록 따뜻한
# 적색. heatmap_colors 끝색과 물체색을 동일하게 둬 밴드가 물체로 매끄럽게 수렴한다.
NO_CONTACT_RGB = (0.97, 0.84, 0.57)  


def parse_options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="mw_retarget_all")
    parser.add_argument("--object", default="microwave")
    parser.add_argument("--traj", default="04_01")
    parser.add_argument(
        "--object-urdf", type=Path, default=None,
        help="object URDF to draw, sample and articulate; default: "
             "assets/arctic_assets/object_urdf/<object>.urdf. Point this at a scaled "
             "URDF when the prediction was made for a resized object, otherwise the "
             "viewer draws the original size under a prediction made for another one",
    )
    parser.add_argument(
        "--contact-side", choices=("combined", "left", "right"), default="combined"
    )
    parser.add_argument(
        "--show",
        choices=("both", "robot", "map"),
        default="both",
        help="robot = hands (+GT triads) only (no object), map = object + heatmap, both = all",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument(
        "--frames", type=int, default=0, help="exit after N frames (0 = loop forever)"
    )
    parser.add_argument("--hide-gt", action="store_true", help="hide GT wrist triads")
    parser.add_argument("--hide-heatmap", action="store_true")
    parser.add_argument(
        "--wrist_axes", action="store_true",
        help="draw the GT wrist triads thick (default is a 1px line per axis)",
    )
    parser.add_argument(
        "--axis_len", type=float, default=None,
        help="triad axis length in metres (default: $VIS_GIZMO_SIZE, else 0.08)",
    )
    parser.add_argument(
        "--axis_width", type=float, default=0.0025,
        help="triad axis radius in metres; only used with --wrist_axes, since Isaac Gym "
             "lines are 1px and thickness is faked with a bundle of parallel lines",
    )
    parser.add_argument(
        "--axis_lines", type=int, default=12,
        help="parallel lines per axis ring; only used with --wrist_axes",
    )
    options = parser.parse_args()
    if not 0 <= options.start_frame < T:
        parser.error(f"--start-frame must be in [0, {T - 1}]")
    if options.wrist_axes and options.hide_gt:
        parser.error("--wrist_axes and --hide-gt both act on the GT triads; pick one")
    return options


def rot6d_to_matrix(r6: np.ndarray) -> np.ndarray:
    a1, a2 = r6[:3], r6[3:6]
    b1 = a1 / max(np.linalg.norm(a1), 1e-8)
    a2 = a2 - np.dot(b1, a2) * b1
    b2 = a2 / max(np.linalg.norm(a2), 1e-8)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=-1)


def state_matrix(state: np.ndarray) -> np.ndarray:
    """obj_state row [arti, rotvec3, trans3] -> world_from_object (4,4)."""
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_rotvec(state[1:4].astype(np.float64)).as_matrix()
    matrix[:3, 3] = state[4:7]
    return matrix


def wrist9_matrix(block: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rot6d_to_matrix(block[3:9].astype(np.float64))
    matrix[:3, 3] = block[:3]
    return matrix


def matrix_transform(matrix: np.ndarray) -> gymapi.Transform:
    quaternion = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    transform = gymapi.Transform()
    transform.p = gymapi.Vec3(*matrix[:3, 3].astype(float).tolist())
    transform.r = gymapi.Quat(*quaternion.astype(float).tolist())
    return transform


def asset_options() -> gymapi.AssetOptions:
    options = gymapi.AssetOptions()
    options.fix_base_link = False
    options.disable_gravity = True
    options.default_dof_drive_mode = int(gymapi.DOF_MODE_POS)
    options.use_mesh_materials = True
    options.collapse_fixed_joints = False
    options.flip_visual_attachments = False
    return options


def create_actor(gym, sim, env, root: Path, urdf: str, name: str, color=None):
    asset = gym.load_asset(sim, str(root), urdf, asset_options())
    if asset is None:
        raise RuntimeError(f"Failed to load asset: {root / urdf}")
    actor = gym.create_actor(env, asset, gymapi.Transform(), name, 0, 1)
    if color is not None:
        for body in range(gym.get_actor_rigid_body_count(env, actor)):
            gym.set_rigid_body_color(
                env, actor, body, gymapi.MESH_VISUAL, gymapi.Vec3(*color)
            )
    dof_count = gym.get_actor_dof_count(env, actor)
    if dof_count:
        properties = gym.get_actor_dof_properties(env, actor)
        properties["driveMode"].fill(int(gymapi.DOF_MODE_POS))
        properties["stiffness"].fill(1000.0)
        properties["damping"].fill(50.0)
        gym.set_actor_dof_properties(env, actor, properties)
    return actor


def set_actor_root(gym, env, actor, matrix: np.ndarray) -> None:
    root = gym.get_actor_rigid_body_handle(env, actor, 0)
    gym.set_rigid_transform(env, root, matrix_transform(matrix))


def set_actor_dofs(gym, env, actor, positions: np.ndarray) -> None:
    states = np.zeros(len(positions), dtype=gymapi.DofState.dtype)
    states["pos"] = positions.astype(np.float32)
    states["vel"] = 0.0
    gym.set_actor_dof_states(env, actor, states, gymapi.STATE_ALL)
    gym.set_actor_dof_position_targets(env, actor, positions.astype(np.float32))


def heatmap_colors(distances: np.ndarray, max_distance: float, gamma: float) -> np.ndarray:
    # 논문용 톤: 접촉(거리 0)=깊은 적색 -> 멀어질수록 주황·앰버·크림 -> 비접촉=물체색으로
    # 수렴하는 '따뜻한 단색 계열'(analogous) 램프. 강한 무지개 대비 대신 조화로운 색.
    normalized = np.power(np.clip(distances / max_distance, 0.0, 1.0), gamma)
    stops = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float32)
    palette = np.array(
        [
            [0.70, 0.10, 0.18],   # 0.0  접촉    깊은 크림슨
            [0.86, 0.29, 0.22],   #             벽돌빛 주홍
            [0.94, 0.51, 0.29],   #             따뜻한 주황
            [0.97, 0.73, 0.44],   #             앰버 / 골드
            [0.93, 0.87, 0.72],   #             옅은 크림
            list(NO_CONTACT_RGB), # 1.0  비접촉  물체 기본색으로 수렴
        ],
        dtype=np.float32,
    )
    return np.stack(
        [np.interp(normalized, stops, palette[:, channel]) for channel in range(3)],
        axis=-1,
    ).astype(np.float32)


def add_contact_points(gym, viewer, env, points, colors, size):
    # 컨택트 밴드만 점으로 얹는다(색은 build_dense_heatmap에서 미리 계산됨 -> 렌더
    # 루프 부담 없음). 나머지 표면은 물체 메시 기본색(NO_CONTACT_RGB)이 그대로 보여 솔리드하게.
    if len(points) == 0:
        return
    offsets = np.eye(3, dtype=np.float32) * size
    starts = (points[:, None, :] - offsets[None, :, :]).reshape(-1, 3)
    ends = (points[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    vertices = np.stack([starts, ends], axis=1).astype(np.float32)
    line_colors = np.repeat(colors, 3, axis=0).astype(np.float32)
    gym.add_lines(viewer, env, len(starts), vertices.reshape(-1), line_colors.reshape(-1))


def camera_line(prefix: str, cam_pos, cam_quat, center) -> str:
    """Format the viewer camera pose as paste-ready VIS_CAM_* env values.

    The look-at target is recovered from the camera's forward axis (the +z
    column of the viewer camera rotation, measured empirically) so
    rotation-only adjustments survive too.
    """
    x, y, z, w = cam_quat
    forward = np.array([
        2.0 * (x * z + y * w),
        2.0 * (y * z - x * w),
        1.0 - 2.0 * (x * x + y * y),
    ])
    dist = max(float(np.linalg.norm(center - cam_pos)), 0.2)
    target = cam_pos + forward * dist
    off = cam_pos - center
    toff = target - center
    return (
        '%s VIS_CAM_OFFSET="%.3f,%.3f,%.3f" VIS_CAM_TARGET="%.3f,%.3f,%.3f"'
        % (prefix, *off.tolist(), *toff.tolist())
    )


def thick_axis_segments(
    origin: np.ndarray, direction: np.ndarray, length: float, radius: float, ring: int
) -> np.ndarray:
    """A fat axis as a bundle of parallel line segments (mirrors visualize_human.py).

    Isaac Gym's add_lines is always 1 pixel wide, so thickness has to be faked: one
    centre segment plus `ring` copies offset onto a circle of `radius` perpendicular to
    `direction`. Returns (1 + ring, 6) float32 -- [x0 y0 z0 x1 y1 z1] per segment.
    """
    d = np.asarray(direction, dtype=np.float64)
    d = d / (np.linalg.norm(d) + 1e-12)
    # any vector not parallel to d, so the cross products stay well-conditioned
    seed = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(d, seed)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)

    angles = 2.0 * np.pi * np.arange(max(0, ring)) / max(1, ring)
    offsets = np.concatenate(
        [np.zeros((1, 3)), radius * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v)],
        axis=0,
    )
    o = np.asarray(origin, dtype=np.float64) + offsets
    return np.concatenate([o, o + length * d], axis=1).astype(np.float32)


def add_axes(
    gym, viewer, env, matrix: np.ndarray, size: float, width: float = 0.0, ring: int = 0
) -> None:
    """RGB triad at `matrix`; width > 0 draws each axis as a thick line bundle."""
    axis_rgb = np.eye(3, dtype=np.float32)  # X red, Y green, Z blue
    if width <= 0.0 or ring <= 0:
        starts = np.repeat(matrix[None, :3, 3], 3, axis=0)
        ends = starts + matrix[:3, :3].T * size
        vertices = np.stack([starts, ends], axis=1).astype(np.float32)
        gym.add_lines(viewer, env, 3, vertices.reshape(-1), axis_rgb.reshape(-1))
        return
    for axis in range(3):
        bundle = thick_axis_segments(matrix[:3, 3], matrix[:3, axis], size, width, ring)
        colors = np.tile(axis_rgb[axis], (bundle.shape[0], 1)).reshape(-1)
        gym.add_lines(viewer, env, bundle.shape[0], bundle.reshape(-1), colors)


def build_dense_heatmap(
    object_urdf: Path,
    door: np.ndarray,
    contact_pts: np.ndarray,
    values: np.ndarray,
    hinge: dict,
    sparse_labels: np.ndarray,
    max_distance: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Smoothed per-frame heatmap on a dense object surface (canonical frame).

    The sparse contact channels follow the GT sampling: label 0 points move
    with the base, label 1 points with the door (channel slices derived from
    ``sparse_labels``, not hardcoded).
    """
    surface_count = int(os.environ.get("VIS_MAX_SURFACE_VERTICES", "30000"))
    neighbor_count = int(os.environ.get("VIS_HEATMAP_NEIGHBORS", "8"))
    smoothing_m = float(os.environ.get("VIS_HEATMAP_SMOOTHING_M", "0.035"))
    gamma = float(os.environ.get("VIS_HEATMAP_GAMMA", "2.2"))
    if surface_count < 256 or not 1 <= neighbor_count <= 32 or smoothing_m <= 0:
        raise ValueError("Invalid dense-heatmap parameters")
    meshes = load_collision_meshes(object_urdf, lambda name: name in {"bottom", "top"})
    surface = sample_collision_meshes(
        meshes, total=surface_count, minimum=128, seed=OBJECT_SAMPLE_SEED + 1
    )
    parts = (0, 1)  # 0 = base ("bottom"), 1 = door ("top")
    dense_masks = {part: surface.labels == part for part in parts}
    sparse_masks = {part: sparse_labels == part for part in parts}
    started = time.monotonic()
    print(f"Densifying heatmap: {surface_count} surface points x {len(door)} frames ...")
    frames = []
    for frame in range(len(door)):
        door_pose = hinge_child_pose(IDENTITY_POSE, float(door[frame]), hinge)
        dense = object_points_world(
            surface.points, surface.labels, IDENTITY_POSE, door_pose
        )
        smoothed = np.empty(len(dense), dtype=np.float32)
        for part in parts:
            sparse_pts = contact_pts[frame, sparse_masks[part]]
            distances, local = cKDTree(sparse_pts).query(
                dense[dense_masks[part]], k=neighbor_count
            )
            if neighbor_count == 1:
                distances = distances[:, None]
                local = local[:, None]
            kernel = np.exp(-0.5 * np.square(distances / smoothing_m))
            kernel_sum = kernel.sum(axis=1, keepdims=True)
            too_small = kernel_sum[:, 0] < 1e-12
            if np.any(too_small):
                kernel[too_small] = 0.0
                kernel[too_small, 0] = 1.0
                kernel_sum[too_small] = 1.0
            weights = kernel / kernel_sum
            smoothed[dense_masks[part]] = np.sum(
                values[frame, sparse_masks[part]][local] * weights, axis=1
            ).astype(np.float32)
        # 컨택트 밴드만 유지(표면 전체를 점으로 그리면 느리고 점박이). 색을 여기서
        # 미리 계산해 렌더 루프 부담을 없앤다. 비접촉 부위는 물체 기본색 메시로 표현.
        active = smoothed < max_distance
        colors = heatmap_colors(smoothed[active], max_distance, gamma)
        frames.append((dense[active].astype(np.float32), colors))
    print(f"Densification done in {time.monotonic() - started:.1f}s")
    return frames


def main() -> None:
    options = parse_options()
    key = f"{options.object}_{options.traj}"
    run_dir = OUT_ROOT / "runs" / options.run
    pred_path = run_dir / f"pred_{key}.npz"
    if not pred_path.is_file():
        # Runs made before trajectories were keyed by object.
        legacy = run_dir / f"pred_{options.traj}.npz"
        if not legacy.is_file():
            raise FileNotFoundError(pred_path)
        pred_path = legacy
    gt_path = GT_DIR / options.object / f"{key}_retarget_wristcontact_gt.npz"
    if not gt_path.is_file():
        raise FileNotFoundError(gt_path)
    pred = np.load(pred_path)
    gt = np.load(gt_path)
    pred_wrist = pred["pred_wrist"]
    pred_contact = pred["pred_contact"]
    gt_wrist = gt["wrist_cano"]
    obj_state = gt["obj_state"]
    contact_pts = gt["contact_pts"]
    door = obj_state[:, 0]
    split = str(pred["split"]) if "split" in pred.files else "?"
    object_urdf = options.object_urdf or OBJECT_URDF_DIR / f"{options.object}.urdf"
    if not object_urdf.is_file():
        raise FileNotFoundError(object_urdf)
    hinge = parse_revolute_joint(object_urdf)
    max_distance = float(os.environ.get("VIS_HEATMAP_MAX_DISTANCE", "0.03"))
    left = pred_contact[:, :N_PTS]
    right = pred_contact[:, N_PTS:]
    if options.contact_side == "left":
        side_values = left
    elif options.contact_side == "right":
        side_values = right
    else:
        side_values = np.minimum(left, right)
    show_robot = options.show in ("both", "robot")
    show_map = options.show in ("both", "map")
    show_object = options.show != "robot"  # --show robot = 손만 (물체 액터 생략)
    heatmap_frames = None
    if show_map and not options.hide_heatmap:
        # Sparse channel part labels: same deterministic sampling as the GT export.
        gt_samples = sample_collision_meshes(
            load_collision_meshes(object_urdf, lambda name: name in {"bottom", "top"}),
            N_PTS,
            minimum=128,
            seed=OBJECT_SAMPLE_SEED,
        )
        heatmap_frames = build_dense_heatmap(
            object_urdf, door, contact_pts, side_values, hinge, gt_samples.labels,
            max_distance,
        )
    gym = gymapi.acquire_gym()
    parameters = gymapi.SimParams()
    parameters.dt = CONTROL_DT
    parameters.up_axis = gymapi.UP_AXIS_Z
    parameters.gravity = gymapi.Vec3(0.0, 0.0, 0.0)
    parameters.use_gpu_pipeline = False
    parameters.physx.use_gpu = False
    sim = gym.create_sim(0, 0, gymapi.SIM_PHYSX, parameters)
    if sim is None:
        raise RuntimeError("Could not create Isaac Gym simulation")
    plane = gymapi.PlaneParams()
    plane.normal = gymapi.Vec3(0.0, 0.0, 1.0)
    gym.add_ground(sim, plane)
    env = gym.create_env(sim, gymapi.Vec3(-2, -2, -2), gymapi.Vec3(2, 2, 2), 1)
    # --show robot: 물체 액터를 아예 만들지 않아 뷰어에 Allegro 손(+GT triad)만 남는다.
    obj_actor = (
        create_actor(
            gym, sim, env,
            object_urdf.parent.parent,
            str(object_urdf.relative_to(object_urdf.parent.parent)),
            options.object,
            NO_CONTACT_RGB,  # 비접촉 기본색 (heatmap_colors 끝색과 동일 -> 밴드가 매끄럽게 수렴)
        )
        if show_object
        else None
    )
    # --show map: 손 액터를 아예 만들지 않아 뷰어에 물체+컨택트 맵만 남는다.
    hands = (
        {
            "right": create_actor(
                gym, sim, env, ALLEGRO_ROOT, ALLEGRO_URDFS["right"], "pred_right"
            ),
            "left": create_actor(
                gym, sim, env, ALLEGRO_ROOT, ALLEGRO_URDFS["left"], "pred_left"
            ),
        }
        if show_robot
        else {}
    )
    # Fingers are held flat: only the predicted wrist pose is being inspected.
    zero_fingers = np.zeros(16, dtype=np.float32)
    gym.prepare_sim(sim)
    viewer = gym.create_viewer(sim, gymapi.CameraProperties())
    if viewer is None:
        raise RuntimeError("Could not create Isaac Gym viewer")
    tracked = np.concatenate(
        [obj_state[:, 4:7], gt_wrist[:, 0:3] + obj_state[:, 4:7], gt_wrist[:, 9:12] + obj_state[:, 4:7]],
        axis=0,
    )
    center = 0.5 * (tracked.min(axis=0) + tracked.max(axis=0))
    # Front view by default; override with VIS_CAM_OFFSET="dx,dy,dz"
    # (e.g. the old side view was "0.55,-0.75,0.45").
    offset = np.array([-0.272, 0.705, 0.597])
    override = os.environ.get("VIS_CAM_OFFSET")
    if override:
        offset = np.array([float(v) for v in override.split(",")], dtype=np.float64)
    # Where the camera looks, relative to `center` — captured together with
    # the offset so rotated/panned viewpoints restore exactly.
    target_offset = np.array([-0.266, -0.072, 0.028])
    t_override = os.environ.get("VIS_CAM_TARGET")
    if t_override:
        target_offset = np.array(
            [float(v) for v in t_override.split(",")], dtype=np.float64
        )
    position = center + offset
    target = center + target_offset
    gym.viewer_camera_look_at(
        viewer, None, gymapi.Vec3(*position.tolist()), gymapi.Vec3(*target.tolist())
    )
    speed = float(os.environ.get("VIS_PLAYBACK_SPEED", "1.0"))
    point_size = float(os.environ.get("VIS_POINT_SIZE", "0.006"))
    # --axis_len wins over the env knob; without it the old VIS_GIZMO_SIZE behaviour stands.
    axis_size = (
        options.axis_len
        if options.axis_len is not None
        else float(os.environ.get("VIS_GIZMO_SIZE", "0.08"))
    )
    axis_width = options.axis_width if options.wrist_axes else 0.0
    axis_ring = options.axis_lines if options.wrist_axes else 0
    legend = []
    if show_robot:
        legend.append("hands = PREDICTED wrist")
        if not options.hide_gt:
            legend.append(
                "RGB triads = retarget-GT wrist" + (" (thick)" if options.wrist_axes else "")
            )
    if heatmap_frames is not None:
        legend.append("warm band = PREDICTED contact")
    print(
        f"traj {options.traj} ({split}) [--show {options.show}]: "
        f"{', '.join(legend) or 'object only'}. Ctrl+C to stop."
    )
    frame = options.start_frame
    shown = 0
    last_cam_pos = np.array(position, dtype=np.float64)
    last_cam_quat = np.zeros(4, dtype=np.float64)
    last_cam_print = 0.0
    try:
        while not gym.query_viewer_has_closed(viewer):
            started = time.monotonic()
            # Print the camera pose whenever the user moves or rotates it
            # (throttled), in a form that pastes straight into VIS_CAM_*.
            cam_tf = gym.get_viewer_camera_transform(viewer, env)
            cam_pos = np.array([cam_tf.p.x, cam_tf.p.y, cam_tf.p.z], dtype=np.float64)
            cam_quat = np.array(
                [cam_tf.r.x, cam_tf.r.y, cam_tf.r.z, cam_tf.r.w], dtype=np.float64
            )
            now = time.monotonic()
            if (
                np.linalg.norm(cam_pos - last_cam_pos) > 0.01
                or np.linalg.norm(cam_quat - last_cam_quat) > 0.02
            ) and now - last_cam_print > 0.5:
                print(camera_line("camera:", cam_pos, cam_quat, center), flush=True)
                last_cam_pos = cam_pos
                last_cam_quat = cam_quat
                last_cam_print = now
            world_from_obj = state_matrix(obj_state[frame])
            if obj_actor is not None:
                set_actor_root(gym, env, obj_actor, world_from_obj)
                set_actor_dofs(gym, env, obj_actor, np.array([door[frame]], np.float32))
            gym.clear_lines(viewer)
            if show_robot:
                for side in ("left", "right"):
                    pred_world = world_from_obj @ wrist9_matrix(pred_wrist[frame, HAND_SLICES[side]])
                    set_actor_root(
                        gym, env, hands[side], pred_world @ np.linalg.inv(BASE_TO_WRIST)
                    )
                    set_actor_dofs(gym, env, hands[side], zero_fingers)
                    if not options.hide_gt:
                        gt_world = world_from_obj @ wrist9_matrix(gt_wrist[frame, HAND_SLICES[side]])
                        add_axes(gym, viewer, env, gt_world, axis_size, axis_width, axis_ring)
            if heatmap_frames is not None:
                dense_points, dense_colors = heatmap_frames[frame]
                if len(dense_points):
                    points_world = (
                        dense_points @ world_from_obj[:3, :3].T + world_from_obj[:3, 3]
                    ).astype(np.float32)
                    add_contact_points(
                        gym, viewer, env, points_world, dense_colors, point_size
                    )
            gym.step_graphics(sim)
            gym.draw_viewer(viewer, sim, True)
            gym.poll_viewer_events(viewer)
            remaining = CONTROL_DT / speed - (time.monotonic() - started)
            if remaining > 0:
                time.sleep(remaining)
            frame += 1
            shown += 1
            if frame >= T:
                frame = 0
            if options.frames and shown >= options.frames:
                break
    except (KeyboardInterrupt, SystemExit):
        print("Stopped.")
    finally:
        cam_tf = gym.get_viewer_camera_transform(viewer, env)
        cam_pos = np.array([cam_tf.p.x, cam_tf.p.y, cam_tf.p.z], dtype=np.float64)
        cam_quat = np.array(
            [cam_tf.r.x, cam_tf.r.y, cam_tf.r.z, cam_tf.r.w], dtype=np.float64
        )
        print(camera_line("final camera:", cam_pos, cam_quat, center), flush=True)
        gym.destroy_viewer(viewer)
        gym.destroy_sim(sim)


if __name__ == "__main__":
    main()