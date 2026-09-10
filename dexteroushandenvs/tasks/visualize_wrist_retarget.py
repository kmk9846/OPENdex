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

``--heatmap-style`` picks how the heatmap is drawn: ``band`` (default; solid
object mesh with the warm contact band as points on top) or ``cloud`` (the whole
sampled surface as a colored stipple point cloud drawn over the object mesh;
pass ``--hide-object`` for a floating cloud with no surface). Cloud stipple
density comes from ``VIS_CLOUD_SURFACE_VERTICES`` (default 4000; band mode keeps
its own ``VIS_MAX_SURFACE_VERTICES`` = 30000) and dot size from
``VIS_POINT_SIZE`` (band default 0.006 m; cloud default is adaptive, 0.8 x the
cloud's median nearest-neighbour spacing — big chunky stipple dots on any
object size). Cloud dots are drawn as filled circles —
camera-facing discs built from ``VIS_DOT_FILL_LINES`` horizontal chords per dot
(default 9; raise it when dots look big on screen) — and get per-point random
sizes, many small plus a few chunky like a paper stipple figure, scaled by
``VIS_STIPPLE_JITTER`` (1 = default variation, 0 = uniform dots).

``--cloud-palette`` colors the cloud: ``contact`` (default; contact region red,
fading to blue at the band edge, every non-contact dot blue; override the three
colors with ``VIS_CLOUD_HI_RGB`` / ``VIS_CLOUD_LO_RGB`` / ``VIS_CLOUD_BASE_RGB``,
each "r,g,b" in 0..1 — e.g. BASE "0,0,0" for a black stipple) or ``warm`` (the
same warm ramp band mode uses, converging to the object base color).

Constellation links between cloud dots are OFF by default (pure dot stipple).
Set ``VIS_CLOUD_LINKS=1`` to link every dot to its nearest neighbour (reach
2.5 x the median dot spacing) or set ``VIS_CLOUD_LINK_RADIUS`` (metres) to
pick the reach yourself; ``VIS_CLOUD_LINK_FRACTION`` (default 0.3) adds that
share of second-nearest links on top, and links draw thick with
``VIS_CLOUD_LINK_WIDTH`` (bundle radius in metres, default 0.10 x spacing).

``--wrist_axes`` draws the GT wrist triads as thick axes instead of the default
1-pixel lines, with the same knobs as ``visualize_human.py``.

``--white_bg`` is for figure captures: Isaac Gym exposes no viewer background
colour, so it parks a large white board behind the subject (facing the camera)
and drops the grey ground grid — same trick as ``visualize_human.py``. The board
renders pure white from the default viewpoint; after orbiting the camera it can
shade to grey, which ``--bg_ambient 0.8`` fixes.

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
from isaacgym import gymutil
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from rollout_data_utils import (  # noqa: E402
    hinge_child_pose,
    load_collision_meshes,
    object_points_world,
    origin_matrix,
    parse_revolute_joint,
    sample_collision_meshes,
)
import xml.etree.ElementTree as ET  # noqa: E402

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
SHADOW_ROOT = ASSETS_ROOT / "urdf/shadow_hand"
PAXINI_ROOT = ASSETS_ROOT / "urdf/xarm6_paxini/paxini"
XHAND_ROOT = ASSETS_ROOT / "urdf/xhand"


def strip_link_visuals(hand_root: Path, urdf_name: str, links: tuple) -> str:
    """Copy of the URDF with the given links' <visual> elements removed.

    Written next to the source so relative mesh paths keep resolving; the
    kinematics/collision structure is untouched (the viewer is kinematic
    anyway) so DOF/body indexing stays identical.
    """
    root = ET.parse(hand_root / urdf_name).getroot()
    for link in root.findall("link"):
        if link.get("name") in links:
            for visual in link.findall("visual"):
                link.remove(visual)
    out_name = Path(urdf_name).stem + "__no_" + "_".join(links) + ".urdf"
    ET.ElementTree(root).write(hand_root / out_name)
    return out_name


def fixed_chain_transform(urdf_path: Path, target_link: str) -> np.ndarray:
    """URDF-root -> target link transform with every joint at zero.

    Used to place the Shadow hand: the prediction is the palm pose (the
    embodiment-token / GT frame), the actor root is the URDF root link, and
    the viewer keeps all DOFs at zero, so root = palm @ inv(this)."""
    root = ET.parse(urdf_path).getroot()
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain = []
    link = target_link
    while link in by_child:
        chain.append(by_child[link])
        link = by_child[link].find("parent").get("link")
    transform = np.eye(4)
    for joint in reversed(chain):
        transform = transform @ origin_matrix(joint.find("origin"))
    return transform


ROBOT_VIS = {
    "allegro": {
        "gt_dir": REPO / "results/retarget_gt",
        "hand_root": ALLEGRO_ROOT,
        "urdfs": ALLEGRO_URDFS,
        "dofs": 16,
        "base_to_wrist": lambda side: BASE_TO_WRIST,
    },
    "shadow": {
        "gt_dir": REPO / "results/retarget_gt_shadow",
        "hand_root": SHADOW_ROOT,
        "urdfs": {"right": "shadow_hand_right.urdf", "left": "shadow_hand_left.urdf"},
        # 피규어용: 손목 아래로 늘어지는 forearm 원통은 그리지 않는다 (팔이
        # 아니라 예측 손 자세가 주인공). 물리/링크 구조는 그대로.
        "hide_link_visuals": ("forearm",),
        "dofs": 24,
        "base_to_wrist": lambda side: fixed_chain_transform(
            SHADOW_ROOT / f"shadow_hand_{side}.urdf", "palm"
        ),
    },
    "paxini": {
        "gt_dir": REPO / "results/retarget_gt_paxini",
        "hand_root": PAXINI_ROOT,
        "urdfs": {
            "right": "dexh13_hand_right_description.urdf",
            "left": "dexh13_hand_left_description.urdf",
        },
        "dofs": 16,
        # Prediction/GT frame is the palm link (fixed below base_link).
        "base_to_wrist": lambda side: fixed_chain_transform(
            PAXINI_ROOT / f"dexh13_hand_{side}_description.urdf", f"{side}_palm_link"
        ),
    },
    "xhand": {
        "gt_dir": REPO / "results/retarget_gt_xhand",
        "hand_root": XHAND_ROOT,
        "urdfs": {"right": "xhand_right_hand.urdf", "left": "xhand_left_hand.urdf"},
        "dofs": 12,
        # Prediction/GT frame = hand_link = the URDF root: identity transform.
        "base_to_wrist": lambda side: fixed_chain_transform(
            XHAND_ROOT / f"xhand_{side}_hand.urdf", f"{side}_hand_link"
        ),
    },
}
# 논문 피규어용 색: 비접촉 = 물체 기본색(살구색). 접촉으로 갈수록 따뜻한
# 적색. heatmap_colors 끝색과 물체색을 동일하게 둬 밴드가 물체로 매끄럽게 수렴한다.
NO_CONTACT_RGB = (0.816, 0.886, 0.898)  # #D0E2E5 페일 아쿠아



def parse_options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="mw_retarget_all")
    parser.add_argument("--object", default="microwave")
    parser.add_argument("--traj", default="04_01")
    parser.add_argument(
        "--robot", choices=sorted(ROBOT_VIS), default="allegro",
        help="which embodiment's prediction to show: picks the hand URDFs, the "
             "GT root (retarget_gt[_shadow]) and the pred_<robot>_* files that "
             "multi-robot runs write",
    )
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
    parser.add_argument(
        "--heatmap-style",
        choices=("band", "cloud"),
        default="band",
        help="band = solid object mesh + contact-band points (default); cloud = the whole "
             "sampled surface as a colored point cloud (object mesh is not drawn)",
    )
    parser.add_argument(
        "--cloud-palette",
        choices=("contact", "warm"),
        default="contact",
        help="cloud only: contact = red contact region fading to blue non-contact dots; "
             "warm = the same warm ramp band mode uses",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument(
        "--frames", type=int, default=0, help="exit after N frames (0 = loop forever)"
    )
    parser.add_argument("--hide-gt", action="store_true", help="hide GT wrist triads")
    parser.add_argument("--hide-heatmap", action="store_true")
    parser.add_argument(
        "--hands", choices=("both", "left", "right"), default="both",
        help="which hand(s) to draw -- mesh AND triads. 'left' hides everything "
             "right-handed (e.g. a left-only environment where the pred file's "
             "right channels are conditioning filler)",
    )
    parser.add_argument(
        "--hide-robot", action="store_true",
        help="skip the hand mesh actors but keep the wrist triads, so the viewer "
             "shows only triads (+ the map). Combine with --triads pred to look "
             "at the PREDICTED wrist frames over the heatmap alone",
    )
    parser.add_argument(
        "--triads", choices=("gt", "pred", "both"), default="gt",
        help="which wrist frames get an RGB axis triad: the retarget-GT wrist "
             "(default; on a zero-shot capture this is the residual-zero seed), "
             "the model's predicted wrist, or both",
    )
    parser.add_argument(
        "--hide-object", action="store_true",
        help="hide the object mesh actor (e.g. a floating point cloud with no surface)",
    )
    parser.add_argument(
        "--show-human", action="store_true",
        help="overlay the raw ARCTIC human demonstration (MANO hand wireframes "
             "from visualize_human.py) in the same world frame, frame-synced "
             "to the replay (viewer frame t = raw frame 30 + t/2)",
    )
    parser.add_argument("--human-hands", choices=("both", "left", "right"), default="both")
    parser.add_argument("--human-subdiv", type=int, default=1,
                        help="MANO wireframe subdivision (visualize_human.py --subdiv)")
    parser.add_argument("--human-axes", action="store_true",
                        help="also draw the MANO wrist frames of the overlay")
    parser.add_argument("--hide-human-mesh", action="store_true",
                        help="with --show-human: skip the MANO wireframe, keep "
                             "the human wrist axes / offset line")
    parser.add_argument("--human-axis-width", type=float, default=0.005)
    parser.add_argument("--human-axis-lines", type=int, default=24)
    parser.add_argument(
        "--object-texture", action="store_true",
        help="texture the object with its ARCTIC material.jpg instead of the "
             "flat no-contact colour (like visualize_human.py)",
    )
    parser.add_argument(
        "--wrist-markers", action="store_true",
        help="draw wrist positions as coloured dots instead of/in addition to "
             "axes: human left/right = red/blue, predicted robot left/right = "
             "light red/light blue (needs --show-human for the human dots)",
    )
    parser.add_argument("--marker-radius", type=float, default=0.012)
    parser.add_argument(
        "--wrist-curves", action="store_true",
        help="draw the four wrist-vs-articulation pattern curves of "
             "plot_wrist_3d_combined.py (human mean left/right, predicted robot "
             "left/right) in the scene, in the object frame of the current "
             "frame, so they share the camera/scale with the object and markers",
    )
    parser.add_argument(
        "--curve-kinds", choices=("both", "human", "robot"), default="both",
        help="with --wrist-curves: which curves to draw -- the human mean "
             "pattern (dark red/blue), the robot prediction (light red/blue), "
             "or both",
    )
    parser.add_argument(
        "--curve-width", type=float, default=0.004,
        help="with --wrist-curves: curve tube radius in metres (line bundle)",
    )
    parser.add_argument(
        "--record", type=Path, default=None,
        help="write every drawn frame as PNG into this directory "
             "(frame_<n>.png, from --start-frame for --frames frames) and exit; "
             "stitch with ffmpeg afterwards",
    )
    parser.add_argument(
        "--screenshot", type=Path, default=None,
        help="write the viewer image of frame --start-frame to this PNG and exit",
    )
    parser.add_argument(
        "--offset-line", action="store_true",
        help="with --show-human: draw a dark line from each human wrist to the "
             "predicted robot wrist, making the embodiment displacement visible",
    )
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
    parser.add_argument(
        "--white_bg", action="store_true",
        help="stand a large white board behind the scene (and drop the grey "
             "ground grid) so screen captures come out on a white background",
    )
    parser.add_argument(
        "--bg_dist", type=float, default=1.5,
        help="with --white_bg, board distance behind the camera target (m)",
    )
    parser.add_argument(
        "--bg_size", type=float, default=8.0,
        help="with --white_bg, board side length (m)",
    )
    parser.add_argument(
        "--bg_ambient", type=float, default=0.0,
        help="with --white_bg, raise the ambient light to this level (0..1). "
             "The board is already pure white from the default viewpoint, so "
             "only set this (e.g. 0.8) if it shades grey after moving the camera",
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


def parse_rgb_env(name: str, default: tuple) -> np.ndarray:
    raw = os.environ.get(name)
    if not raw:
        return np.array(default, dtype=np.float32)
    try:
        values = [float(v) for v in raw.split(",")]
    except ValueError as error:
        raise ValueError(f'{name} must be "r,g,b" (got {raw!r})') from error
    if len(values) != 3:
        raise ValueError(f'{name} must be "r,g,b" (got {raw!r})')
    return np.array(values, dtype=np.float32)


def contact_cloud_colors(
    distances: np.ndarray, max_distance: float, gamma: float
) -> np.ndarray:
    # 스티플 point cloud용 색: 접촉 확률 p = 1 - (d/max)^gamma. p 높음(접촉) = 빨강,
    # 낮음(밴드 가장자리) = 파랑으로 페이드, 밴드 밖 비접촉 점 = 파랑(베이스).
    # 베이스와 lo가 같은 파랑이라 밴드 경계에 이음새가 없다. 검정 스티플로 돌리려면
    # VIS_CLOUD_BASE_RGB="0,0,0".
    base = parse_rgb_env("VIS_CLOUD_BASE_RGB", (0.15, 0.30, 0.90))
    hi = parse_rgb_env("VIS_CLOUD_HI_RGB", (0.90, 0.12, 0.12))
    lo = parse_rgb_env("VIS_CLOUD_LO_RGB", (0.15, 0.30, 0.90))
    normalized = np.clip(distances / max_distance, 0.0, 1.0)
    prob = 1.0 - np.power(normalized, gamma)
    colors = prob[:, None] * hi[None, :] + (1.0 - prob)[:, None] * lo[None, :]
    colors[normalized >= 1.0] = base
    return colors.astype(np.float32)


def median_nn_spacing(points: np.ndarray) -> float:
    """점 구름의 중앙값 최근접 이웃 간격(m). 점 크기·링크 반경 자동 스케일 기준 —
    절대값 기본을 쓰면 물체가 작을 때 점이 겹쳐 털뭉치처럼 뭉개진다."""
    distances, _ = cKDTree(points).query(points, k=2)
    return float(np.median(distances[:, 1]))


def build_stipple_links(
    points: np.ndarray, labels: np.ndarray, parts, spacing: float
) -> np.ndarray:
    """성좌(constellation) 간선 인덱스, (E, 2) int — 기본은 꺼져 있다(순수 점 스티플).

    켜면 각 점을 최근접 이웃과 반드시 이어 고립점을 없애고, VIS_CLOUD_LINK_FRACTION
    비율만큼 두 번째 이웃 간선을 더해 사슬·삼각형이 섞인 느낌을 낸다.
    VIS_CLOUD_LINKS=1 -> 도달 반경 = 점 간격의 2.5배(적응형),
    VIS_CLOUD_LINK_RADIUS=<m> -> 도달 반경 직접 지정(두 번째 이웃 간선에만 적용되는
    길이 상한; 최근접 간선은 항상 유지). 같은 파트 점끼리만 이어 문이 열려도
    간선이 늘어나지 않는다(파트 내 거리는 강체 불변이라 캐노니컬 좌표에서 한 번
    만들면 전 프레임에 유효).
    """
    reach_env = os.environ.get("VIS_CLOUD_LINK_RADIUS")
    if reach_env:
        reach = float(reach_env)
    elif os.environ.get("VIS_CLOUD_LINKS", "0") not in ("", "0"):
        reach = 2.5 * spacing
    else:
        reach = 0.0  # 기본: 간선 없음
    fraction = float(os.environ.get("VIS_CLOUD_LINK_FRACTION", "0.3"))
    if reach <= 0.0:
        return np.zeros((0, 2), dtype=np.int64)
    rng = np.random.default_rng(OBJECT_SAMPLE_SEED + 3)
    edges = []
    for part in parts:
        indices = np.flatnonzero(labels == part)
        if len(indices) < 3:
            continue
        local_pts = points[indices]
        # k=3: 자기 자신, 최근접, 두 번째 이웃.
        distances, neighbors = cKDTree(local_pts).query(local_pts, k=3)
        local = np.arange(len(indices))
        # 최근접 간선은 reach와 무관하게 항상 유지 -> 어떤 점도 고립되지 않는다.
        first = np.stack([local, neighbors[:, 1]], axis=1)
        second = np.stack([local, neighbors[:, 2]], axis=1)[
            (distances[:, 2] <= reach) & (rng.random(len(local)) < fraction)
        ]
        pairs = np.concatenate([first, second], axis=0)
        pairs.sort(axis=1)  # (i, j) 정규화 후 양방향 중복 제거
        pairs = np.unique(pairs, axis=0)
        edges.append(indices[pairs].astype(np.int64))
    if not edges:
        return np.zeros((0, 2), dtype=np.int64)
    return np.concatenate(edges, axis=0)


def add_link_lines(gym, viewer, env, points, colors, edges, width=0.0, ring=4):
    # 성좌 간선: 선 색은 양 끝점 색의 평균이라 접촉부는 붉게, 나머지는 푸르게 이어진다.
    # width > 0이면 중심선 + 둘레 평행선 ring개 다발로 두께를 흉내 낸다
    # (Isaac Gym 선은 항상 1px — thick_axis_segments와 같은 기법).
    if len(edges) == 0:
        return
    starts = points[edges[:, 0]].astype(np.float64)
    ends = points[edges[:, 1]].astype(np.float64)
    edge_colors = 0.5 * (colors[edges[:, 0]] + colors[edges[:, 1]])
    if width <= 0.0:
        ring = 0
    if ring > 0:
        d = ends - starts
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        # d와 평행하지 않은 시드로 수직 기저 (u, v)를 만든다.
        seed = np.where(np.abs(d[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
        u = np.cross(d, seed)
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
        v = np.cross(d, u)
        angles = 2.0 * np.pi * np.arange(ring) / ring
        ring_offsets = width * (
            np.cos(angles)[None, :, None] * u[:, None, :]
            + np.sin(angles)[None, :, None] * v[:, None, :]
        )
        offsets = np.concatenate([np.zeros((len(edges), 1, 3)), ring_offsets], axis=1)
    else:
        offsets = np.zeros((len(edges), 1, 3))
    bundle = offsets.shape[1]
    start_pts = (starts[:, None, :] + offsets).reshape(-1, 3)
    end_pts = (ends[:, None, :] + offsets).reshape(-1, 3)
    vertices = np.stack([start_pts, end_pts], axis=1).astype(np.float32)
    line_colors = np.repeat(edge_colors, bundle, axis=0).astype(np.float32)
    gym.add_lines(
        viewer, env, len(start_pts), vertices.reshape(-1), line_colors.reshape(-1)
    )


def add_contact_points(gym, viewer, env, points, colors, size):
    # band 모드 컨택트 밴드 점 렌더러: 균일 크기 축 3방향 십자. 나머지 표면은
    # 물체 메시(NO_CONTACT_RGB)가 채운다(색은 build_dense_heatmap에서 미리 계산).
    if len(points) == 0:
        return
    offsets = np.eye(3, dtype=np.float32) * size
    starts = (points[:, None, :] - offsets[None, :, :]).reshape(-1, 3)
    ends = (points[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    vertices = np.stack([starts, ends], axis=1).astype(np.float32)
    line_colors = np.repeat(colors, 3, axis=0).astype(np.float32)
    gym.add_lines(viewer, env, len(starts), vertices.reshape(-1), line_colors.reshape(-1))


def add_disc_points(gym, viewer, env, points, colors, sizes, right, up, chords):
    """cloud 스티플 점 렌더러: 카메라 이미지 평면과 평행한 '채워진 원'.

    Isaac Gym에는 점/원 프리미티브가 없어 원판을 가로 현(chord) `chords`개로
    채운다. right/up은 그 프레임의 카메라 축(월드 기준)이라 카메라가 돌아도 별이
    아닌 동그란 점으로 보인다(billboard).
    """
    if len(points) == 0:
        return
    sizes = np.broadcast_to(
        np.asarray(sizes, dtype=np.float32).reshape(-1), (len(points),)
    )
    # 현의 세로 위치 t(밴드 중앙)와 반폭 sqrt(1-t^2) -> 원 방정식대로 채워진다.
    t = (np.arange(chords, dtype=np.float32) + 0.5) / chords * 2.0 - 1.0
    half = np.sqrt(np.maximum(1.0 - t * t, 0.0))
    radii = sizes[:, None]
    centers = points[:, None, :] + (radii * t[None, :])[:, :, None] * up[None, None, :]
    spans = (radii * half[None, :])[:, :, None] * right[None, None, :]
    starts = (centers - spans).reshape(-1, 3)
    ends = (centers + spans).reshape(-1, 3)
    vertices = np.stack([starts, ends], axis=1).astype(np.float32)
    line_colors = np.repeat(colors, chords, axis=0).astype(np.float32)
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


def look_at_basis(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Right-handed frame whose X is the view direction, Y is right, Z is up-ish.

    Used to face the white backdrop at the camera (mirrors visualize_human.py):
    aligning the board's thin axis with the view direction makes it a flat wall
    behind the subject whatever the viewpoint.
    """
    f = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    f /= np.linalg.norm(f) + 1e-12
    r = np.cross(np.array([0.0, 0.0, 1.0]), f)
    if np.linalg.norm(r) < 1e-6:  # looking straight up/down: world up is useless here
        r = np.cross(np.array([1.0, 0.0, 0.0]), f)
    r /= np.linalg.norm(r)
    return np.stack([f, r, np.cross(f, r)], axis=1)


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
    keep_all: bool = False,
    color_fn=heatmap_colors,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray, float]:
    """Smoothed per-frame heatmap on a dense object surface (canonical frame).

    The sparse contact channels follow the GT sampling: label 0 points move
    with the base, label 1 points with the door (channel slices derived from
    ``sparse_labels``, not hardcoded).
    """
    # cloud(keep_all) 스티플은 점이 성겨야 참고 피규어처럼 보인다 -> band(3만 점)와
    # 분리된 전용 노브(VIS_CLOUD_SURFACE_VERTICES, 기본 4천 점)를 쓴다.
    surface_count = (
        int(os.environ.get("VIS_CLOUD_SURFACE_VERTICES", "4000"))
        if keep_all
        else int(os.environ.get("VIS_MAX_SURFACE_VERTICES", "30000"))
    )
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
    # 성좌 간선은 전체 점 배열 인덱스를 쓰므로 모든 점을 유지하는 keep_all(cloud)
    # 모드에서만 유효하다. band 모드는 빈 간선, spacing 0.
    spacing = median_nn_spacing(surface.points) if keep_all else 0.0
    links = (
        build_stipple_links(surface.points, surface.labels, parts, spacing)
        if keep_all
        else np.zeros((0, 2), dtype=np.int64)
    )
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
        # band 모드: 컨택트 밴드만 유지(비접촉 부위는 물체 기본색 메시로 표현).
        # cloud(keep_all) 모드: 표면 전체를 점으로 유지 — 비접촉 점 색은 color_fn이
        # 정한다(warm: NO_CONTACT_RGB로 수렴, contact: 파랑). 색은 여기서
        # 미리 계산해 렌더 루프 부담을 없앤다.
        active = (
            np.ones(len(smoothed), dtype=bool) if keep_all else smoothed < max_distance
        )
        colors = color_fn(smoothed[active], max_distance, gamma)
        frames.append((dense[active].astype(np.float32), colors))
    print(f"Densification done in {time.monotonic() - started:.1f}s")
    return frames, links, spacing


# Same colours as plot_wrist_3d_combined.py.
CURVE_COLORS = {
    ("human", "left"): (0.698, 0.133, 0.133),   # #b22222
    ("human", "right"): (0.122, 0.306, 0.475),  # #1f4e79
    ("robot", "left"): (0.910, 0.663, 0.663),   # #e8a9a9
    ("robot", "right"): (0.561, 0.678, 0.784),  # #8fadc8
}


def load_wrist_curves(object_name: str, pred_path: Path, gt_path: Path) -> dict:
    """(kind, side) -> (B, 3) mean curve in the canonical object frame, metres."""
    from wrist_pattern_curves import load_human_curves, load_robot_curves
    human = load_human_curves(object_name)
    robot = load_robot_curves(pred_path, gt_path)
    curves = {}
    for side in ("left", "right"):
        curves[("human", side)] = human[side][1]
        curves[("robot", side)] = robot[side][1]
    return curves


def resample_polyline(points: np.ndarray, spacing: float) -> np.ndarray:
    """Points every `spacing` metres along a polyline (linear interpolation)."""
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 0.0:
        return points[:1]
    samples = np.arange(0.0, cum[-1], spacing)
    samples = np.append(samples, cum[-1])
    return np.stack(
        [np.interp(samples, cum, points[:, k]) for k in range(3)], axis=1
    )


def draw_wrist_curves(gym, viewer, env, curves: dict, world_from_obj: np.ndarray,
                      width: float, right: np.ndarray, up: np.ndarray,
                      chords: int = 15) -> None:
    """Solid ribbon per curve (object frame -> world): camera-facing discs packed
    along the polyline, like the stipple dots, so the stroke reads as a smooth
    thick line at any zoom. Start = larger dot, end = even larger dot."""
    for key, curve in curves.items():
        valid = ~np.isnan(curve[:, 0])
        if valid.sum() < 2:
            continue
        pts = curve[valid] @ world_from_obj[:3, :3].T + world_from_obj[:3, 3]
        dense = resample_polyline(pts, 0.3 * width).astype(np.float32)
        color = np.tile(np.array(CURVE_COLORS[key], np.float32), (len(dense), 1))
        add_disc_points(gym, viewer, env, dense, color, width, right, up, chords)
        ends = np.stack([pts[0], pts[-1]]).astype(np.float32)
        add_disc_points(
            gym, viewer, env, ends, color[:2],
            np.array([1.8 * width, 2.4 * width], np.float32), right, up, 3 * chords,
        )


def main() -> None:
    options = parse_options()
    robot = dict(ROBOT_VIS[options.robot])
    hidden_links = robot.get("hide_link_visuals")
    if hidden_links:
        robot["urdfs"] = {
            side: strip_link_visuals(robot["hand_root"], name, hidden_links)
            for side, name in robot["urdfs"].items()
        }
    key = f"{options.object}_{options.traj}"
    run_dir = OUT_ROOT / "runs" / options.run
    # Multi-robot runs prefix predictions per bank; single-robot runs and
    # pre-object-key runs fall through to the older names.
    candidates = [
        run_dir / f"pred_{options.robot}_{key}.npz",
        run_dir / f"pred_{key}.npz",
        run_dir / f"pred_{options.traj}.npz",
    ]
    pred_path = next((path for path in candidates if path.is_file()), None)
    if pred_path is None:
        raise FileNotFoundError(candidates[0])
    # Same fallback as the env (dexterous_hand_arctic.py): captured seqs only
    # exist under the robot-independent results/retarget_gt (their object
    # track is robot-independent; wrist_cano/contact are zeros there anyway).
    gt_candidates = [
        robot["gt_dir"] / options.object / f"{key}_retarget_wristcontact_gt.npz",
        OUT_ROOT.parent / "retarget_gt" / options.object / f"{key}_retarget_wristcontact_gt.npz",
    ]
    gt_path = next((path for path in gt_candidates if path.is_file()), None)
    if gt_path is None:
        raise FileNotFoundError(gt_candidates[0])
    pred = np.load(pred_path)
    gt = np.load(gt_path)
    human_seq = None
    if options.show_human:
        import visualize_human as vh
        from types import SimpleNamespace
        human_seq = vh.load_sequence(SimpleNamespace(
            object=options.object, traj_id=options.traj.lstrip("_"), functional=None,
            raw_root=vh.DEFAULT_RAW, processed_root=vh.DEFAULT_PROCESSED,
            mano_dir=None, hands=options.human_hands, cup=False, cup_urdf=None,
            no_object=True, subdiv=options.human_subdiv,
            begin_frame=vh.BEGIN_FRAME, max_frames=None,
        ))
        human_colors = {
            side: np.tile(np.array(vh.SKIN_COLOR, dtype=np.float32),
                          (hand["edges"].shape[0], 1)).reshape(-1)
            for side, hand in human_seq["hands"].items()
        }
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
    draw_heatmap = show_map and not options.hide_heatmap
    cloud = draw_heatmap and options.heatmap_style == "cloud"
    # --show robot = 손만 (물체 액터 생략). --hide-object = 메시 없이 점 구름만.
    # cloud 모드에서도 메시를 그린다: 점이 표면 위에 얹혀 물체가 함께 보인다
    # (band 모드가 원래 하던 방식과 동일).
    show_object = options.show != "robot" and not options.hide_object
    heatmap_frames = None
    stipple_links = None
    cloud_spacing = 0.0
    if draw_heatmap:
        # Sparse channel part labels: same deterministic sampling as the GT export.
        gt_samples = sample_collision_meshes(
            load_collision_meshes(object_urdf, lambda name: name in {"bottom", "top"}),
            N_PTS,
            minimum=128,
            seed=OBJECT_SAMPLE_SEED,
        )
        cloud_color_fn = (
            contact_cloud_colors
            if cloud and options.cloud_palette == "contact"
            else heatmap_colors
        )
        heatmap_frames, stipple_links, cloud_spacing = build_dense_heatmap(
            object_urdf, door, contact_pts, side_values, hinge, gt_samples.labels,
            max_distance, keep_all=cloud, color_fn=cloud_color_fn,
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
    # The ground plane renders as a grey grid that no API can recolour, so a white
    # capture simply leaves it out — playback is kinematic, nothing rests on it.
    if not options.white_bg:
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
            None if options.object_texture else NO_CONTACT_RGB,  # 비접촉 기본색 (heatmap_colors 끝색과 동일)
        )
        if show_object
        else None
    )
    if obj_actor is not None and options.object_texture:
        # Same ARCTIC material.jpg path visualize_human.py uses.
        texture_path = (
            REPO.parent / "assets/arctic_assets/object_vtemplates"
            / options.object / "material.jpg"
        )
        if texture_path.is_file():
            handle = gym.create_texture_from_file(sim, str(texture_path))
            for body in range(gym.get_actor_rigid_body_count(env, obj_actor)):
                gym.set_rigid_body_texture(
                    env, obj_actor, body, gymapi.MESH_VISUAL, handle
                )
            print(f"[viewer] object texture: {texture_path}")
        else:
            print(f"[viewer] no texture at {texture_path}; keeping URDF material")
    # --show map: 손 액터를 아예 만들지 않아 뷰어에 물체+컨택트 맵만 남는다.
    drawn_sides = {
        "both": ("left", "right"), "left": ("left",), "right": ("right",)
    }[options.hands]
    hands = (
        {
            side: create_actor(
                gym, sim, env, robot["hand_root"], robot["urdfs"][side], f"pred_{side}"
            )
            for side in drawn_sides
        }
        if show_robot and not options.hide_robot
        else {}
    )
    # Fingers are held flat: only the predicted wrist pose is being inspected.
    zero_fingers = np.zeros(robot["dofs"], dtype=np.float32)
    base_to_wrist = {side: robot["base_to_wrist"](side) for side in ("left", "right")}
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
    # Backdrop goes in AFTER the object/hand actors so their indices stay put. Isaac
    # Gym has no viewer background-colour API, so a white photo background is
    # literally a big white board parked behind the subject (visualize_human.py's
    # trick), facing the default camera.
    if options.white_bg:
        board_opts = gymapi.AssetOptions()
        board_opts.fix_base_link = True
        board_opts.disable_gravity = True
        board = gym.create_box(
            sim, 0.05, options.bg_size, options.bg_size, board_opts
        )
        basis = look_at_basis(position, target)
        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(
            *[float(v) for v in (target + options.bg_dist * basis[:, 0])]
        )
        quat = Rotation.from_matrix(basis).as_quat()  # scipy returns XYZW, as Isaac wants
        pose.r = gymapi.Quat(*[float(v) for v in quat])
        # own collision group: the board must never interact with the replayed actors
        board_actor = gym.create_actor(env, board, pose, "backdrop", 1, 0, 0)
        gym.set_rigid_body_color(
            env, board_actor, 0, gymapi.MESH_VISUAL, gymapi.Vec3(1.0, 1.0, 1.0)
        )
        print(
            f"backdrop: {options.bg_size:.1f} m board {options.bg_dist:.2f} m behind "
            f"the camera target, ground grid off"
        )
        if options.bg_ambient > 0.0:
            # Rendered brightness scales with intensity * ambient, so the intensity
            # stays pinned at 1 and only the ambient term is raised. Flooding the
            # scene with ambient also flattens out the grey shadow the subject
            # would otherwise cast onto the board.
            level = float(np.clip(options.bg_ambient, 0.0, 1.0))
            gym.set_light_parameters(
                sim, 0,
                gymapi.Vec3(1.0, 1.0, 1.0),
                gymapi.Vec3(level, level, level),
                gymapi.Vec3(1.0, 1.0, -1.0),
            )
            print(f"lighting: ambient raised to {level:.2f}")
    gym.prepare_sim(sim)
    camera_props = gymapi.CameraProperties()
    # VIS_VIEWER_SIZE="w,h" -> bigger viewer window for --screenshot captures.
    viewer_size = os.environ.get("VIS_VIEWER_SIZE")
    if viewer_size:
        camera_props.width, camera_props.height = (
            int(v) for v in viewer_size.split(",")
        )
    viewer = gym.create_viewer(sim, camera_props)
    if viewer is None:
        raise RuntimeError("Could not create Isaac Gym viewer")
    gym.viewer_camera_look_at(
        viewer, None, gymapi.Vec3(*position.tolist()), gymapi.Vec3(*target.tolist())
    )
    speed = float(os.environ.get("VIS_PLAYBACK_SPEED", "1.0"))
    # cloud 스티플 점 반지름 기본값은 실측 점 간격의 0.8배 -> 참고 피규어처럼 굵직한
    # 점. 큰 점끼리는 살짝 겹치기도 하는데 그게 스티플 그림의 자연스러운 모습이다.
    # VIS_POINT_SIZE가 항상 우선.
    point_size_env = os.environ.get("VIS_POINT_SIZE")
    if point_size_env:
        point_size = float(point_size_env)
    elif cloud and cloud_spacing > 0.0:
        point_size = 0.8 * cloud_spacing
    else:
        point_size = 0.006
    # cloud 원판 점을 채우는 현 개수(점당 선 수). 화면에서 점을 크게 볼수록 키운다.
    disc_chords = int(os.environ.get("VIS_DOT_FILL_LINES", "9"))
    # 성좌 간선 두께(반지름). 기본은 점 간격의 0.1배; VIS_CLOUD_LINK_WIDTH가 우선.
    link_width_env = os.environ.get("VIS_CLOUD_LINK_WIDTH")
    if link_width_env:
        link_width = float(link_width_env)
    elif cloud_spacing > 0.0:
        link_width = 0.10 * cloud_spacing
    else:
        link_width = 0.0
    # cloud 스티플: 참고 피규어처럼 점 크기를 무작위로 섞는다(작은 점 다수 + 굵은 점
    # 소수). 표면 샘플 순서가 프레임 간 고정이라 각 점의 크기도 프레임 간 고정된다.
    stipple_sizes = None
    if cloud and heatmap_frames:
        jitter = float(os.environ.get("VIS_STIPPLE_JITTER", "1.0"))
        rng = np.random.default_rng(OBJECT_SAMPLE_SEED + 2)
        u = rng.random(len(heatmap_frames[0][0]))
        scale = 0.35 + 1.45 * np.power(u, 1.6)  # 평균 ~1, 범위 [0.35, 1.8]
        # jitter > ~1.5에서 작은 점이 음수/0 크기로 접히지 않게 하한을 둔다.
        factor = np.maximum(1.0 + (scale - 1.0) * jitter, 0.1)
        stipple_sizes = (point_size * factor).astype(np.float32)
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
        if cloud and options.cloud_palette == "contact":
            legend.append("point cloud: red = PREDICTED contact, blue = no contact")
        elif cloud:
            legend.append("point cloud = PREDICTED contact (full surface)")
        else:
            legend.append("warm band = PREDICTED contact")
    print(
        f"traj {options.traj} ({split}) [--show {options.show}]: "
        f"{', '.join(legend) or 'object only'}. Ctrl+C to stop."
    )
    marker_geoms = {}
    if options.wrist_markers:
        marker_colors = {
            ("human", "left"): (0.85, 0.08, 0.08),   # red
            ("human", "right"): (0.08, 0.18, 0.9),   # blue
            ("robot", "left"): (1.0, 0.58, 0.58),    # light red
            ("robot", "right"): (0.55, 0.72, 1.0),   # light blue
        }
        marker_geoms = {
            key: gymutil.WireframeSphereGeometry(
                options.marker_radius, 16, 16, gymapi.Transform(), color=color
            )
            for key, color in marker_colors.items()
        }

    wrist_curves = {}
    if options.wrist_curves:
        wrist_curves = {
            key: curve
            for key, curve in load_wrist_curves(options.object, pred_path, gt_path).items()
            if options.curve_kinds in ("both", key[0])
        }
        print("[viewer] wrist curves: "
              + ", ".join(f"{k[0]}/{k[1]} {int((~np.isnan(v[:, 0])).sum())} bins"
                          for k, v in wrist_curves.items()))

    def draw_marker(kind, side, position):
        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(float(position[0]), float(position[1]), float(position[2]))
        gymutil.draw_lines(marker_geoms[(kind, side)], gym, viewer, env, pose)

    frame = options.start_frame
    shown = 0
    warmup = 0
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
            if wrist_curves:
                cam_axes = Rotation.from_quat(cam_quat).as_matrix()
                draw_wrist_curves(
                    gym, viewer, env, wrist_curves, world_from_obj,
                    options.curve_width, cam_axes[:, 0], cam_axes[:, 1],
                )
            human_wrist_now = {}
            if human_seq is not None:
                # Raw ARCTIC world frame == this viewer's world frame; the GT
                # spans raw frames 30 + t/2, and load_sequence already dropped
                # the first 30, so the overlay index is simply t/2.
                human_idx = min(human_seq["frames"] - 1, int(round(frame / 2)))
                for side, hand in human_seq["hands"].items():
                    human_wrist_now[side] = hand["joints"][human_idx][0]
                    if options.wrist_markers:
                        draw_marker("human", side, human_wrist_now[side])
                    if not options.hide_human_mesh:
                        verts = vh.densify(hand["verts"][human_idx], hand["parents"])
                        segments = np.concatenate(
                            (verts[hand["edges"][:, 0]], verts[hand["edges"][:, 1]]), axis=1
                        ).astype(np.float32).reshape(-1)
                        gym.add_lines(
                            viewer, env, hand["edges"].shape[0], segments, human_colors[side]
                        )
                    if options.human_axes:
                        human_world = np.eye(4)
                        human_world[:3, :3] = hand["wrist_rot"][human_idx]
                        human_world[:3, 3] = hand["joints"][human_idx][0]
                        add_axes(
                            gym, viewer, env, human_world, axis_size,
                            options.human_axis_width, options.human_axis_lines,
                        )
            if show_robot:
                for side in drawn_sides:
                    pred_world = world_from_obj @ wrist9_matrix(pred_wrist[frame, HAND_SLICES[side]])
                    if side in hands:
                        set_actor_root(
                            gym, env, hands[side], pred_world @ np.linalg.inv(base_to_wrist[side])
                        )
                        set_actor_dofs(gym, env, hands[side], zero_fingers)
                    if options.wrist_markers:
                        draw_marker("robot", side, pred_world[:3, 3])
                    if options.offset_line and side in human_wrist_now:
                        # Bundle of parallel lines so the 1px Isaac line reads
                        # as a thick strut from the human wrist to the robot wrist.
                        a, b = human_wrist_now[side], pred_world[:3, 3]
                        seg = np.stack([a, b]).astype(np.float32)
                        offsets = np.linspace(-0.002, 0.002, 5)
                        bundle = np.concatenate(
                            [seg + np.array([o, 0, 0], np.float32) for o in offsets]
                            + [seg + np.array([0, o, 0], np.float32) for o in offsets]
                        ).reshape(-1, 6)
                        colors = np.tile(np.array([0.15, 0.1, 0.35], np.float32),
                                         (len(bundle), 1)).reshape(-1)
                        gym.add_lines(viewer, env, len(bundle), bundle.reshape(-1), colors)
                    if not options.hide_gt and options.triads in ("gt", "both"):
                        gt_world = world_from_obj @ wrist9_matrix(gt_wrist[frame, HAND_SLICES[side]])
                        add_axes(gym, viewer, env, gt_world, axis_size, axis_width, axis_ring)
                    if options.triads in ("pred", "both"):
                        add_axes(gym, viewer, env, pred_world, axis_size, axis_width, axis_ring)
            if heatmap_frames is not None:
                dense_points, dense_colors = heatmap_frames[frame]
                if len(dense_points):
                    points_world = (
                        dense_points @ world_from_obj[:3, :3].T + world_from_obj[:3, 3]
                    ).astype(np.float32)
                    # 간선을 먼저 그려 점이 선 위에 얹힌 것처럼 보이게 한다.
                    if stipple_links is not None:
                        add_link_lines(
                            gym, viewer, env, points_world, dense_colors,
                            stipple_links, width=link_width,
                        )
                    if cloud:
                        # 카메라 축과 평행한 billboard 원판 -> 어느 각도에서도 원.
                        cam_axes = Rotation.from_quat(cam_quat).as_matrix()
                        add_disc_points(
                            gym, viewer, env, points_world, dense_colors,
                            stipple_sizes if stipple_sizes is not None else point_size,
                            cam_axes[:, 0], cam_axes[:, 1], disc_chords,
                        )
                    else:
                        add_contact_points(
                            gym, viewer, env, points_world, dense_colors, point_size
                        )
            gym.step_graphics(sim)
            gym.draw_viewer(viewer, sim, True)
            gym.poll_viewer_events(viewer)
            if options.screenshot is not None or options.record is not None:
                # 첫 프레임은 창이 뜨기 전이라 검게 나올 수 있어 몇 프레임 지난 뒤
                # 같은 --start-frame 을 다시 그려 저장한다.
                if warmup < 3:
                    warmup += 1
                    continue
                if options.screenshot is not None:
                    options.screenshot.parent.mkdir(parents=True, exist_ok=True)
                    gym.write_viewer_image_to_file(viewer, str(options.screenshot))
                    print(f"[viewer] screenshot: {options.screenshot} (frame {frame})")
                    break
                options.record.mkdir(parents=True, exist_ok=True)
                gym.write_viewer_image_to_file(
                    viewer, str(options.record / f"frame_{frame:04d}.png")
                )
                if shown + 1 >= (options.frames or T):
                    print(f"[viewer] recorded {shown + 1} frames -> {options.record}")
                    break
                frame += 1
                shown += 1
                continue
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