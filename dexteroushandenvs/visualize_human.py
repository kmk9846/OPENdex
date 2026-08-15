"""Isaac Gym playback of the RAW ARCTIC human demonstration (MANO hands + articulated object).

This is the "what does the actual data look like" counterpart to
``visualize_retarget_npz.py`` (which plays the *retargeted robot* trajectory).
Nothing is simulated -- every frame is the ground-truth ARCTIC state:

  * object : the ARCTIC object URDF (top/bottom parts, one hinge DOF), textured with
             its original ``material.jpg``. Root pose comes from the demonstration and
             the hinge DOF is the demonstrated articulation angle.
  * hands  : the full 778-vertex MANO surface rebuilt with ``smplx`` from the raw
             ``*.mano.npy`` parameters (already world-frame), drawn as a dense
             skin-coloured wireframe -- Isaac Gym cannot render a per-frame deforming
             mesh, only lines. ``--subdiv`` midpoint-subdivides the surface first, so
             the wire mesh is denser than raw MANO (default 9244 edges/hand vs 2315)
             while every added vertex still lies exactly on the MANO surface.

``--show`` picks what is drawn: ``human`` (MANO hands only), ``object`` (the articulated
object only), ``both`` (default). All three keep the same camera, so the renders overlay
frame for frame; ``--hands`` still selects which hand(s) ``human``/``both`` draw.

Camera matches ``visualize_retarget_npz.py``: the same eye/target offsets from the
frame-0 scene centre, overridable with the same ``VIS_CAM_OFFSET`` /
``VIS_CAM_TARGET`` environment variables.

``--white_bg`` is for figure captures: Isaac Gym exposes no viewer background colour,
so it parks a large white board behind the subject (facing the camera) and drops the
grey ground grid. The board renders pure white from the default viewpoint; after
orbiting the camera it can shade to grey, which ``--bg_ambient 0.8`` fixes. Note that
raising the ambient also washes out a light-coloured object, so leave it at 0 for
``--show both``. ``--screenshot out.png`` writes one frame and exits.

Trajectories are named like the training config's ``traj_index``: ``09_02`` ->
ARCTIC ``s09/<object>_use_02``; append ``_grab`` (e.g. ``01_01_grab``) for the grab
sequences. laptop/notebook/... index their ARCTIC "use_JJ" sequences, matching
``dexterous_hand_arctic.py``.

Examples:
    python visualize_human.py --object laptop --traj_id 09_02 --loop
    python visualize_human.py --object notebook --traj_id 10_01 --hands right
    python visualize_human.py --object laptop --traj_id 09_02 --joints --no_texture
    python visualize_human.py --object notebook --traj_id 08_03 --show human --loop
    python visualize_human.py --object microwave --traj_id 04_01 --show human --wrist_axes --loop
    python visualize_human.py --object microwave --traj_id 04_91 --cup --loop \
        --raw_root results/custom_arctic/raw_seqs \
        --mano_dir /home/david/ICRA_2026/arctic/data/body_models/mano
    python visualize_human.py --object microwave --traj_id 04_01 --show human --white_bg \
        --wrist_axes --screenshot figs/microwave_04_01.png
"""

import os
import argparse

from isaacgym import gymapi, gymutil, gymtorch
import numpy as np
import torch
from scipy.spatial.transform import Rotation


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_RAW = "/home/david/ICRA_2026/arctic/data/arctic_data/data/raw_seqs"
DEFAULT_PROCESSED = "/home/david/ICRA_2026/arctic/outputs/processed"
ARCTIC_ASSETS = os.path.join(REPO_ROOT, "assets", "arctic_assets")
OBJECT_TEMPLATES = os.path.join(ARCTIC_ASSETS, "object_vtemplates")

# data_utils.py drops the first 30 frames of every ARCTIC sequence; keep the same
# start so this playback lines up with the training env's reference trajectory.
BEGIN_FRAME = 30

# ARCTIC view-1 camera extrinsic, used to lift the object rotation into the world
# frame (identical constant to high_level_planner/data_utils.py).
WORLD2CAM_VIEW1 = np.array(
    [
        [0.8946, -0.4464, 0.0197, 0.1542],
        [-0.1109, -0.2646, -0.9580, 0.9951],
        [0.4328, 0.8548, -0.2862, 4.6415],
        [0.0000, 0.0000, 0.0000, 1.0000],
    ]
)
VIEW_IDX = 1

SKIN_COLOR = (0.96, 0.76, 0.62)  # 살구색
JOINT_COLOR = (0.2, 0.35, 0.9)
# wrist frame axes, in MANO global_orient order: X, Y, Z
AXIS_COLORS = ((1.0, 0.15, 0.15), (0.15, 0.9, 0.2), (0.25, 0.45, 1.0))

# Same default viewpoint as visualize_retarget_npz.py, relative to the scene centre.
CAM_OFFSET = np.array([-0.272, 0.705, 0.597])
TARGET_OFFSET = np.array([-0.266, -0.072, 0.028])


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--object", type=str, required=True, help="laptop|notebook|microwave|box|...")
    p.add_argument("--traj_id", type=str, required=True, help="e.g. 09_02 (-> s09/<obj>_use_02)")
    p.add_argument("--functional", type=str, default=None, choices=["use", "grab"],
                   help="override the use/grab guess taken from --traj_id/--object")
    p.add_argument("--raw_root", type=str, default=DEFAULT_RAW)
    p.add_argument("--processed_root", type=str, default=DEFAULT_PROCESSED)
    p.add_argument("--mano_dir", type=str, default=None,
                   help="MANO model dir (default: <arctic_data_root>/body_models/mano)")
    p.add_argument("--object_urdf", type=str, default=None,
                   help="default: assets/arctic_assets/object_urdf/<object>.urdf")
    p.add_argument("--hands", type=str, default="both", choices=["both", "left", "right", "none"])
    p.add_argument("--show", type=str, default="both", choices=["both", "human", "object"],
                   help="human = MANO hands only, object = the articulated object only, "
                        "both = hands + object (default). Coarse selector on top of "
                        "--hands / --no_object; --hands still picks which hand(s).")
    p.add_argument("--no_object", action="store_true")
    p.add_argument("--cup", action="store_true",
                   help="also replay a carried object written alongside the sequence as "
                        "<stem>.cup.npy by make_custom_arctic_seq.py. raw_seqs has no "
                        "slot for a second object, so it travels in its own file: a dict "
                        "of per-frame world poses plus the URDF that produced them. "
                        "Ignored under --show human, which draws no objects at all")
    p.add_argument("--cup_urdf", type=str, default=None,
                   help="override the URDF recorded in the .cup.npy file")
    p.add_argument("--no_texture", action="store_true", help="skip the material.jpg texture")
    p.add_argument("--joints", action="store_true", help="also draw the 21 MANO joints as spheres")
    p.add_argument("--wrist_axes", action="store_true",
                   help="draw the MANO wrist frame (X red, Y green, Z blue) at each hand root")
    p.add_argument("--axis_len", type=float, default=0.07, help="wrist axis length in metres")
    p.add_argument("--axis_width", type=float, default=0.0025,
                   help="wrist axis radius in metres (Isaac Gym lines are 1px, so a thick "
                        "axis is a bundle of parallel lines on a circle of this radius)")
    p.add_argument("--axis_lines", type=int, default=12,
                   help="parallel lines per axis ring; higher = smoother/thicker-looking")
    p.add_argument("--subdiv", type=int, default=1,
                   help="midpoint-subdivision levels for the hand wireframe: "
                        "0 = raw MANO (2315 edges/hand), 1 = default (9244), "
                        "2 = very dense (36944, slower)")
    p.add_argument("--white_bg", action="store_true",
                   help="stand a large white board behind the scene (and drop the grey "
                        "ground grid) so screen captures come out on a white background")
    p.add_argument("--bg_dist", type=float, default=1.5,
                   help="how far behind the camera target the board sits, in metres")
    p.add_argument("--bg_size", type=float, default=8.0,
                   help="board edge length in metres; enlarge if you orbit the camera and "
                        "the board's edge comes into frame")
    p.add_argument("--bg_ambient", type=float, default=0.0,
                   help="with --white_bg, raise the ambient light to this level (0..1). "
                        "The board is already pure white from the default viewpoint, so "
                        "this is only needed after orbiting the camera (try 0.8); it also "
                        "flattens the object's shading. 0 = leave the lighting alone")
    p.add_argument("--screenshot", type=str, default=None,
                   help="write the viewer image to this PNG and exit (uses --begin_frame)")
    p.add_argument("--begin_frame", type=int, default=BEGIN_FRAME)
    p.add_argument("--max_frames", type=int, default=None)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--loop", action="store_true")
    p.add_argument("--headless", action="store_true", help="sanity run, no viewer")
    p.add_argument("--dry_run", action="store_true",
                   help="load the sequence and print stats, start no sim")
    args = p.parse_args()
    # "human" reuses --no_object, so the object actor is simply never created. "object"
    # keeps the MANO sequence loaded but stops drawing it: scene_camera() averages the
    # frame-0 hand centroids into the scene centre, so dropping the hands here would
    # shift the viewpoint and break comparability with the other two modes.
    if args.show == "human":
        args.no_object = True
    return args


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def resolve_sequence(args):
    """--traj_id 09_02 -> (subject 's09', functional 'use', sub-sequence '02')."""
    parts = args.traj_id.split("_")
    if len(parts) < 2:
        raise SystemExit(f"--traj_id {args.traj_id!r} must look like 09_02 (or 09_02_grab)")
    subject, sub_seq = parts[0], parts[1]
    if args.functional is not None:
        functional = args.functional
    elif parts[-1] == "grab":
        functional = "grab"
    elif args.object == "capsulemachine":
        # capsulemachine is the only genuinely grab-only object (dexterous_hand_arctic.py)
        functional = "grab"
    else:
        functional = "use"
    return f"s{subject}", functional, sub_seq


def object_rotation_world(processed_path, raw_obj_params):
    """World-frame axis-angle of the object, matching data_utils.py's cam2world path.

    Falls back to the raw column when the processed sequence is unavailable; the two
    agree (the raw column is the same rotation in non-canonical axis-angle form).
    """
    import utils.rot as rot

    if not os.path.isfile(processed_path):
        print(f"[viz] processed seq missing ({processed_path}); using raw object rotation")
        return raw_obj_params[:, 1:4].astype(np.float32)

    processed = np.load(processed_path, allow_pickle=True).item()
    obj_rot_cam = processed["cam_coord"]["obj_rot_cam"][:, VIEW_IDX, :]
    n = obj_rot_cam.shape[0]
    cam2world = torch.from_numpy(
        np.linalg.inv(WORLD2CAM_VIEW1[:3, :3]).astype(np.float32)
    ).repeat(n, 1, 1)
    quat_cam2world = rot.matrix_to_quaternion(cam2world)
    quat_cam = rot.axis_angle_to_quaternion(torch.FloatTensor(obj_rot_cam))
    world = rot.quaternion_to_axis_angle(rot.quaternion_multiply(quat_cam2world, quat_cam))
    return world.numpy().astype(np.float32)


def axis_angle_to_quat_xyzw(aa):
    """(T, 3) axis-angle -> (T, 4) Isaac Gym XYZW quaternions."""
    aa = np.asarray(aa, dtype=np.float64)
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    axis = np.divide(aa, np.where(theta < 1e-12, 1.0, theta))
    half = 0.5 * theta
    quat = np.concatenate([axis * np.sin(half), np.cos(half)], axis=-1)
    quat[theta[:, 0] < 1e-12] = np.array([0.0, 0.0, 0.0, 1.0])
    return quat.astype(np.float32)


def axis_angle_to_matrix(aa):
    """(T, 3) axis-angle -> (T, 3, 3) rotation matrices (Rodrigues)."""
    aa = np.asarray(aa, dtype=np.float64)
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    axis = np.divide(aa, np.where(theta < 1e-12, 1.0, theta))
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zero = np.zeros_like(x)
    skew = np.stack(
        [zero, -z, y, z, zero, -x, -y, x, zero], axis=-1
    ).reshape(-1, 3, 3)
    s = np.sin(theta)[..., None]
    c = np.cos(theta)[..., None]
    eye = np.broadcast_to(np.eye(3), skew.shape)
    return (eye + s * skew + (1.0 - c) * (skew @ skew)).astype(np.float32)


def load_sequence(args):
    """Load one ARCTIC sequence: MANO world vertices per hand + object world pose."""
    subject, functional, sub_seq = resolve_sequence(args)
    stem = f"{args.object}_{functional}_{sub_seq}"
    mano_path = os.path.join(args.raw_root, subject, f"{stem}.mano.npy")
    obj_path = os.path.join(args.raw_root, subject, f"{stem}.object.npy")
    processed_path = os.path.join(args.processed_root, "seqs", subject, f"{stem}.npy")
    for path in (mano_path, obj_path):
        if not os.path.isfile(path):
            raise SystemExit(f"Not found: {path}")
    print(f"[viz] sequence   : {subject}/{stem}")

    mano_data = np.load(mano_path, allow_pickle=True).item()
    obj_params = np.load(obj_path, allow_pickle=True).astype(np.float32)

    out = {
        "angle": obj_params[:, 0],
        "obj_quat": axis_angle_to_quat_xyzw(object_rotation_world(processed_path, obj_params)),
        "obj_trans": (obj_params[:, 4:7] / 1000.0).astype(np.float32),  # ARCTIC stores mm
        "hands": {},
        "cup": None,
    }

    if args.cup and not args.no_object:
        cup_path = os.path.join(args.raw_root, subject, f"{stem}.cup.npy")
        if not os.path.isfile(cup_path):
            raise SystemExit(f"--cup given but not found: {cup_path}")
        cup = np.load(cup_path, allow_pickle=True).item()
        # Already world-frame poses, unlike the object above -- the generator resolved
        # them against the object frame it wrote out, so there is nothing to lift here.
        out["cup"] = {
            "pose": np.asarray(cup["pose"], dtype=np.float32),
            "urdf": args.cup_urdf or cup["urdf"],
        }
        print(f"[viz] cup        : {out['cup']['urdf']} "
              f"({len(out['cup']['pose'])} poses, grasped by the {cup.get('hand', '?')} "
              f"hand at frame {cup.get('grasp_frame', '?')})")

    sides = {"both": ("left", "right"), "left": ("left",), "right": ("right",), "none": ()}[args.hands]
    if sides:
        from smplx import MANO

        mano_dir = args.mano_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(args.raw_root))),
            "body_models",
            "mano",
        )
        if not os.path.isdir(mano_dir):
            raise SystemExit(f"MANO model dir not found: {mano_dir} (pass --mano_dir)")
        for side in sides:
            params = mano_data[side]
            n = len(params["rot"])
            # Raw ARCTIC MANO parameters are already world-frame, so the posed
            # vertices come straight out in world coordinates (data_utils.py does
            # the same before it overwrites rot_r/rot_l with the world axis-angle).
            model = MANO(mano_dir, is_rhand=(side == "right"), use_pca=False,
                         flat_hand_mean=False)
            with torch.no_grad():
                posed = model(
                    global_orient=torch.FloatTensor(params["rot"]),
                    hand_pose=torch.FloatTensor(params["pose"]),
                    betas=torch.FloatTensor(params["shape"]).repeat(n, 1),
                    transl=torch.FloatTensor(params["trans"]),
                )
            parents, faces = subdivide(
                np.asarray(model.faces, dtype=np.int64), 778, args.subdiv
            )
            out["hands"][side] = {
                "verts": posed.vertices.numpy().astype(np.float32),
                "joints": posed.joints.numpy().astype(np.float32),
                # global_orient is already world-frame, so its matrix IS the wrist
                # frame in world coordinates (MANO's root frame is canonical identity).
                "wrist_rot": axis_angle_to_matrix(params["rot"]),
                "parents": parents,
                "edges": mesh_edges(faces),
            }

    per_frame = ("verts", "joints", "wrist_rot")
    lengths = [out["angle"].shape[0]] + [h["verts"].shape[0] for h in out["hands"].values()]
    if out["cup"] is not None:
        lengths.append(out["cup"]["pose"].shape[0])
    total = min(lengths)
    begin = max(0, min(args.begin_frame, total - 1))
    for key in ("angle", "obj_quat", "obj_trans"):
        out[key] = out[key][begin:total]
    for hand in out["hands"].values():
        for key in per_frame:
            hand[key] = hand[key][begin:total]
    if out["cup"] is not None:
        out["cup"]["pose"] = out["cup"]["pose"][begin:total]
    frames = total - begin
    if args.max_frames is not None:
        frames = min(frames, args.max_frames)
        for key in ("angle", "obj_quat", "obj_trans"):
            out[key] = out[key][:frames]
        for hand in out["hands"].values():
            for key in per_frame:
                hand[key] = hand[key][:frames]
        if out["cup"] is not None:
            out["cup"]["pose"] = out["cup"]["pose"][:frames]
    out["frames"] = frames
    print(f"[viz] frames     : {frames} (raw {begin}..{begin + frames} of {total})")
    print(f"[viz] hinge angle: {np.rad2deg(out['angle'].min()):.1f} .. "
          f"{np.rad2deg(out['angle'].max()):.1f} deg")
    return out


def mesh_edges(faces):
    """Unique undirected edges of a triangle mesh -> (E, 2) int array."""
    pairs = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
    )
    pairs = np.sort(pairs, axis=1)
    return np.unique(pairs, axis=0)


def subdivide(faces, num_verts, levels):
    """Midpoint-subdivide a triangle mesh `levels` times.

    Returns (parents, faces): `parents` is one (E, 2) index array per level -- the
    vertex pair each inserted midpoint averages -- so a posed frame is densified with
    ``v = concat(v, 0.5 * (v[p[:, 0]] + v[p[:, 1]]))`` per level, and `faces` is the
    final connectivity. Every new vertex sits ON the MANO surface (flat midpoints, no
    smoothing), so the wire mesh gets denser without changing the silhouette.
    """
    parents = []
    for _ in range(max(0, levels)):
        edges = mesh_edges(faces)
        # np.unique returns rows in lexicographic order, so this key is sorted and
        # searchsorted can map any (lo, hi) pair to its midpoint vertex index.
        key = edges[:, 0].astype(np.int64) * num_verts + edges[:, 1]

        def midpoint(a, b):
            lo = np.minimum(a, b).astype(np.int64)
            hi = np.maximum(a, b).astype(np.int64)
            return num_verts + np.searchsorted(key, lo * num_verts + hi)

        a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        faces = np.concatenate(
            [
                np.stack([a, ab, ca], axis=1),
                np.stack([ab, b, bc], axis=1),
                np.stack([ca, bc, c], axis=1),
                np.stack([ab, bc, ca], axis=1),
            ],
            axis=0,
        )
        parents.append(edges)
        num_verts += edges.shape[0]
    return parents, faces


def densify(verts, parents):
    """Apply the subdivision parent maps to one frame of vertices."""
    for pair in parents:
        verts = np.concatenate(
            [verts, 0.5 * (verts[pair[:, 0]] + verts[pair[:, 1]])], axis=0
        )
    return verts


def thick_axis_segments(origin, direction, length, radius, ring):
    """A fat arrow-less axis as a bundle of parallel line segments.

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


def look_at_basis(eye, target):
    """Right-handed frame whose X is the view direction, Y is right, Z is up-ish.

    Used to face the white backdrop at the camera: aligning the board's thin axis with
    the view direction makes it a flat wall behind the subject whatever the viewpoint.
    """
    f = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    f /= np.linalg.norm(f) + 1e-12
    r = np.cross(np.array([0.0, 0.0, 1.0]), f)
    if np.linalg.norm(r) < 1e-6:  # looking straight up/down: world up is useless here
        r = np.cross(np.array([1.0, 0.0, 0.0]), f)
    r /= np.linalg.norm(r)
    return np.stack([f, r, np.cross(f, r)], axis=1)


# --------------------------------------------------------------------------------------
# camera
# --------------------------------------------------------------------------------------
def scene_camera(seq):
    """Frame-0 scene centre + eye/target, matching visualize_retarget_npz.py."""
    pts = [seq["obj_trans"][0]]
    for side, hand in seq["hands"].items():
        centroid = hand["verts"][0].mean(axis=0)
        pts.append(centroid)
        print(f"[viz] {side:5} hand frame0 centroid: {np.round(centroid, 3)}")
    center = np.stack(pts, axis=0).mean(axis=0)

    cam_offset = CAM_OFFSET.copy()
    override = os.environ.get("VIS_CAM_OFFSET")
    if override:
        cam_offset = np.array([float(v) for v in override.split(",")])
    tgt_offset = TARGET_OFFSET.copy()
    t_override = os.environ.get("VIS_CAM_TARGET")
    if t_override:
        tgt_offset = np.array([float(v) for v in t_override.split(",")])
    return center, center + cam_offset, center + tgt_offset


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main():
    args = parse_args()
    seq = load_sequence(args)
    for side, hand in seq["hands"].items():
        dense = hand["verts"].shape[1] + sum(p.shape[0] for p in hand["parents"])
        print(f"[viz] hand[{side:5}]: MANO {hand['verts'].shape[1]} v -> "
              f"{dense} v / {hand['edges'].shape[0]} wireframe edges "
              f"(subdiv {args.subdiv})")
    center, eye, target = scene_camera(seq)
    print(f"[viz] cam eye    : {np.round(eye, 3)}  target: {np.round(target, 3)} "
          f"(centre {np.round(center, 3)})")
    if args.dry_run:
        print("[viz] dry run OK (no sim created).")
        return

    # ---- sim (kinematic: no gravity, states overwritten every frame) ----
    gym = gymapi.acquire_gym()
    sp = gymapi.SimParams()
    sp.dt = 1.0 / 60.0
    sp.substeps = 1
    sp.up_axis = gymapi.UP_AXIS_Z
    sp.gravity = gymapi.Vec3(0.0, 0.0, 0.0)
    sp.use_gpu_pipeline = False
    sp.physx.solver_type = 1
    sp.physx.num_position_iterations = 4
    sp.physx.num_velocity_iterations = 0
    sp.physx.use_gpu = True
    sim = gym.create_sim(0, 0, gymapi.SIM_PHYSX, sp)
    if sim is None:
        raise RuntimeError("Failed to create sim")
    # The ground plane renders as a grey grid that no API can recolour, so a white
    # capture simply leaves it out -- playback is kinematic, nothing needs to rest on it.
    if not args.white_bg:
        plane = gymapi.PlaneParams()
        plane.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        gym.add_ground(sim, plane)

    spacing = 1.0
    env = gym.create_env(sim, gymapi.Vec3(-spacing, -spacing, 0.0),
                         gymapi.Vec3(spacing, spacing, spacing), 1)
    start = gymapi.Transform()
    start.p = gymapi.Vec3(0, 0, 0)
    start.r = gymapi.Quat(0, 0, 0, 1)

    obj_actor = None
    n_obj_dof = 0
    if not args.no_object:
        urdf = args.object_urdf or os.path.join(
            ARCTIC_ASSETS, "object_urdf", f"{args.object}.urdf"
        )
        if not os.path.isfile(urdf):
            raise SystemExit(f"Object URDF not found: {urdf}")
        opts = gymapi.AssetOptions()
        opts.fix_base_link = False
        opts.disable_gravity = True
        opts.collapse_fixed_joints = False
        opts.use_mesh_materials = True
        opts.default_dof_drive_mode = int(gymapi.DOF_MODE_NONE)
        opts.override_com = True
        opts.override_inertia = True
        # The ARCTIC URDFs point at "./object_vtemplates/<obj>/..." relative to the
        # arctic_assets root, so load one directory above object_urdf/ (this is what
        # dexterous_hand_arctic.py does with asset_root="../assets").
        asset_root = os.path.dirname(os.path.dirname(urdf))
        obj_asset = gym.load_asset(sim, asset_root, os.path.relpath(urdf, asset_root), opts)
        if obj_asset is None:
            raise RuntimeError(f"Failed to load asset: {urdf}")
        n_obj_dof = gym.get_asset_dof_count(obj_asset)
        obj_actor = gym.create_actor(env, obj_asset, start, "object", 0, 1, 0)
        print(f"[viz] object     : {os.path.basename(urdf)} ({n_obj_dof} dof)")
        if n_obj_dof > 0:
            props = gym.get_actor_dof_properties(env, obj_actor)
            props["driveMode"][:] = gymapi.DOF_MODE_NONE
            props["stiffness"][:] = 0.0
            props["damping"][:] = 0.0
            gym.set_actor_dof_properties(env, obj_actor, props)
        if not args.no_texture:
            texture_path = os.path.join(OBJECT_TEMPLATES, args.object, "material.jpg")
            if os.path.isfile(texture_path):
                # The part meshes carry UVs, so the ARCTIC material maps straight on
                # (same call the training env uses for its objects).
                handle = gym.create_texture_from_file(sim, texture_path)
                for body in range(gym.get_actor_rigid_body_count(env, obj_actor)):
                    gym.set_rigid_body_texture(env, obj_actor, body,
                                               gymapi.MESH_VISUAL, handle)
                print(f"[viz] texture    : {texture_path}")
            else:
                print(f"[viz] no texture at {texture_path}; using the URDF material")

    # The carried object goes in right after the articulated one, so both keep the low,
    # stable actor indices set_frame writes to and the backdrop stays last.
    cup_index = None
    if seq["cup"] is not None:
        cup_urdf = seq["cup"]["urdf"]
        if not os.path.isfile(cup_urdf):
            raise SystemExit(f"Cup URDF not found: {cup_urdf}")
        cup_opts = gymapi.AssetOptions()
        cup_opts.fix_base_link = False
        cup_opts.disable_gravity = True
        cup_opts.override_com = True
        cup_opts.override_inertia = True
        cup_root = os.path.dirname(os.path.dirname(cup_urdf))
        cup_asset = gym.load_asset(
            sim, cup_root, os.path.relpath(cup_urdf, cup_root), cup_opts
        )
        if cup_asset is None:
            raise RuntimeError(f"Failed to load asset: {cup_urdf}")
        # Same collision group as the object but its own filter bit: the replay is
        # kinematic, and a cup resolving contacts against the microwave it is being
        # lifted out of would fight the poses being written in.
        cup_actor = gym.create_actor(env, cup_asset, start, "cup", 0, 2, 0)
        cup_index = 1 if obj_actor is not None else 0
        print(f"[viz] cup actor  : {os.path.basename(cup_urdf)} (actor {cup_index})")

    # Backdrop goes in AFTER the object so the object keeps actor index 0 and set_frame's
    # root_state[0] still addresses it. Isaac Gym has no viewer background-colour API, so
    # a white photo background is literally a big white board parked behind the subject.
    if args.white_bg:
        board_opts = gymapi.AssetOptions()
        board_opts.fix_base_link = True
        board_opts.disable_gravity = True
        board = gym.create_box(sim, 0.05, args.bg_size, args.bg_size, board_opts)
        basis = look_at_basis(eye, target)
        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(*[float(v) for v in (target + args.bg_dist * basis[:, 0])])
        quat = Rotation.from_matrix(basis).as_quat()  # scipy returns XYZW, as Isaac wants
        pose.r = gymapi.Quat(*[float(v) for v in quat])
        # own collision group: the board must never interact with the replayed object
        board_actor = gym.create_actor(env, board, pose, "backdrop", 1, 0, 0)
        gym.set_rigid_body_color(env, board_actor, 0, gymapi.MESH_VISUAL,
                                 gymapi.Vec3(1.0, 1.0, 1.0))
        print(f"[viz] backdrop   : {args.bg_size:.1f} m board {args.bg_dist:.2f} m behind "
              f"the camera target, ground grid off")
        if args.bg_ambient > 0.0:
            # Rendered brightness scales with intensity * ambient (measured: a white
            # surface goes 66 -> 255 grey levels as the product goes 0 -> 1), so the
            # intensity stays pinned at 1 and only the ambient term is raised. Flooding
            # the scene with ambient is also what flattens out the grey shadow the
            # object would otherwise cast onto the board.
            level = float(np.clip(args.bg_ambient, 0.0, 1.0))
            gym.set_light_parameters(
                sim, 0,
                gymapi.Vec3(1.0, 1.0, 1.0),
                gymapi.Vec3(level, level, level),
                gymapi.Vec3(1.0, 1.0, -1.0),
            )
            print(f"[viz] lighting   : ambient raised to {level:.2f}")

    gym.prepare_sim(sim)
    root_state = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
    dof_state = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim))
    gym.refresh_actor_root_state_tensor(sim)
    gym.refresh_dof_state_tensor(sim)

    viewer = None
    if not args.headless:
        viewer = gym.create_viewer(sim, gymapi.CameraProperties())
        if viewer is None:
            raise RuntimeError("Failed to create viewer")
        gym.viewer_camera_look_at(viewer, None,
                                  gymapi.Vec3(*[float(v) for v in eye]),
                                  gymapi.Vec3(*[float(v) for v in target]))

    # Wireframe line buffers: colours never change, so build them once. add_lines
    # wants flat float32 buffers (same convention as add_mano_mesh_lines in
    # tasks/dexterous_hand_arctic.py).
    line_colors = {
        side: np.tile(np.array(SKIN_COLOR, dtype=np.float32),
                      (hand["edges"].shape[0], 1)).reshape(-1)
        for side, hand in seq["hands"].items()
    }
    joint_geom = gymutil.WireframeSphereGeometry(
        0.004, 6, 6, gymapi.Transform(), color=JOINT_COLOR
    )
    n_axis_lines = 1 + max(0, args.axis_lines)
    axis_colors = [
        np.tile(np.array(c, dtype=np.float32), (n_axis_lines, 1)).reshape(-1)
        for c in AXIS_COLORS
    ]

    def set_frame(t):
        if obj_actor is None and cup_index is None:
            return
        if obj_actor is not None:
            root_state[0, 0:3] = torch.from_numpy(seq["obj_trans"][t])
            root_state[0, 3:7] = torch.from_numpy(seq["obj_quat"][t])
            root_state[0, 7:13] = 0.0
        if cup_index is not None:
            # stored as [x y z qx qy qz qw], which is the root state's own layout
            root_state[cup_index, 0:7] = torch.from_numpy(seq["cup"]["pose"][t])
            root_state[cup_index, 7:13] = 0.0
        if n_obj_dof > 0:
            dof_state[:, 0] = float(seq["angle"][t])
            dof_state[:, 1] = 0.0
        gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(root_state))
        gym.set_dof_state_tensor(sim, gymtorch.unwrap_tensor(dof_state))

    draw_hand_mesh = args.show in ("both", "human")

    def draw_hands(t):
        if viewer is None:
            return
        gym.clear_lines(viewer)
        if not draw_hand_mesh:
            return
        for side, hand in seq["hands"].items():
            verts = densify(hand["verts"][t], hand["parents"])
            edges = hand["edges"]
            # per edge: [x0 y0 z0 x1 y1 z1], flattened
            segments = np.concatenate(
                (verts[edges[:, 0]], verts[edges[:, 1]]), axis=1
            ).astype(np.float32).reshape(-1)
            gym.add_lines(viewer, env, edges.shape[0], segments, line_colors[side])
            if args.wrist_axes:
                # MANO joint 0 is the wrist; wrist_rot's columns are its world X/Y/Z.
                wrist = hand["joints"][t][0]
                rot = hand["wrist_rot"][t]
                for axis in range(3):
                    bundle = thick_axis_segments(
                        wrist, rot[:, axis], args.axis_len, args.axis_width,
                        args.axis_lines,
                    )
                    gym.add_lines(viewer, env, bundle.shape[0], bundle.reshape(-1),
                                  axis_colors[axis])
            if args.joints:
                for p in hand["joints"][t]:
                    tf = gymapi.Transform()
                    tf.p = gymapi.Vec3(float(p[0]), float(p[1]), float(p[2]))
                    gymutil.draw_lines(joint_geom, gym, viewer, env, tf)

    frame = 0
    print(f"[viz] show       : {args.show}")
    print("[viz] playing. Close the viewer window (or Ctrl-C) to stop.")
    while True:
        if viewer is not None and gym.query_viewer_has_closed(viewer):
            break
        set_frame(frame)
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        gym.refresh_actor_root_state_tensor(sim)
        gym.refresh_dof_state_tensor(sim)
        if viewer is not None:
            gym.step_graphics(sim)
            draw_hands(frame)
            gym.draw_viewer(viewer, sim, True)
            if args.screenshot:
                path = os.path.abspath(args.screenshot)
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                gym.write_viewer_image_to_file(viewer, path)
                print(f"[viz] screenshot : {path} (frame {frame})")
                break
            gym.sync_frame_time(sim)
        frame += 1
        if frame >= seq["frames"]:
            if args.loop:
                frame = 0
            else:
                break
        if args.headless and frame >= min(seq["frames"], 5):
            print("[viz] headless sanity run OK (5 frames stepped).")
            break

    if viewer is not None:
        gym.destroy_viewer(viewer)
    gym.destroy_sim(sim)
    print("[viz] done.")


if __name__ == "__main__":
    main()
