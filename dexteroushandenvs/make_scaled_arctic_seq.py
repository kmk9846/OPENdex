"""Write a size-scaled copy of one ARCTIC sequence in the RAW ARCTIC format.

Grows the object mesh by ``--scale`` and moves the demonstrator's hands outward by
the same factor **in the object's canonical frame**, so the demonstration keeps its
geometric relationship to a bigger object. The output is a drop-in ``raw_seqs`` tree
(``<out_root>/sXX/<object>_<functional>_<sub>.{mano,object}.npy``) plus a scaled
URDF, so ``visualize_human.py`` can replay it with nothing but two extra flags.

What is and is not scaled
-------------------------
* object: only the URDF mesh scale (and joint origins) is multiplied by ``--scale``.
  The object grows about its own local origin, which is exactly the origin the hand
  displacement below is measured from -- the two stay consistent by construction.
  The demonstrated root pose and hinge angle are size-independent and copied
  verbatim (``.object.npy`` is unchanged apart from an optional ``--obj_z_offset``).
* hands: only the hand ROOT moves. ``pose`` (finger flexion) and ``shape`` are
  untouched, so the hand keeps its real size. Scaling the MANO parameters
  themselves would grow the hand too, which is wrong -- the robot hand that this
  demonstration is retargeted onto does not change size. Where the root goes is
  set by ``--wrist_mode``:

    ``origin``  scale the wrist about the object origin. Simple, but it scales the
                hand's CLEARANCE from the surface too, so the hand ends up further
                from the door than it was in the demonstration (measured on
                microwave 04_01 at 1.3x: +2.9 cm left, +1.8 cm right) and no longer
                reaches the handle.
    ``surface`` scale the nearest SURFACE POINT and carry the wrist's offset from
                it unchanged. Clearance is a hand-size quantity, so this is the one
                that keeps the grasp: the hand rides the enlarged door at exactly
                the distance it had in the demonstration. The anchor is a
                softmin-weighted mean over the surface points (``--anchor_tau``)
                rather than a hard nearest neighbour, so it cannot jump between
                the door and the body between frames.
* palm orientation: unchanged by default. ``--palm_rot`` applies an extra rotation
  about the wrist, given as an axis-angle in DEGREES in the object canonical frame,
  for the "the door got wider so the approach angle should change" adjustment.

MANO's root joint satisfies ``joints[0] == J0(shape) + trans`` for any ``rot``
(the global orientation rotates about the root joint), so moving the wrist is a
pure ``trans`` edit and re-orienting the palm is a pure ``rot`` edit -- the two are
independent and neither disturbs the other.

Run (objdex env, from dexteroushandenvs/):
    python make_scaled_arctic_seq.py --object microwave --traj_id 04_01 --scale 1.3

Then visualize (``--mano_dir`` is required because the default is derived from
``--raw_root``, which no longer points into the ARCTIC tree):
    python visualize_human.py --object microwave --traj_id 04_01 \
        --raw_root results/scaled_arctic/x130/raw_seqs \
        --object_urdf ../assets/arctic_assets/object_urdf/microwave_x130.urdf \
        --mano_dir /home/david/ICRA_2026/arctic/data/body_models/mano \
        --show both --loop

The ``x130`` tag is the scale in percent, and it is dot-free on purpose: Isaac Gym
guesses the asset format from the filename extension, so ``microwave_x1.30.urdf``
parses as the unknown format ``.30.urdf`` and loads an empty asset with no error.
"""

from __future__ import annotations

import argparse
import copy
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCTIC_ASSETS = REPO_ROOT / "assets" / "arctic_assets"
DEFAULT_RAW = "/home/david/ICRA_2026/arctic/data/arctic_data/data/raw_seqs"
DEFAULT_PROCESSED = "/home/david/ICRA_2026/arctic/outputs/processed"
DEFAULT_MANO = "/home/david/ICRA_2026/arctic/data/body_models/mano"

# ARCTIC view-1 camera extrinsic, used to lift the object rotation into the world
# frame (identical constant to visualize_human.py / high_level_planner/data_utils.py).
WORLD2CAM_VIEW1 = np.array(
    [
        [0.8946, -0.4464, 0.0197, 0.1542],
        [-0.1109, -0.2646, -0.9580, 0.9951],
        [0.4328, 0.8548, -0.2862, 4.6415],
        [0.0000, 0.0000, 0.0000, 1.0000],
    ]
)
VIEW_IDX = 1


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--object", type=str, required=True, help="microwave|laptop|box|...")
    p.add_argument("--traj_id", type=str, required=True, help="e.g. 04_01 (-> s04/<obj>_use_01)")
    p.add_argument("--functional", type=str, default=None, choices=["use", "grab"],
                   help="override the use/grab guess taken from --traj_id/--object")
    p.add_argument("--scale", type=float, required=True,
                   help="object size multiplier (1.3 = 30%% bigger)")
    p.add_argument("--wrist_mode", choices=("origin", "surface"), default="origin",
                   help="what the hand root is scaled about: the object origin "
                        "(scales clearance too, so the hand drifts off the handle) or "
                        "the nearest object surface point (preserves clearance -- use "
                        "this one for a demonstration that still grasps). See the "
                        "module docstring")
    p.add_argument("--anchor_tau", type=float, default=0.02,
                   help="softmin temperature in METRES for the --wrist_mode surface "
                        "anchor; larger = smoother but less local")
    p.add_argument("--wrist_scale", type=float, default=None,
                   help="wrist displacement multiplier; default = --scale. Set to 1.0 to "
                        "grow the object while leaving the hands where they were, which "
                        "isolates how much of the mismatch the hand motion alone causes")
    p.add_argument("--wrist_offset", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                   metavar=("X", "Y", "Z"),
                   help="extra wrist translation in METRES, object canonical frame, "
                        "applied after the scaling (handle-thickness style corrections)")
    p.add_argument("--palm_rot", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                   metavar=("RX", "RY", "RZ"),
                   help="extra palm rotation as an axis-angle in DEGREES in the object "
                        "canonical frame, applied about the wrist")
    p.add_argument("--hands", type=str, default="both", choices=["both", "left", "right"],
                   help="which hand(s) to displace; the other is copied verbatim")
    p.add_argument("--obj_z_offset", type=float, default=0.0,
                   help="lift the object root by this many METRES. The mesh grows about "
                        "its local origin, so a big --scale sinks the base; irrelevant for "
                        "visualize_human.py (no ground contact) but useful for the sim")
    p.add_argument("--raw_root", type=str, default=DEFAULT_RAW)
    p.add_argument("--processed_root", type=str, default=DEFAULT_PROCESSED)
    p.add_argument("--mano_dir", type=str, default=DEFAULT_MANO)
    p.add_argument("--out_root", type=str, default=None,
                   help="default: results/scaled_arctic/<tag>/raw_seqs")
    p.add_argument("--urdf_out", type=str, default=None,
                   help="default: assets/arctic_assets/object_urdf/<object>_<tag>.urdf. "
                        "Must stay in that directory so the relative mesh paths resolve, "
                        "and must not contain a '.' before '.urdf' -- Isaac Gym guesses "
                        "the asset format from the extension and reads 'x1.30.urdf' as "
                        "the unknown format '.30.urdf'")
    p.add_argument("--copy_extras", action="store_true",
                   help="also copy the sequence's .egocam.dist.npy / .smplx.npy so the "
                        "output is a complete raw_seqs mirror (not needed for playback)")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def scale_tag(scale: float) -> str:
    """1.3 -> 'x130' (percent). Dot-free: Isaac Gym parses 'microwave_x1.30.urdf' as
    the unknown asset format '.30.urdf' and silently loads an empty asset."""
    return f"x{round(scale * 100):03d}"


def resolve_sequence(args):
    """--traj_id 04_01 -> (subject 's04', functional 'use', sub-sequence '01').

    Same mapping as visualize_human.py / dexterous_hand_arctic.py.
    """
    parts = args.traj_id.split("_")
    if len(parts) < 2:
        raise SystemExit(f"--traj_id {args.traj_id!r} must look like 04_01 (or 04_01_grab)")
    subject, sub_seq = parts[0], parts[1]
    if args.functional is not None:
        functional = args.functional
    elif parts[-1] == "grab":
        functional = "grab"
    elif args.object == "capsulemachine":
        functional = "grab"
    else:
        functional = "use"
    return f"s{subject}", functional, sub_seq


def object_rotation_world(processed_path: Path, raw_obj_params: np.ndarray) -> np.ndarray:
    """World-frame axis-angle of the object (T, 3), matching visualize_human.py."""
    import utils.rot as rot

    if not processed_path.is_file():
        print(f"[scale] processed seq missing ({processed_path}); using raw object rotation")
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


def mano_wrist_world(mano_dir: str, side: str, params: dict) -> np.ndarray:
    """World-frame MANO wrist (root joint) position per frame, (T, 3)."""
    from smplx import MANO

    n = len(params["rot"])
    model = MANO(mano_dir, is_rhand=(side == "right"), use_pca=False, flat_hand_mean=False)
    with torch.no_grad():
        posed = model(
            global_orient=torch.FloatTensor(params["rot"]),
            hand_pose=torch.FloatTensor(params["pose"]),
            betas=torch.FloatTensor(params["shape"]).repeat(n, 1),
            transl=torch.FloatTensor(params["trans"]),
        )
    return posed.joints.numpy()[:, 0, :].astype(np.float64)


def canonical_object_points(urdf: Path, angles: np.ndarray) -> np.ndarray:
    """(T, N, 3) unscaled object surface points in the object's canonical frame.

    The canonical frame IS the object base frame, so articulating about an identity
    base pose places the points directly. The hinge sits at the origin, so scaling
    and articulation commute: the scaled object's points are exactly ``k *`` these.
    """
    from rollout_data_utils import (
        N_OBJECT_POINTS,
        hinge_child_pose,
        load_collision_meshes,
        object_points_world,
        parse_revolute_joint,
        sample_collision_meshes,
    )

    identity = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    samples = sample_collision_meshes(
        load_collision_meshes(urdf, lambda name: name in {"bottom", "top"}),
        N_OBJECT_POINTS,
        minimum=128,
        seed=271828,  # matches export_retarget_wristcontact_gt.py
    )
    hinge = parse_revolute_joint(urdf)
    points = np.empty((len(angles), samples.points.shape[0], 3))
    for frame, angle in enumerate(angles):
        door = hinge_child_pose(identity, float(angle), hinge)
        points[frame] = object_points_world(
            samples.points, samples.labels, identity, door
        )
    return points


def surface_anchor(canonical: np.ndarray, points: np.ndarray, tau: float) -> np.ndarray:
    """(T,3) softmin-weighted nearest surface point for each wrist position.

    A hard nearest neighbour flips between the door and the body as the door swings,
    which would inject a step into the hand trajectory; the softmin blends across
    that boundary instead.
    """
    distance = np.linalg.norm(points - canonical[:, None, :], axis=2)      # (T,N)
    weight = np.exp(-(distance - distance.min(axis=1, keepdims=True)) / tau)
    weight /= weight.sum(axis=1, keepdims=True)
    return np.einsum("fn,fnj->fj", weight, points)


def scale_urdf(source: Path, target: Path, scale: float, tag: str) -> None:
    """Uniformly scale a URDF: every mesh scale and every origin xyz multiplied.

    The referenced meshes are COPIED to a per-scale directory and the filenames
    rewritten to point there. This looks redundant -- the geometry is identical and
    only the URDF's scale attribute differs -- but Isaac Gym caches its convex
    decomposition in ~/.isaacgym/vhacd/ keyed by the MESH PATH ALONE, ignoring that
    attribute. Sharing one bottom.obj between microwave.urdf and microwave_x130.urdf
    therefore makes whichever ran last overwrite the other's collision shape, and the
    stale one loads silently: the visual mesh stays correct while the object rests on
    an invisibly mis-sized hull, floating above its support. Separate paths, separate
    cache keys.
    """
    tree = ET.parse(source)
    root = tree.getroot()
    mesh_dir = source.parent.parent / "object_vtemplates" / f"_scaled_{tag}"
    meshes = 0
    for mesh in root.iter("mesh"):
        current = mesh.get("scale")
        values = (
            np.array([float(v) for v in current.split()], dtype=np.float64)
            if current
            else np.ones(3)
        )
        mesh.set("scale", " ".join(f"{v:.10g}" for v in values * scale))
        filename = mesh.get("filename")
        if filename:
            # ARCTIC URDFs reference meshes relative to the ASSET ROOT
            # (assets/arctic_assets), not to the URDF's own directory -- that is
            # the root Isaac Gym is handed in _create_envs.
            original = (source.parent.parent / filename).resolve()
            copy_name = f"{original.parent.name}_{original.name}"
            mesh_dir.mkdir(parents=True, exist_ok=True)
            copied = mesh_dir / copy_name
            if not copied.is_file():
                shutil.copy2(original, copied)
            mesh.set("filename", f"./object_vtemplates/_scaled_{tag}/{copy_name}")
        meshes += 1
    origins = 0
    for origin in root.iter("origin"):
        xyz = origin.get("xyz")
        if xyz is None:
            continue
        values = np.array([float(v) for v in xyz.split()], dtype=np.float64) * scale
        origin.set("xyz", " ".join(f"{v:.10g}" for v in values))
        origins += 1
    tree.write(target, encoding="utf-8", xml_declaration=True)
    print(f"[scale] urdf       : {target}  ({meshes} meshes, {origins} origins x{scale})")


def main():
    args = parse_args()
    wrist_scale = args.scale if args.wrist_scale is None else args.wrist_scale
    subject, functional, sub_seq = resolve_sequence(args)
    stem = f"{args.object}_{functional}_{sub_seq}"

    raw_dir = Path(args.raw_root) / subject
    mano_path = raw_dir / f"{stem}.mano.npy"
    object_path = raw_dir / f"{stem}.object.npy"
    processed_path = Path(args.processed_root) / "seqs" / subject / f"{stem}.npy"
    for path in (mano_path, object_path):
        if not path.is_file():
            raise SystemExit(f"Not found: {path}")

    tag = scale_tag(args.scale)
    # The two wrist modes place the same object differently, so they get separate
    # trees; the URDF is shared (only the hands differ).
    out_tag = tag if args.wrist_mode == "origin" else f"{tag}_{args.wrist_mode}"
    out_root = Path(
        args.out_root or REPO_ROOT / "dexteroushandenvs" / "results" / "scaled_arctic"
        / out_tag / "raw_seqs"
    )
    out_dir = out_root / subject
    urdf_source = ARCTIC_ASSETS / "object_urdf" / f"{args.object}.urdf"
    urdf_out = Path(
        args.urdf_out or ARCTIC_ASSETS / "object_urdf" / f"{args.object}_{tag}.urdf"
    )
    if urdf_out.name.count(".") > 1:
        raise SystemExit(
            f"--urdf_out {urdf_out.name!r} has a '.' before the extension; Isaac Gym "
            f"would read the format as '.{urdf_out.name.split('.', 1)[1]}' and load nothing"
        )
    if not urdf_source.is_file():
        raise SystemExit(f"Object URDF not found: {urdf_source}")
    targets = [out_dir / f"{stem}.mano.npy", out_dir / f"{stem}.object.npy", urdf_out]
    existing = [str(t) for t in targets if t.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite (pass --overwrite): {existing}")

    print(f"[scale] sequence   : {subject}/{stem}")
    print(f"[scale] object x{args.scale:g}, wrist x{wrist_scale:g}, "
          f"offset {tuple(args.wrist_offset)} m, palm_rot {tuple(args.palm_rot)} deg")

    mano_data = np.load(mano_path, allow_pickle=True).item()
    obj_params = np.load(object_path, allow_pickle=True).astype(np.float32)

    # Object frame per raw frame. Translation is stored in mm in the raw file.
    obj_rotmat = Rotation.from_rotvec(
        object_rotation_world(processed_path, obj_params)
    ).as_matrix()
    obj_trans = obj_params[:, 4:7].astype(np.float64) / 1000.0
    frames = min(len(obj_trans), *[len(mano_data[s]["rot"]) for s in mano_data])
    obj_rotmat, obj_trans = obj_rotmat[:frames], obj_trans[:frames]

    sides = ("left", "right") if args.hands == "both" else (args.hands,)
    canonical_offset = np.asarray(args.wrist_offset, dtype=np.float64)
    palm_delta = Rotation.from_rotvec(np.deg2rad(np.asarray(args.palm_rot, dtype=np.float64)))

    # Unscaled points; the scaled object's are exactly wrist_scale * these. Needed
    # for the surface anchor, and for the clearance report in either mode.
    object_points = canonical_object_points(urdf_source, obj_params[:frames, 0])
    scaled_points = wrist_scale * object_points
    nearest = lambda pts, query: np.linalg.norm(
        pts - query[:, None, :], axis=2
    ).min(axis=1)

    out_mano = copy.deepcopy(mano_data)
    for side in sides:
        params = mano_data[side]
        wrist = mano_wrist_world(args.mano_dir, side, params)[:frames]

        # world -> object canonical -> scaled -> back to world
        canonical = np.einsum("fji,fj->fi", obj_rotmat, wrist - obj_trans)
        if args.wrist_mode == "origin":
            canonical_new = wrist_scale * canonical + canonical_offset
        else:
            # Scale the contact anchor, carry the wrist's offset from it unchanged:
            # the object grows, the hand's standoff does not.
            anchor = surface_anchor(canonical, object_points, args.anchor_tau)
            canonical_new = (
                wrist_scale * anchor + (canonical - anchor) + canonical_offset
            )
        wrist_new = np.einsum("fij,fj->fi", obj_rotmat, canonical_new) + obj_trans

        trans = params["trans"].astype(np.float64).copy()
        trans[:frames] += wrist_new - wrist  # joints[0] = J0(shape) + trans
        out_mano[side]["trans"] = trans.astype(params["trans"].dtype)

        if palm_delta.magnitude() > 0:
            # A canonical-frame delta becomes R_obj * delta * R_obj^T in the world,
            # pre-multiplied onto the global orientation. MANO rotates about the root
            # joint, so this leaves the wrist position set above untouched.
            world_delta = np.einsum(
                "fij,jk,flk->fil", obj_rotmat, palm_delta.as_matrix(), obj_rotmat
            )
            current = Rotation.from_rotvec(params["rot"][:frames].astype(np.float64)).as_matrix()
            rotvec = params["rot"].astype(np.float64).copy()
            rotvec[:frames] = Rotation.from_matrix(
                np.einsum("fij,fjk->fik", world_delta, current)
            ).as_rotvec()
            out_mano[side]["rot"] = rotvec.astype(params["rot"].dtype)

        shift = np.linalg.norm(wrist_new - wrist, axis=1)
        before = nearest(object_points, canonical)
        after = nearest(scaled_points, canonical_new)
        print(f"[scale] {side:5} wrist: world shift mean {shift.mean() * 100:.1f} cm / "
              f"max {shift.max() * 100:.1f} cm")
        print(f"[scale]        surface clearance mean {before.mean() * 100:.1f} -> "
              f"{after.mean() * 100:.1f} cm, min {before.min() * 100:.1f} -> "
              f"{after.min() * 100:.1f} cm")

    out_object = obj_params.copy()
    if args.obj_z_offset:
        out_object[:, 6] += np.float32(args.obj_z_offset * 1000.0)  # raw file is mm
        print(f"[scale] object z   : +{args.obj_z_offset:.3f} m")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{stem}.mano.npy", out_mano, allow_pickle=True)
    np.save(out_dir / f"{stem}.object.npy", out_object, allow_pickle=True)
    scale_urdf(urdf_source, urdf_out, args.scale, tag)
    if args.copy_extras:
        for suffix in (".egocam.dist.npy", ".smplx.npy"):
            source = raw_dir / f"{stem}{suffix}"
            if source.is_file():
                shutil.copy2(source, out_dir / source.name)
                print(f"[scale] copied     : {source.name}")

    print(f"[scale] wrote      : {out_dir}/{stem}.{{mano,object}}.npy ({frames} frames)")
    print()
    print("Visualize with:")
    print(
        f"    python visualize_human.py --object {args.object} --traj_id {args.traj_id} \\\n"
        f"        --raw_root {out_root} \\\n"
        f"        --object_urdf {urdf_out} \\\n"
        f"        --mano_dir {args.mano_dir} \\\n"
        f"        --show both --loop"
    )
    print("(--processed_root is left at the default on purpose: the stem is unchanged, "
          "so it resolves to the original sequence, and the object rotation is "
          "size-independent.)")


if __name__ == "__main__":
    main()
