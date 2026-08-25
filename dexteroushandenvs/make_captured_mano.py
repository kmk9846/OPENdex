"""Synthesise a MANO track for a captured object-only sequence, from a demo.

Input: a raw_seqs pair whose ``.object.npy`` is real (our capture rig's hinge
angle, e.g. own_microwave_use_02) but whose ``.mano.npy`` is a placeholder, plus
a demonstrated sequence of the SAME object standing in the SAME root pose (e.g.
own_microwave_use_01). Output: the target's ``.mano.npy`` rewritten so that

  * the WORKING hand follows the door, in one of two ways (--work_mode):
      - ``match`` (default): each output frame looks up the demo frame with the
        same hinge angle (linear interpolation between demo frames) inside one
        demonstrated opening sweep, so the hand does exactly what the
        demonstrator's did at that door angle. However many times the captured
        door opens and closes, and at whatever speed, the hand tracks it and the
        result is continuous by construction -- angle in, pose out.
      - ``ride``: the closed-door grip (the sweep's first frame) is rigidly
        bolted to the DOOR: wrist position AND orientation are rotated about the
        URDF hinge axis by the captured angle, fingers frozen at the reference
        grip. Use this when the hand grips the door leaf itself (our plywood
        mock-up) rather than a handle -- a demonstrator on a handle rotates the
        wrist less than the door, which reads as under-rotation on a door-edge
        grip. The hand-door relative pose is constant, so grip contact is
        preserved at every angle by construction.
    While the door rests closed the hand rests on the reference grip either way.
  * the OTHER hand braces the object: pinned to one demo frame for the whole
    sequence, exactly like make_custom_arctic_seq.py's --still_hand.

The angle used for the lookup is lightly smoothed (--smooth, a centred moving
average) so sensor jitter does not shake the hand; the object file itself is
not touched.

Limits: every captured angle must lie inside the demo sweep's range (clamped at
the ends, reported if by more than --clamp_warn degrees). The demo's approach /
depart motion (hand coming from rest to the handle) is NOT reproduced -- the
working hand starts the sequence already on the handle.

Run (objdex env, from dexteroushandenvs/):
    python make_captured_mano.py --object own_microwave --traj 99_02 \
        --src_traj 99_01 --overwrite
then:
    python visualize_human.py --object own_microwave --traj_id 99_02 --loop
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

DEFAULT_RAW = "/home/david/ICRA_2026/arctic/data/arctic_data/data/raw_seqs"


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--object", type=str, required=True, help="e.g. own_microwave")
    p.add_argument("--traj", type=str, required=True,
                   help="target id, e.g. 99_02 (its .object.npy must exist)")
    p.add_argument("--src_traj", type=str, required=True,
                   help="demo id the hands come from, e.g. 99_01")
    p.add_argument("--src_object", type=str, default=None,
                   help="demo object name if it differs (default: --object)")
    p.add_argument("--functional", type=str, default="use", choices=["use", "grab"])
    p.add_argument("--work_hand", type=str, default="auto",
                   choices=["auto", "left", "right"],
                   help="the hand that works the door; 'auto' = whichever demo hand "
                        "travels farthest during the sweep")
    p.add_argument("--work_mode", type=str, default="match",
                   choices=["match", "ride"],
                   help="'match' = replay the demo pose for the current angle; "
                        "'ride' = bolt the closed-door grip rigidly to the door "
                        "and rotate it about the URDF hinge with the captured "
                        "angle (grip on the door leaf; see module docstring)")
    p.add_argument("--urdf", type=str, default=None,
                   help="ride mode: object URDF for the hinge (default: "
                        "assets/arctic_assets/object_urdf/<object>.urdf)")
    p.add_argument("--mano_dir", type=str,
                   default="/home/david/ICRA_2026/arctic/data/body_models/mano",
                   help="ride mode: MANO models for the wrist FK")
    p.add_argument("--grip_align", action="store_true",
                   help="ride mode: rotate the reference grip about its "
                        "fingertip centroid so the wrist-to-knuckle axis is "
                        "PERPENDICULAR to the door surface (the demo grips a "
                        "handle obliquely; a door-edge grip reads better "
                        "straight-on). Fingertips stay at the grasp point")
    p.add_argument("--grip_rotvec", type=float, nargs=3, default=None,
                   metavar=("X", "Y", "Z"),
                   help="ride mode: set the reference grip's global_orient to "
                        "this WORLD axis-angle (expressed at the CLOSED door "
                        "and the target object base), rotating about the "
                        "fingertip centroid and re-pushing onto the surface -- "
                        "e.g. a grip orientation recovered from the real "
                        "capture. Overrides --grip_align")
    p.add_argument("--ride_rot_scale", type=float, default=1.0,
                   help="ride mode: fraction of the door's rotation the hand's "
                        "ORIENTATION follows (position always rides fully so the "
                        "fingers stay on the door). 1 = rigid ride; 0 = the "
                        "orientation stays at the reference grip the whole time "
                        "-- measured on the 99_03 capture the real hand follows "
                        "~0%% (the wrist compensates while the fingers slide "
                        "around the door edge)")
    p.add_argument("--grip_push", type=float, default=0.0,
                   help="ride mode: extra METRES to push the whole grip along "
                        "the door's inward normal (toward the object), applied "
                        "after the automatic clearance push. Positive = closer")
    p.add_argument("--grip_wrist_door", type=float, nargs=3, default=None,
                   metavar=("X", "Y", "Z"),
                   help="ride mode: put the reference WRIST at this position in "
                        "the CLOSED-door frame (the URDF hinge child frame), "
                        "e.g. the mean captured wrist de-rided into that frame. "
                        "Applied after --grip_rotvec/--grip_align, so it moves "
                        "the whole oriented grip; the hand then rides the door "
                        "from that spot")
    p.add_argument("--cycle", type=int, default=0,
                   help="which demo open/close cycle supplies the sweep (0 = first)")
    p.add_argument("--open_thresh", type=float, default=1.0,
                   help="hinge angle in DEGREES above which the door counts as moving")
    p.add_argument("--still_frame", type=int, default=None,
                   help="demo frame the bracing hand is pinned to (default: the "
                        "sweep's peak frame)")
    p.add_argument("--smooth", type=int, default=5,
                   help="centred moving-average window (frames) on the lookup angle; "
                        "1 = off")
    p.add_argument("--clamp_warn", type=float, default=2.0,
                   help="warn if the captured angle exceeds the demo sweep by more "
                        "than this many degrees (it is clamped either way)")
    p.add_argument("--raw_root", type=str, default=DEFAULT_RAW)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def find_cycles(angle_deg: np.ndarray, thresh: float):
    """Contiguous runs of ``angle > thresh`` -> [(start, stop), ...] (stop exclusive)."""
    moving = angle_deg > thresh
    edges = np.diff(moving.astype(np.int8))
    starts = list(np.flatnonzero(edges == 1) + 1)
    stops = list(np.flatnonzero(edges == -1) + 1)
    if moving[0]:
        starts.insert(0, 0)
    if moving[-1]:
        stops.append(len(moving))
    return list(zip(starts, stops))


def stem_path(raw_root: str, obj: str, functional: str, traj: str, suffix: str) -> Path:
    parts = traj.split("_")
    if len(parts) != 2:
        raise SystemExit(f"trajectory id {traj!r} must look like 99_02")
    return Path(raw_root) / f"s{parts[0]}" / f"{obj}_{functional}_{parts[1]}.{suffix}.npy"


def main():
    args = parse_args()
    src_object = args.src_object or args.object
    target_obj_path = stem_path(args.raw_root, args.object, args.functional,
                                args.traj, "object")
    out_path = stem_path(args.raw_root, args.object, args.functional, args.traj, "mano")
    src_obj_path = stem_path(args.raw_root, src_object, args.functional,
                             args.src_traj, "object")
    src_mano_path = stem_path(args.raw_root, src_object, args.functional,
                              args.src_traj, "mano")
    for path in (target_obj_path, src_obj_path, src_mano_path):
        if not path.is_file():
            raise SystemExit(f"Not found: {path}")
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite (pass --overwrite): {out_path}")

    target = np.load(target_obj_path, allow_pickle=True).astype(np.float64)
    src_obj = np.load(src_obj_path, allow_pickle=True).astype(np.float64)
    src_mano = np.load(src_mano_path, allow_pickle=True).item()
    frames = len(target)
    src_frames = min([len(src_obj)] + [len(src_mano[s]["rot"]) for s in src_mano])
    src_angle = np.rad2deg(src_obj[:src_frames, 0])

    # The demo hands are world poses paired with the DEMO's object placement. If
    # the target object stands elsewhere (e.g. its root rotation zeroed so it
    # faces front), re-pose the whole demo through the base change
    # M = T_target_base @ T_demo_base^-1 first: every hand keeps its pose
    # RELATIVE TO THE OBJECT, and everything downstream (sweep lookup, ride,
    # still-hand pinning) is then automatically consistent with the target base.
    if not np.allclose(target[0, 1:7], src_obj[0, 1:7], atol=1e-3):
        from scipy.spatial.transform import Rotation

        from make_captured_gt_npz import mano_joints_world
        from rollout_data_utils import pose_matrix

        base = lambda row: pose_matrix(np.concatenate(
            [row[4:7] / 1000.0, Rotation.from_rotvec(row[1:4]).as_quat()]
        ))
        move = base(target[0]) @ np.linalg.inv(base(src_obj[0]))
        turn = np.rad2deg(
            Rotation.from_matrix(move[:3, :3]).magnitude()
        )
        print(f"[mano] base change: target root differs from the demo's; re-posing "
              f"the demo hands with it (rotation {turn:.1f} deg, translation "
              f"{np.linalg.norm(move[:3, 3]) * 100:.1f} cm)")
        for side in src_mano:
            params = {k: np.asarray(v, dtype=np.float64) for k, v in
                      src_mano[side].items() if k in ("rot", "pose", "trans", "shape")}
            dtypes = {k: np.asarray(v).dtype for k, v in src_mano[side].items()}
            rot_new = Rotation.from_matrix(
                move[:3, :3] @ Rotation.from_rotvec(params["rot"]).as_matrix()
            ).as_rotvec()
            wrist_old = mano_joints_world(args.mano_dir, side, params)[:, 0, :]
            wrist_new = wrist_old @ move[:3, :3].T + move[:3, 3]
            zeroed = dict(params, rot=rot_new, trans=np.zeros_like(params["trans"]))
            wrist_zero = mano_joints_world(args.mano_dir, side, zeroed)[:, 0, :]
            src_mano[side]["rot"] = rot_new.astype(dtypes["rot"])
            src_mano[side]["trans"] = (wrist_new - wrist_zero).astype(dtypes["trans"])

    # ---- the demo sweep: one opening, angle made monotone for the lookup ----
    cycles = find_cycles(src_angle, args.open_thresh)
    if not 0 <= args.cycle < len(cycles):
        raise SystemExit(f"--cycle {args.cycle} out of range; {len(cycles)} demo cycles")
    start, stop = cycles[args.cycle]
    peak = start + int(np.argmax(src_angle[start:stop]))
    sweep = np.arange(start, peak + 1)
    sweep_angle = np.maximum.accumulate(src_angle[sweep])
    print(f"[mano] demo sweep: cycle #{args.cycle} frames {start}..{peak} "
          f"({sweep_angle[0]:.1f} -> {sweep_angle[-1]:.1f} deg)")

    # ---- which hand works the door ----
    travel = {
        side: float(np.linalg.norm(
            np.diff(np.asarray(src_mano[side]["trans"], dtype=np.float64)[sweep], axis=0),
            axis=1).sum())
        for side in src_mano
    }
    work = max(travel, key=travel.get) if args.work_hand == "auto" else args.work_hand
    still = [s for s in src_mano if s != work]
    print("[mano] hands     : " + ", ".join(
        f"{s} travels {t * 100:.1f} cm" for s, t in travel.items())
        + f" -> {work} works the door, {'/'.join(still) or 'nothing'} braces")

    # ---- captured angle -> fractional demo frame ----
    angle = np.rad2deg(target[:, 0])
    if args.smooth > 1:
        kernel = np.ones(args.smooth) / args.smooth
        pad = args.smooth // 2
        angle = np.convolve(np.pad(angle, pad, mode="edge"), kernel, mode="valid")[:frames]
    over = angle.max() - sweep_angle[-1]
    if over > args.clamp_warn:
        print(f"[mano] WARNING   : captured angle exceeds the demo sweep by "
              f"{over:.1f} deg; the hand saturates at the sweep's widest pose")
    # np.interp clamps outside [sweep_angle[0], sweep_angle[-1]]: a closed door rests
    # on the sweep's first frame (hand on the closed handle), never off the handle.
    frac = np.interp(angle, sweep_angle, np.arange(len(sweep), dtype=np.float64))
    lo = np.floor(frac).astype(np.int64)
    hi = np.minimum(lo + 1, len(sweep) - 1)
    w = (frac - lo)[:, None]

    still_frame = peak if args.still_frame is None else args.still_frame
    out = {}
    for side, params in src_mano.items():
        out[side] = {}
        for key, value in params.items():
            array = np.asarray(value)
            if not (array.ndim >= 1 and array.shape[0] >= src_frames):
                out[side][key] = value                      # per-sequence, e.g. 'shape'
            elif side == work:
                flat = array.reshape(array.shape[0], -1).astype(np.float64)
                mixed = (1.0 - w) * flat[sweep][lo] + w * flat[sweep][hi]
                out[side][key] = mixed.reshape((frames,) + array.shape[1:]).astype(array.dtype)
            else:
                out[side][key] = np.repeat(array[still_frame][None, ...], frames, axis=0)
    if args.work_mode == "ride":
        # Bolt the closed-door reference grip rigidly to the door: per frame,
        # hand_world(t) = D(theta_t) @ D(theta_ref)^-1 @ hand_ref, where D is the
        # URDF hinge child pose. Position and orientation both follow the door,
        # so the hand-door relative pose (the grip) is constant by construction.
        from scipy.spatial.transform import Rotation

        from make_captured_gt_npz import mano_joints_world
        from rollout_data_utils import (
            hinge_child_pose,
            parse_revolute_joint,
            pose_matrix,
        )

        urdf = Path(args.urdf) if args.urdf else (
            Path(__file__).resolve().parents[1]
            / "assets/arctic_assets/object_urdf" / f"{args.object}.urdf"
        )
        if not urdf.is_file():
            raise SystemExit(f"URDF not found: {urdf}")
        hinge = parse_revolute_joint(urdf)
        base7 = np.concatenate([
            target[0, 4:7] / 1000.0,                       # raw file stores mm
            Rotation.from_rotvec(target[0, 1:4]).as_quat(),
        ])

        ref = int(sweep[0])                                # demo's closed-door grip
        theta_ref = float(src_obj[ref, 0])
        rot_ref = np.asarray(src_mano[work]["rot"], dtype=np.float64)[ref]
        pose_ref = np.asarray(src_mano[work]["pose"], dtype=np.float64)[ref]
        trans_ref = np.asarray(src_mano[work]["trans"], dtype=np.float64)[ref]
        shape = np.asarray(src_mano[work]["shape"], dtype=np.float64)
        joints_ref = mano_joints_world(
            args.mano_dir, work,
            {"rot": rot_ref[None], "pose": pose_ref[None],
             "trans": trans_ref[None], "shape": shape},
        )[0]
        wrist_ref = joints_ref[0]
        rot_ref_mat = Rotation.from_rotvec(rot_ref).as_matrix()

        if args.grip_align or args.grip_rotvec is not None:
            # Door surface normal at the reference angle, from the URDF top link.
            from rollout_data_utils import (
                load_collision_meshes,
                sample_collision_meshes,
                transform_points,
            )
            door_samples = sample_collision_meshes(
                load_collision_meshes(urdf, lambda name: name == "top"),
                4096, minimum=512, seed=271828,
            ).points
            door_world = transform_points(
                door_samples, hinge_child_pose(base7, theta_ref, hinge)
            )
            centre = door_world.mean(axis=0)
            normal = np.linalg.svd(door_world - centre)[2][2]
            forward = joints_ref[9] - wrist_ref               # wrist -> middle MCP
            forward /= np.linalg.norm(forward)
            if np.dot(forward, normal) < 0:
                normal = -normal                              # into the door
            if args.grip_rotvec is not None:
                # Direct target orientation (e.g. recovered from the capture).
                spin = (Rotation.from_rotvec(np.asarray(args.grip_rotvec,
                                                        dtype=np.float64)).as_matrix()
                        @ rot_ref_mat.T)
                angle_off = float(Rotation.from_matrix(spin).magnitude())
                what = "set to --grip_rotvec"
            else:
                axis = np.cross(forward, normal)
                angle_off = float(np.arccos(np.clip(np.dot(forward, normal), -1, 1)))
                spin = (Rotation.from_rotvec(
                    axis / np.linalg.norm(axis) * angle_off
                ).as_matrix() if np.linalg.norm(axis) > 1e-8 else None)
                what = "wrist-knuckle axis now perpendicular"
            if spin is not None:
                tips = joints_ref[[4, 8, 12, 16, 20]]
                pivot = tips.mean(axis=0)
                rot_ref_mat = spin @ rot_ref_mat
                wrist_ref = spin @ (wrist_ref - pivot) + pivot
                # Rotating about the tip centroid still swings the individual
                # tips off the surface; push the hand back in along the normal
                # until they regain the original grip clearance.
                clearance = lambda t: float(np.linalg.norm(
                    door_world[None, :, :] - t[:, None, :], axis=2
                ).min())
                tips_new = tips @ spin.T + (pivot - spin @ pivot)
                push = clearance(tips_new) - clearance(tips) + args.grip_push
                wrist_ref = wrist_ref + push * normal
                print(f"[mano] grip align : reference grip rotated "
                      f"{np.rad2deg(angle_off):.0f} deg about the fingertip "
                      f"centroid, pushed {push * 100:.1f} cm back onto the door; "
                      f"{what}")

        door_ref = pose_matrix(hinge_child_pose(base7, theta_ref, hinge))
        if args.grip_wrist_door is not None:
            moved_to = door_ref[:3, :3] @ np.asarray(
                args.grip_wrist_door, dtype=np.float64
            ) + door_ref[:3, 3]
            print(f"[mano] grip wrist : reference wrist moved "
                  f"{np.linalg.norm(moved_to - wrist_ref) * 100:.1f} cm to "
                  f"door-frame {tuple(args.grip_wrist_door)}")
            wrist_ref = moved_to
        door_ref_inv = np.linalg.inv(door_ref)
        # The ride anchors the FINGERTIP CENTROID to the door (that is what
        # grips it); the wrist hangs off it by a constant offset that turns
        # with the hand's own (possibly scaled) orientation. At
        # --ride_rot_scale 1 this is exactly the rigid ride; at 0 the fingers
        # stay on the swinging door while the hand keeps its orientation.
        ref_rotvec = Rotation.from_matrix(rot_ref_mat).as_rotvec()
        joints_zero = mano_joints_world(
            args.mano_dir, work,
            {"rot": ref_rotvec[None], "pose": pose_ref[None],
             "trans": np.zeros((1, 3)), "shape": shape},
        )[0]
        joints_final = joints_zero + (wrist_ref - joints_zero[0])
        anchor0 = joints_final[[4, 8, 12, 16, 20]].mean(axis=0)
        offset0 = wrist_ref - anchor0
        theta = np.deg2rad(angle)                          # smoothed capture angle
        rot_new = np.empty((frames, 3))
        wrist_new = np.empty((frames, 3))
        for t in range(frames):
            move = pose_matrix(
                hinge_child_pose(base7, float(theta[t]), hinge)
            ) @ door_ref_inv
            # The move's rotation is exactly the hinge swing by (theta_t -
            # theta_ref); scaling its rotvec scales that swing for the
            # orientation while the POSITION still rides the door fully.
            spin_rot = Rotation.from_rotvec(
                Rotation.from_matrix(move[:3, :3]).as_rotvec()
                * args.ride_rot_scale
            ).as_matrix()
            rot_new[t] = Rotation.from_matrix(spin_rot @ rot_ref_mat).as_rotvec()
            wrist_new[t] = (move[:3, :3] @ anchor0 + move[:3, 3]) + spin_rot @ offset0
        pose_new = np.repeat(pose_ref[None], frames, axis=0)
        wrist_zero = mano_joints_world(
            args.mano_dir, work,
            {"rot": rot_new, "pose": pose_new,
             "trans": np.zeros((frames, 3)), "shape": shape},
        )[:, 0, :]

        dtype = {k: np.asarray(v).dtype for k, v in src_mano[work].items()}
        out[work]["rot"] = rot_new.astype(dtype["rot"])
        out[work]["pose"] = pose_new.astype(dtype["pose"])
        out[work]["trans"] = (wrist_new - wrist_zero).astype(dtype["trans"])
        swing = np.rad2deg(theta - theta_ref)
        print(f"[mano] {work:5}     : riding the door (grip = demo frame {ref}, "
              f"rotated about the hinge by {swing.min():.1f}..{swing.max():.1f} deg "
              f"with the captured angle)")
    else:
        print(f"[mano] {work:5}     : angle-matched onto the sweep "
              f"(lookup angle {angle.min():.1f}..{angle.max():.1f} deg, "
              f"smoothed x{args.smooth})")
    for side in still:
        print(f"[mano] {side:5}     : pinned to demo frame {still_frame}")

    np.save(out_path, out, allow_pickle=True)
    print(f"[mano] wrote     : {out_path} ({frames} frames)")
    print()
    print("Visualize with:")
    print(f"    python visualize_human.py --object {args.object} --traj_id {args.traj} "
          f"--loop")


if __name__ == "__main__":
    main()
