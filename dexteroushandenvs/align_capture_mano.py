"""Swap captured (HaMeR, camera-frame) MANO hands into a raw_seqs sequence.

The capture rig writes per-side ``mano_{left,right}.npz`` (keys global_orient /
hand_pose / trans / betas / valid) estimated monocularly in the CAMERA frame,
with the usual failure modes: undetected frames (valid=False), single-frame
depth spikes where the translation jumps along the camera ray, and a global
depth-scale error. The world frame of the sequence, meanwhile, is wherever the
demo's object root pose put it. This script bridges the two:

  1. clean      -- per side, drop frames that are invalid, out of range, or that
                   leave a 5-frame median-filtered track by more than --spike;
                   linearly interpolate the MANO parameters across the holes
  2. fit        -- ONE similarity transform camera->world for the whole capture,
                   fitted frame-to-frame between --fit_hand's captured FK wrist
                   track and the wrist track already in the target ``.mano.npy``
                   (the angle-matched synthesis from make_captured_mano.py,
                   which puts that hand on the handle wherever the door is).
                   Only door-moving frames vote; the fit is re-run twice with
                   residual outliers trimmed. Both sides share this transform --
                   it is a property of the camera, not of a hand.
  3. apply      -- per side in --sides:
                   * clean coverage >= --coverage of the sequence: full replace.
                     Positions come from the aligned capture, or with
                     ``--pos reference`` from the synthesised track already in
                     the file (always on the handle) while capture supplies
                     orientation + fingers.
                   * sparse but with a clean segment >= --min_valid frames
                     (e.g. a hand that only enters the camera for its errand):
                     the aligned captured segment is SPLICED into the existing
                     hand, smoothstep-blended over --blend frames at both ends
                     (position lerp, orientation geodesic, fingers lerp). The
                     hand's shape stays the demo's so nothing pops at the seam.
                   * less than that: the existing hand is kept.
                   Every frame's transl is re-solved through FK so the wrist
                   lands exactly on the blended target.

Beware the absolute orientation: with no camera extrinsics the fit recovers
rotation only from the wrist trajectory's shape, and on the 99_03 capture the
result disagreed with the demonstrated grip by ~70 deg. Full replaces of a hand
that must TOUCH the object are therefore risky (--pos reference fixes position
only); splices of a free-space errand are the intended use.

The target ``<object>_use_<sub>.mano.npy`` is REWRITTEN in place; run
make_captured_arctic_seq.py + make_captured_mano.py first.

Run (objdex env, from dexteroushandenvs/):
    python align_capture_mano.py --object own_microwave --traj 99_04 \
        --sides right --fit_hand left
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from make_captured_gt_npz import DEFAULT_MANO, DEFAULT_RAW, mano_joints_world


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--object", type=str, required=True, help="e.g. own_microwave")
    p.add_argument("--traj", type=str, required=True, help="e.g. 99_03")
    p.add_argument("--functional", type=str, default="use", choices=["use", "grab"])
    p.add_argument("--capture_dir", type=str, default=None,
                   help="directory with mano_{left,right}.npz (default: the "
                        "sequence's subject dir)")
    p.add_argument("--capture_suffix", type=str, default="",
                   help="e.g. '_9904' to read mano_left_9904.npz (backup naming)")
    p.add_argument("--sides", type=str, nargs="*", default=["left", "right"],
                   help="which hands to write into the sequence")
    p.add_argument("--fit_hand", type=str, default="auto",
                   choices=["auto", "left", "right"],
                   help="hand whose clean, door-moving frames define the shared "
                        "camera->world transform, fitted against that hand's "
                        "track ALREADY IN THE FILE (run make_captured_mano.py "
                        "first). 'auto' = the side with the most voting frames")
    p.add_argument("--min_valid", type=int, default=30,
                   help="a side with fewer clean captured frames keeps the "
                        "synthesised hand")
    p.add_argument("--coverage", type=float, default=0.7,
                   help="clean fraction of the sequence above which a side is "
                        "fully replaced instead of spliced")
    p.add_argument("--blend", type=int, default=20,
                   help="smoothstep margin in FRAMES on each side of a spliced "
                        "captured segment")
    p.add_argument("--spike", type=float, default=0.15,
                   help="max distance in METRES a frame may sit from the 5-frame "
                        "median track before it is treated as a depth spike")
    p.add_argument("--range", type=float, nargs=2, default=(0.1, 5.0),
                   metavar=("NEAR", "FAR"),
                   help="plausible camera-frame |trans| band in METRES")
    p.add_argument("--fit_thresh", type=float, default=5.0,
                   help="door angle in DEGREES a frame needs for its wrist pair "
                        "to vote in the alignment fit")
    p.add_argument("--no_scale", action="store_true",
                   help="fit a pure rigid transform (default: similarity, which "
                        "absorbs HaMeR's monocular depth-scale error)")
    p.add_argument("--pos", type=str, default="capture",
                   choices=["capture", "reference"],
                   help="full replaces only: where the wrist POSITION comes "
                        "from. 'capture' = the aligned captured track; "
                        "'reference' = the synthesised track already in the "
                        "file (always on the handle) while orientation and "
                        "finger pose stay captured")
    p.add_argument("--smooth", type=int, default=5,
                   help="centred moving-average window (frames) applied to the "
                        "aligned wrist track, orientation and finger pose -- "
                        "damps HaMeR's per-frame depth wobble; 1 = off")
    p.add_argument("--raw_root", type=str, default=DEFAULT_RAW)
    p.add_argument("--mano_dir", type=str, default=DEFAULT_MANO)
    return p.parse_args()


def median_track(track: np.ndarray, half: int = 2) -> np.ndarray:
    """Per-component running median over a (2*half+1)-frame window, edges shrunk."""
    out = np.empty_like(track)
    for i in range(len(track)):
        lo, hi = max(0, i - half), min(len(track), i + half + 1)
        out[i] = np.median(track[lo:hi], axis=0)
    return out


def interp_over(values: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Linear interpolation across bad frames, per column; edges hold."""
    frames = np.arange(len(values))
    flat = values.reshape(len(values), -1).astype(np.float64).copy()
    for column in range(flat.shape[1]):
        flat[~good, column] = np.interp(
            frames[~good], frames[good], flat[good, column]
        )
    return flat.reshape(values.shape)


def smooth_track(values: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average over the leading axis, edge-padded."""
    if window <= 1:
        return values
    flat = values.reshape(len(values), -1).astype(np.float64)
    pad = window // 2
    padded = np.pad(flat, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window) / window
    out = np.stack(
        [np.convolve(padded[:, c], kernel, mode="valid") for c in range(flat.shape[1])],
        axis=1,
    )[: len(values)]
    return out.reshape(values.shape)


def umeyama(source: np.ndarray, target: np.ndarray, with_scale: bool):
    """Least-squares similarity transform: target ~ scale * R @ source + t."""
    mean_s, mean_t = source.mean(0), target.mean(0)
    src, tgt = source - mean_s, target - mean_t
    cov = tgt.T @ src / len(source)
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1.0
    rotation = u @ sign @ vt
    scale = (
        float(np.trace(np.diag(d) @ sign) / src.var(axis=0).sum())
        if with_scale else 1.0
    )
    translation = mean_t - scale * rotation @ mean_s
    return scale, rotation, translation


def geodesic_blend(base: Rotation, target: Rotation, weight: np.ndarray) -> Rotation:
    """Per-frame slerp base->target by weight in [0, 1]."""
    relative = (base.inv() * target).as_rotvec()
    return base * Rotation.from_rotvec(relative * weight[:, None])


def clean_capture(cap, args):
    """Validity mask after the range and median-spike filters."""
    trans = cap["trans"].astype(np.float64)
    norm = np.linalg.norm(trans, axis=1)
    spike = np.linalg.norm(trans - median_track(trans), axis=1)
    return (cap["valid"].astype(bool)
            & (norm > args.range[0]) & (norm < args.range[1])
            & (spike < args.spike))


def longest_run(mask: np.ndarray, max_gap: int = 30):
    """(start, stop) of the longest run whose ends are True.

    Internal holes up to ``max_gap`` frames are bridged (the parameters are
    interpolated across them anyway); longer holes split the capture into
    distinct appearances and only the longest one is used.
    """
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return None
    splits = np.flatnonzero(np.diff(idx) > max_gap)
    starts = np.concatenate([[0], splits + 1])
    stops = np.concatenate([splits, [len(idx) - 1]])
    best = max(zip(starts, stops), key=lambda run: idx[run[1]] - idx[run[0]])
    return int(idx[best[0]]), int(idx[best[1]]) + 1


def main():
    args = parse_args()
    parts = args.traj.split("_")
    if len(parts) != 2:
        raise SystemExit(f"--traj {args.traj!r} must look like 99_03")
    subject_dir = Path(args.raw_root) / f"s{parts[0]}"
    stem = f"{args.object}_{args.functional}_{parts[1]}"
    mano_path = subject_dir / f"{stem}.mano.npy"
    object_path = subject_dir / f"{stem}.object.npy"
    capture_dir = Path(args.capture_dir) if args.capture_dir else subject_dir
    for path in (mano_path, object_path):
        if not path.is_file():
            raise SystemExit(f"Not found: {path} (run make_captured_arctic_seq.py / "
                             f"make_captured_mano.py first)")

    target = np.load(mano_path, allow_pickle=True).item()
    angle = np.rad2deg(
        np.load(object_path, allow_pickle=True).astype(np.float64)[:, 0]
    )
    frames = len(angle)

    # ---- load + clean every capture side that exists ----
    captures = {}
    for side in ("left", "right"):
        path = capture_dir / f"mano_{side}{args.capture_suffix}.npz"
        if not path.is_file():
            continue
        cap = np.load(path)
        if len(cap["trans"]) != frames:
            raise SystemExit(f"{path.name}: {len(cap['trans'])} frames, "
                             f"sequence has {frames}")
        good = clean_capture(cap, args)
        params = {
            "rot": interp_over(cap["global_orient"].astype(np.float64), good)
                   if good.any() else cap["global_orient"].astype(np.float64),
            "pose": interp_over(cap["hand_pose"].astype(np.float64), good)
                    if good.any() else cap["hand_pose"].astype(np.float64),
            "trans": interp_over(cap["trans"].astype(np.float64), good)
                     if good.any() else cap["trans"].astype(np.float64),
            "shape": cap["betas"].astype(np.float64),
        }
        captures[side] = {
            "good": good,
            "params": params,
            "wrist_cam": mano_joints_world(args.mano_dir, side, params)[:, 0, :],
            "detail": f"{int(cap['valid'].sum())} valid, {int(good.sum())} clean",
        }
        print(f"[align] {side:5}: capture {path.name} -- {captures[side]['detail']}")
    if not captures:
        raise SystemExit(f"No mano_*{args.capture_suffix}.npz in {capture_dir}")

    # ---- one shared camera->world transform, fitted on --fit_hand ----
    votes = {
        side: cap["good"] & (angle > args.fit_thresh)
        for side, cap in captures.items()
    }
    fit_side = (max(votes, key=lambda s: votes[s].sum())
                if args.fit_hand == "auto" else args.fit_hand)
    if fit_side not in captures:
        raise SystemExit(f"--fit_hand {fit_side}: no capture file")
    vote = votes[fit_side]
    if vote.sum() < args.min_valid:
        raise SystemExit(
            f"only {int(vote.sum())} clean door-moving frames on the {fit_side} "
            f"hand; cannot fit the camera->world transform"
        )
    wrist_ref_fit = mano_joints_world(args.mano_dir, fit_side, target[fit_side])[:, 0, :]
    wrist_cam_fit = captures[fit_side]["wrist_cam"]
    for round_ in range(3):
        scale, rot_align, t_align = umeyama(
            wrist_cam_fit[vote], wrist_ref_fit[vote], not args.no_scale
        )
        residual = np.linalg.norm(
            (scale * wrist_cam_fit @ rot_align.T + t_align) - wrist_ref_fit, axis=1
        )
        if round_ < 2:
            vote = vote & (residual < max(3.0 * np.median(residual[vote]), 0.05))
    print(f"[align] fit  : camera->world on the {fit_side} hand, "
          f"{int(vote.sum())} frames -> scale {scale:.3f}, residual RMS "
          f"{np.sqrt((residual[vote] ** 2).mean()) * 100:.1f} cm")
    if abs(scale - 1.0) > 0.3:
        print(f"[align] fit  : WARNING - scale {scale:.2f} far from 1; the "
              f"monocular depth is badly off, treat with care")

    # ---- write each requested side ----
    for side in args.sides:
        if side not in captures:
            print(f"[align] {side:5}: no capture; keeping the existing hand")
            continue
        cap = captures[side]
        if cap["good"].sum() < args.min_valid:
            print(f"[align] {side:5}: {int(cap['good'].sum())} clean frames "
                  f"< --min_valid {args.min_valid}; keeping the existing hand")
            continue

        new_rot = smooth_track(
            Rotation.from_matrix(
                rot_align @ Rotation.from_rotvec(cap["params"]["rot"]).as_matrix()
            ).as_rotvec(),
            args.smooth,
        )
        new_pose = smooth_track(cap["params"]["pose"], args.smooth)
        wrist_world = smooth_track(
            scale * cap["wrist_cam"] @ rot_align.T + t_align, args.smooth
        )
        coverage = cap["good"].mean()
        existing = target[side]
        dtype = {k: np.asarray(v).dtype for k, v in existing.items()}

        if coverage >= args.coverage:
            # ---- full replace ----
            if args.pos == "reference":
                wrist_final = mano_joints_world(args.mano_dir, side, existing)[:, 0, :]
                mode = "full replace, positions from the file's reference track"
            else:
                wrist_final = wrist_world
                mode = "full replace, aligned capture positions"
            rot_final, pose_final = new_rot, new_pose
            shape_final = cap["params"]["shape"]
            err = np.where(cap["good"], 0.0, 1.0)
        else:
            # ---- splice the captured appearance into the existing hand ----
            run = longest_run(cap["good"])
            start, stop = run
            if stop - start < args.min_valid:
                print(f"[align] {side:5}: longest clean segment {stop - start} "
                      f"frames < --min_valid; keeping the existing hand")
                continue
            ramp_in = np.clip((np.arange(frames) - (start - args.blend)) / args.blend,
                              0.0, 1.0)
            ramp_out = np.clip(((stop - 1 + args.blend) - np.arange(frames))
                               / args.blend, 0.0, 1.0)
            weight = np.minimum(ramp_in, ramp_out)
            weight = weight * weight * (3.0 - 2.0 * weight)      # smoothstep
            base_rot = Rotation.from_rotvec(
                np.asarray(existing["rot"], dtype=np.float64)
            )
            base_wrist = mano_joints_world(args.mano_dir, side, existing)[:, 0, :]
            rot_final = geodesic_blend(
                base_rot, Rotation.from_rotvec(new_rot), weight
            ).as_rotvec()
            pose_final = ((1.0 - weight[:, None])
                          * np.asarray(existing["pose"], dtype=np.float64)
                          + weight[:, None] * new_pose)
            wrist_final = ((1.0 - weight[:, None]) * base_wrist
                           + weight[:, None] * wrist_world)
            # Demo shape throughout: a betas switch would pop at the seam.
            shape_final = np.asarray(existing["shape"], dtype=np.float64)
            err = np.where(cap["good"] | (weight == 0.0), 0.0, 1.0)
            mode = (f"spliced frames {start}..{stop} "
                    f"(+{args.blend}-frame blends, door "
                    f"{angle[start]:.0f}->{angle[max(start, stop - 1)]:.0f} deg)")

        zeroed = {"rot": rot_final, "pose": pose_final, "shape": shape_final,
                  "trans": np.zeros((frames, 3))}
        wrist_zero = mano_joints_world(args.mano_dir, side, zeroed)[:, 0, :]
        target[side] = {
            "rot": rot_final.astype(dtype["rot"]),
            "pose": pose_final.astype(dtype["pose"]),
            "trans": (wrist_final - wrist_zero).astype(dtype["trans"]),
            "shape": shape_final.astype(dtype["shape"]),
            "fitting_err": err.astype(dtype["fitting_err"]),
        }
        step = np.linalg.norm(np.diff(wrist_final, axis=0), axis=1)
        print(f"[align] {side:5}: {mode}; wrist step max {step.max() * 100:.1f} / "
              f"mean {step.mean() * 100:.2f} cm")

    np.save(mano_path, target, allow_pickle=True)
    print(f"[align] wrote : {mano_path}")


if __name__ == "__main__":
    main()
