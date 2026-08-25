"""Turn a self-captured hinge-angle recording into an ARCTIC raw_seqs pair.

Input is what our capture rig writes -- ``door_angle.npy`` (T,) hinge angle in
RADIANS plus ``timestamps.npy`` (T,) seconds -- with no MANO and no object root
tracking. The output is a drop-in ``<object>_use_<sub>.{object,mano}.npy`` pair in
the ARCTIC raw_seqs format, so ``visualize_human.py`` replays it unchanged:

  * ``.object.npy``  (T, 7) float32 rows of
                     [hinge_angle_rad, root_rotvec_xyz, root_trans_xyz_MM].
                     The hinge column is the capture; the root pose is CONSTANT,
                     copied from one frame of a reference sequence (the rig does
                     not move the object), so the object stands exactly where the
                     reference demonstration's does.
  * ``.mano.npy``    the reference sequence's MANO parameters at that same frame,
                     repeated T times. There is no hand data in the capture -- this
                     exists because every loader here requires the file and because
                     visualize_human.py frames the camera off the frame-0 hand
                     centroids; two motionless hands keep that framing comparable.
                     Pass --hands none when visualizing to hide them.

Timestamps are used only to check the capture rate: frames are NOT resampled, and
a rate far from --fps gets a warning (playback assumes uniform 30 fps).

Small negative angles (sensor noise around the closed door) are clipped to 0 by
default; a real hinge does not go past closed.

Run (objdex env, from dexteroushandenvs/):
    python make_captured_arctic_seq.py --object own_microwave --traj 99_02
then:
    python visualize_human.py --object own_microwave --traj_id 99_02 \
        --hands none --loop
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
                   help="output id, e.g. 99_02 (-> s99/<object>_use_02)")
    p.add_argument("--functional", type=str, default="use", choices=["use", "grab"])
    p.add_argument("--capture_dir", type=str, default=None,
                   help="directory holding door_angle.npy / timestamps.npy "
                        "(default: the output subject dir, e.g. <raw_root>/s99)")
    p.add_argument("--angle_file", type=str, default="door_angle.npy")
    p.add_argument("--time_file", type=str, default="timestamps.npy")
    p.add_argument("--ref_seq", type=str, default="microwave_use_01",
                   help="sequence stem (in the same subject dir) the constant root "
                        "pose and the static MANO frame are copied from")
    p.add_argument("--ref_frame", type=int, default=0,
                   help="which frame of --ref_seq to copy the root pose / hands from")
    p.add_argument("--root_rotvec", type=float, nargs=3, default=None,
                   metavar=("X", "Y", "Z"),
                   help="override the constant root rotation (axis-angle, world frame)")
    p.add_argument("--root_trans", type=float, nargs=3, default=None,
                   metavar=("X", "Y", "Z"),
                   help="override the constant root position, in METRES (stored as mm)")
    p.add_argument("--keep_negative", action="store_true",
                   help="keep negative hinge angles instead of clipping them to 0")
    p.add_argument("--fps", type=float, default=30.0,
                   help="rate playback will assume; only used to sanity-check timestamps")
    p.add_argument("--raw_root", type=str, default=DEFAULT_RAW)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    parts = args.traj.split("_")
    if len(parts) != 2:
        raise SystemExit(f"--traj {args.traj!r} must look like 99_02")
    subject_dir = Path(args.raw_root) / f"s{parts[0]}"
    stem = f"{args.object}_{args.functional}_{parts[1]}"

    capture_dir = Path(args.capture_dir) if args.capture_dir else subject_dir
    angle_path = capture_dir / args.angle_file
    time_path = capture_dir / args.time_file
    ref_object_path = subject_dir / f"{args.ref_seq}.object.npy"
    ref_mano_path = subject_dir / f"{args.ref_seq}.mano.npy"
    for path in (angle_path, time_path, ref_object_path, ref_mano_path):
        if not path.is_file():
            raise SystemExit(f"Not found: {path}")

    out_object = subject_dir / f"{stem}.object.npy"
    out_mano = subject_dir / f"{stem}.mano.npy"
    existing = [str(p) for p in (out_object, out_mano) if p.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite (pass --overwrite): {existing}")

    angle = np.load(angle_path).astype(np.float64).reshape(-1)
    stamps = np.load(time_path).astype(np.float64).reshape(-1)
    if len(angle) != len(stamps):
        raise SystemExit(
            f"{args.angle_file} has {len(angle)} frames but {args.time_file} has "
            f"{len(stamps)}"
        )
    frames = len(angle)
    print(f"[capture] frames    : {frames} "
          f"({np.rad2deg(angle.min()):.1f} .. {np.rad2deg(angle.max()):.1f} deg)")

    dt = np.diff(stamps)
    if len(dt):
        rate = 1.0 / dt.mean()
        print(f"[capture] rate      : {rate:.2f} fps "
              f"(dt {dt.mean() * 1000:.2f} +- {dt.std() * 1000:.3f} ms)")
        if abs(rate - args.fps) > 0.5:
            print(f"[capture] WARNING   : capture rate is not --fps {args.fps}; playback "
                  f"will run {'fast' if rate < args.fps else 'slow'} unless you resample")

    negative = angle < 0
    if negative.any() and not args.keep_negative:
        print(f"[capture] clipped   : {negative.sum()} negative frames "
              f"(min {np.rad2deg(angle.min()):.2f} deg) -> 0; sensor noise around the "
              f"closed door (--keep_negative to keep)")
        angle = np.maximum(angle, 0.0)

    # ---- constant root pose ----
    ref_object = np.load(ref_object_path, allow_pickle=True).astype(np.float64)
    if not 0 <= args.ref_frame < len(ref_object):
        raise SystemExit(f"--ref_frame {args.ref_frame} out of range "
                         f"(0..{len(ref_object) - 1})")
    rotvec = (np.asarray(args.root_rotvec, dtype=np.float64)
              if args.root_rotvec is not None else ref_object[args.ref_frame, 1:4])
    trans_mm = (np.asarray(args.root_trans, dtype=np.float64) * 1000.0
                if args.root_trans is not None else ref_object[args.ref_frame, 4:7])
    print(f"[capture] root pose : rotvec {np.round(rotvec, 4)}, "
          f"trans {np.round(trans_mm / 1000.0, 4)} m "
          f"(from {args.ref_seq} frame {args.ref_frame}"
          + (", overridden" if args.root_rotvec is not None or args.root_trans is not None
             else "") + ")")

    obj_params = np.empty((frames, 7), dtype=np.float32)
    obj_params[:, 0] = angle
    obj_params[:, 1:4] = rotvec
    obj_params[:, 4:7] = trans_mm

    # ---- static MANO: one reference frame, repeated ----
    ref_mano = np.load(ref_mano_path, allow_pickle=True).item()
    ref_frames = min(len(ref_mano[s]["rot"]) for s in ref_mano)
    mano = {}
    for side, params in ref_mano.items():
        mano[side] = {}
        for key, value in params.items():
            array = np.asarray(value)
            if array.ndim >= 1 and array.shape[0] == ref_frames:
                mano[side][key] = np.repeat(
                    array[args.ref_frame][None, ...], frames, axis=0
                )
            else:
                mano[side][key] = value      # e.g. per-sequence 'shape'
    print(f"[capture] mano      : {'/'.join(mano)} pinned to {args.ref_seq} frame "
          f"{args.ref_frame}, repeated {frames}x (no hands were captured; "
          f"visualize with --hands none)")

    np.save(out_object, obj_params, allow_pickle=True)
    np.save(out_mano, mano, allow_pickle=True)
    print(f"[capture] wrote     : {out_object}")
    print(f"[capture] wrote     : {out_mano}")
    print()
    print("Visualize with:")
    print(f"    python visualize_human.py --object {args.object} --traj_id {args.traj} "
          f"--hands none --loop")


if __name__ == "__main__":
    main()
