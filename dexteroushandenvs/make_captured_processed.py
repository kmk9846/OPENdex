"""Synthesise the ARCTIC 'processed' sidecar for a captured raw_seqs sequence.

The Isaac env (high_level_planner/data_utils.py:load_arctic_data) refuses to load
a trajectory without ``<arctic>/outputs/processed/seqs/sXX/<stem>.npy``. For real
ARCTIC sequences that file comes from the ARCTIC preprocessing pipeline; for our
captured sequences (own_microwave 99_02/99_03/...) there is no capture-side
equivalent, so this rebuilds the FIELDS THE LOADER ACTUALLY READS from the raw
pair itself:

  * ``world_coord/joints.{left,right}``  (T,21,3)  smplx FK of the raw MANO
  * ``cam_coord/{obj_rot_cam,rot_r_cam,rot_l_cam}``  (T,9,3)  the raw world
    rotations re-expressed in the fixed view-1 camera (the loader converts them
    straight back to world with the inverse constant, so this round-trips), the
    same axis-angle tiled over all 9 views
  * ``world_coord/{rot_r,rot_l,obj_rot}`` and ``params/*`` for completeness

Everything else in a real processed file (meshes, masks, 2d, smplx) is NOT
written -- the loader never touches it on this code path.

Run (objdex env, from dexteroushandenvs/):
    python make_captured_processed.py --object own_microwave --traj 99_03
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from make_captured_gt_npz import DEFAULT_MANO, DEFAULT_RAW, mano_joints_world

DEFAULT_PROCESSED = "/home/david/ICRA_2026/arctic/outputs/processed"
N_VIEWS = 9
# data_utils.py / visualize_human.py view-1 world2cam (rotation part).
WORLD2CAM = np.array([
    [0.8946, -0.4464, 0.0197],
    [-0.1109, -0.2646, -0.9580],
    [0.4328, 0.8548, -0.2862],
])


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--object", type=str, required=True, help="e.g. own_microwave")
    p.add_argument("--traj", type=str, required=True, help="e.g. 99_03")
    p.add_argument("--functional", type=str, default="use", choices=["use", "grab"])
    p.add_argument("--raw_root", type=str, default=DEFAULT_RAW)
    p.add_argument("--processed_root", type=str, default=DEFAULT_PROCESSED)
    p.add_argument("--mano_dir", type=str, default=DEFAULT_MANO)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def to_cam(world_rotvec: np.ndarray) -> np.ndarray:
    """World axis-angle -> view-1 camera axis-angle, tiled over all views."""
    cam = Rotation.from_matrix(
        WORLD2CAM @ Rotation.from_rotvec(world_rotvec).as_matrix()
    ).as_rotvec().astype(np.float32)
    return np.repeat(cam[:, None, :], N_VIEWS, axis=1)


def main():
    args = parse_args()
    parts = args.traj.split("_")
    if len(parts) != 2:
        raise SystemExit(f"--traj {args.traj!r} must look like 99_03")
    stem = f"{args.object}_{args.functional}_{parts[1]}"
    raw_dir = Path(args.raw_root) / f"s{parts[0]}"
    mano_path = raw_dir / f"{stem}.mano.npy"
    object_path = raw_dir / f"{stem}.object.npy"
    for path in (mano_path, object_path):
        if not path.is_file():
            raise SystemExit(f"Not found: {path}")
    out_dir = Path(args.processed_root) / "seqs" / f"s{parts[0]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem}.npy"
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite (pass --overwrite): {out_path}")

    mano = np.load(mano_path, allow_pickle=True).item()
    obj = np.load(object_path, allow_pickle=True).astype(np.float64)
    frames = min([len(obj)] + [len(mano[s]["rot"]) for s in mano])

    joints = {
        side: mano_joints_world(args.mano_dir, side, mano[side])[:frames]
        for side in ("left", "right")
    }
    rot_l = np.asarray(mano["left"]["rot"], dtype=np.float64)[:frames]
    rot_r = np.asarray(mano["right"]["rot"], dtype=np.float64)[:frames]
    obj_rot = obj[:frames, 1:4]

    processed = {
        "world_coord": {
            "joints.left": joints["left"].astype(np.float32),
            "joints.right": joints["right"].astype(np.float32),
            "rot_l": rot_l.astype(np.float32),
            "rot_r": rot_r.astype(np.float32),
            "obj_rot": obj_rot.astype(np.float32),
        },
        "cam_coord": {
            "obj_rot_cam": to_cam(obj_rot),
            "rot_r_cam": to_cam(rot_r),
            "rot_l_cam": to_cam(rot_l),
            "is_valid": np.ones((frames, N_VIEWS), dtype=np.int64),
            "left_valid": np.ones((frames, N_VIEWS), dtype=np.int64),
            "right_valid": np.ones((frames, N_VIEWS), dtype=np.int64),
        },
        "params": {
            "rot_r": rot_r.astype(np.float32),
            "pose_r": np.asarray(mano["right"]["pose"], np.float32)[:frames],
            "trans_r": np.asarray(mano["right"]["trans"], np.float32)[:frames],
            "shape_r": np.repeat(np.asarray(mano["right"]["shape"], np.float32)[None],
                                 frames, axis=0),
            "fitting_err_r": np.zeros(frames, dtype=np.float64),
            "rot_l": rot_l.astype(np.float32),
            "pose_l": np.asarray(mano["left"]["pose"], np.float32)[:frames],
            "trans_l": np.asarray(mano["left"]["trans"], np.float32)[:frames],
            "shape_l": np.repeat(np.asarray(mano["left"]["shape"], np.float32)[None],
                                 frames, axis=0),
        },
    }
    np.save(out_path, processed, allow_pickle=True)
    # Round-trip check: the loader converts cam -> world with the inverse constant.
    back = Rotation.from_matrix(
        np.linalg.inv(WORLD2CAM)
        @ Rotation.from_rotvec(processed["cam_coord"]["obj_rot_cam"][:, 1, :]).as_matrix()
    ).as_rotvec()
    err = np.abs(back - obj_rot).max()
    print(f"[processed] wrote  : {out_path} ({frames} frames)")
    print(f"[processed] round-trip cam->world obj rot error: {err:.2e} rad")


if __name__ == "__main__":
    main()
