"""Turn a regrind retarget .npz into wrist-only tracking targets for the replay.

Only the two wrists are taken from the retarget file: `robot_pos_{side}` and
`robot_quat_{side}` hold the Allegro `base_link` pose in the ARCTIC world frame,
which is the frame the DexterousHandArctic replay already lives in.  Finger
joints, keypoints and the object motion stored alongside them are ignored, so
the object keeps following the ARCTIC sequence.

Two conversions are needed before the poses can be used as tracking targets:

* `base_link` -> `wrist`.  The tracked rigid body is the virtual `wrist` link of
  `xarm6_allegro_{right,left}.urdf`, which sits 9.5 cm down the `base_link` z
  axis (palm_joint -0.065 then wrist_joint -0.03, both without rotation).  The
  regrind hand URDF shares the same `base_link` frame, so only that translation
  differs.  Orientation is identical.
* Timeline.  The retarget covers the whole raw ARCTIC sequence upsampled by an
  integer factor, while the replay sequence drops the first `BEGIN_FRAME` frames
  and upsamples by `INTERPOLATE_TIME` (see high_level_planner/data_utils.py).
  Both grids are expressed in raw ARCTIC frame numbers and the retarget is
  resampled onto the replay grid, so wrists stay in sync with the object replay.

The exported file follows the `--wrist_pred_path` contract
(`coordinate_frame='isaac_world'`, `quaternion_order='xyzw'`); the task applies
the r2 correction that maps the raw wrist-link frame onto the measured hand
frame.

Standalone use:
    python retarget_wrist_targets.py --object microwave --traj_index 04_01
"""

import argparse
import os

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_ASSETS_ROOT = os.path.join(REPO_ROOT, "assets")

# base_link -> "wrist" fixed chain in xarm6_allegro_{right,left}.urdf.
WRIST_OFFSET_IN_BASE_LINK = np.array([0.0, 0.0, -0.095])
# high_level_planner/data_utils.py: DataLoader.begin_frame
BEGIN_FRAME = 30
# tasks/dexterous_hand_arctic.py: DataLoader(..., interpolate_time=1)
INTERPOLATE_TIME = 1
# laptop's regrind retargets come from ARCTIC "use_JJ" sequences (verified by
# frame count), so it is NOT grab-only despite the original repo treating it so.
GRAB_ONLY_OBJECTS = ("capsulemachine",)


def wxyz_to_xyzw(quaternion):
    return np.asarray(quaternion, dtype=np.float64)[..., [1, 2, 3, 0]]


def resolve_retarget_files(spec, object_name, traj_index, assets_root=DEFAULT_ASSETS_ROOT):
    """Return (left_file, right_file) for a trajectory directory or file."""
    if spec and spec.lower() != "auto":
        path = os.path.abspath(os.path.expanduser(spec))
    else:
        path = os.path.join(assets_root, object_name, f"s{traj_index}")
    if os.path.isfile(path):
        # A single file is only usable when it carries both hands.
        return path, path
    if not os.path.isdir(path):
        raise FileNotFoundError(f"No retarget trajectory at {path}")

    def pick(suffix):
        matches = sorted(
            name for name in os.listdir(path) if name.endswith(suffix)
        )
        if not matches:
            raise FileNotFoundError(f"No *{suffix} retarget file in {path}")
        return os.path.join(path, matches[0])

    return pick("_left.npz"), pick("_right.npz")


def arctic_frame_count(arctic_raw_data_path, object_name, traj_index):
    """Number of raw ARCTIC frames the replay sequence is built from."""
    sequence, sub_sequence = traj_index.split("_")[0], traj_index.split("_")[1]
    functional = (
        "grab"
        if object_name in GRAB_ONLY_OBJECTS or traj_index.endswith("_grab")
        else "use"
    )
    mano_path = os.path.join(
        os.path.expanduser(arctic_raw_data_path),
        f"s{sequence}",
        f"{object_name}_{functional}_{sub_sequence}.mano.npy",
    )
    if not os.path.isfile(mano_path):
        raise FileNotFoundError(mano_path)
    data = np.load(mano_path, allow_pickle=True).item()
    return len(data["right"]["rot"])


def _read_wrist_pose(npz_path, side):
    """Read one hand's wrist pose (xyzw) out of a retarget file."""
    with np.load(npz_path, allow_pickle=False) as data:
        keys = (f"robot_pos_{side}", f"robot_quat_{side}")
        if keys[0] not in data:
            # Single-hand schema; the file is assumed to describe this hand.
            keys = ("robot_pos", "robot_quat")
        missing = [key for key in keys if key not in data]
        if missing:
            raise KeyError(f"{npz_path} has no {side} wrist ({missing} missing)")
        position = np.asarray(data[keys[0]], dtype=np.float64)
        quaternion = wxyz_to_xyzw(data[keys[1]])
        mano_wrist = None
        mano_key = f"mano_joint_coords_{side}"
        if mano_key in data:
            mano_wrist = np.asarray(data[mano_key], dtype=np.float64)[:, 0]

    if position.ndim != 2 or position.shape[1] != 3:
        raise ValueError(f"{keys[0]} must have shape (T, 3), got {position.shape}")
    if quaternion.shape != (position.shape[0], 4):
        raise ValueError(
            f"{keys[1]} must have shape {(position.shape[0], 4)}, "
            f"got {quaternion.shape}"
        )
    if not np.isfinite(position).all() or not np.isfinite(quaternion).all():
        raise ValueError(f"{npz_path} contains non-finite {side} wrist values")
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError(f"{npz_path} contains a zero {side} quaternion")
    quaternion = quaternion / norm

    rotation = Rotation.from_quat(quaternion)
    wrist_position = position + rotation.apply(WRIST_OFFSET_IN_BASE_LINK)
    return wrist_position, rotation, mano_wrist


def _replay_time_grid(arctic_frames):
    """Raw ARCTIC frame numbers sampled by the replay sequence."""
    count = arctic_frames - BEGIN_FRAME
    if count < 2:
        raise ValueError(f"ARCTIC sequence is too short ({arctic_frames} frames)")
    resampled = (count - 1) * INTERPOLATE_TIME + count
    return BEGIN_FRAME + np.linspace(0.0, count - 1, resampled)


def build_wrist_targets(left_file, right_file, arctic_frames):
    """Resample both retargeted wrists onto the replay sequence timeline."""
    target_grid = _replay_time_grid(arctic_frames)
    arrays = {}
    report = {}
    for side, path in (("left", left_file), ("right", right_file)):
        position, rotation, mano_wrist = _read_wrist_pose(path, side)
        # The retarget spans the full raw sequence at a uniform rate.
        source_grid = np.linspace(0.0, arctic_frames - 1, position.shape[0])
        clipped = np.clip(target_grid, source_grid[0], source_grid[-1])
        arrays[f"{side}_pos"] = np.stack(
            [np.interp(clipped, source_grid, position[:, i]) for i in range(3)],
            axis=-1,
        ).astype(np.float32)
        arrays[f"{side}_quat"] = (
            Slerp(source_grid, rotation)(clipped).as_quat().astype(np.float32)
        )
        if mano_wrist is not None:
            # Sanity signal only: the Allegro wrist sits near the MANO wrist.
            report[side] = float(
                np.linalg.norm(position - mano_wrist, axis=-1).max()
            )
    return arrays, report


def export_wrist_targets(
    output_path, left_file, right_file, arctic_frames, verbose=True
):
    arrays, report = build_wrist_targets(left_file, right_file, arctic_frames)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.savez(
        output_path,
        coordinate_frame="isaac_world",
        quaternion_order="xyzw",
        **arrays,
    )
    if verbose:
        frames = arrays["left_pos"].shape[0]
        print(f"Retarget left  : {left_file}")
        print(f"Retarget right : {right_file}")
        for side, distance in sorted(report.items()):
            print(f"{side} wrist vs MANO wrist: max {distance:.3f} m")
        print(f"Wrote {frames} wrist targets to {os.path.abspath(output_path)}")
    return os.path.abspath(output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object", type=str, default="microwave")
    parser.add_argument("--traj_index", type=str, default="04_01")
    parser.add_argument(
        "--retarget_npz",
        type=str,
        default="auto",
        help="retarget trajectory directory or file ('auto' resolves by object/traj)",
    )
    parser.add_argument("--assets_root", type=str, default=DEFAULT_ASSETS_ROOT)
    parser.add_argument(
        "--arctic_raw_data_path",
        type=str,
        default="/home/david/ICRA_2026/arctic/data/arctic_data/data/raw_seqs",
    )
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    left_file, right_file = resolve_retarget_files(
        args.retarget_npz, args.object, args.traj_index, args.assets_root
    )
    frames = arctic_frame_count(
        args.arctic_raw_data_path, args.object, args.traj_index
    )
    output = args.output or os.path.join(
        "results",
        "wrist_tracking",
        "retarget",
        f"{args.object}_{args.traj_index}_wrist.npz",
    )
    export_wrist_targets(output, left_file, right_file, frames)


if __name__ == "__main__":
    main()
