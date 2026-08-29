"""Export canonicalised human (MANO) keypoints aligned to the retarget GT.

Object-only conditioning under-determines the wrist: demonstrations of the same
object motion place it 6-13cm apart (subject style), which floors any
unseen-trajectory prediction. The human keypoints of the SAME demonstration are
always available at deployment (the object trajectory is extracted from that
demonstration), and they determine the retargeted robot wrist almost exactly —
the robot wrist expressed in the human palm frame varies only 1.1-2.1cm across
demonstrations (measured on microwave/laptop/notebook). Conditioning on them
turns the task from generation into learned retargeting.

For every ``results/retarget_gt/<object>/<object>_<traj>_retarget_wristcontact_
gt.npz`` this writes a sidecar ``..._human_kp.npz`` with

* ``human_kp_cano`` (500, 126): MANO joint coordinates (21 joints x 3, left
  hand first) taken from the retarget npz ``mano_joint_coords_{left,right}`` at
  the exact GT timeline (retarget index 120 + 2t) and canonicalised with the
  same per-frame ARCTIC object base pose as ``wrist_cano``.

Run (objdex env):
    python export_human_kp.py                      # every object with GT
    python export_human_kp.py --objects microwave laptop notebook
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from retarget_wrist_targets import resolve_retarget_files

REPO = Path(__file__).resolve().parents[1]
GT_ROOT = REPO / "dexteroushandenvs/results/retarget_gt"
T = 500
INDICES = 120 + 2 * np.arange(T)

# The MANO keypoints are robot-independent (verified identical across the
# allegro/shadow retargets of one demo), but each robot's GT dir needs its own
# sidecars because the trajectory sets differ.
ROBOTS = {
    "allegro": {
        "gt_root": GT_ROOT,
        "assets_root": REPO / "assets/retarget/allegro",
    },
    "shadow": {
        "gt_root": REPO / "dexteroushandenvs/results/retarget_gt_shadow",
        "assets_root": REPO / "assets/retarget/shadow",
    },
    "paxini": {
        "gt_root": REPO / "dexteroushandenvs/results/retarget_gt_paxini",
        "assets_root": REPO / "assets/retarget/paxini",
    },
    "xhand": {
        "gt_root": REPO / "dexteroushandenvs/results/retarget_gt_xhand",
        "assets_root": REPO / "assets/retarget/xhand",
    },
}


def resolve_with_fallback(object_name: str, traj: str, assets_root: str):
    """Legacy GT keys ('04_02') may map to 's_04_02' folders (Shadow layout)."""
    try:
        return resolve_retarget_files("auto", object_name, traj, assets_root=assets_root)
    except FileNotFoundError:
        return resolve_retarget_files(
            "auto", object_name, "_" + traj.lstrip("_"), assets_root=assets_root
        )


def hand_key(data: "np.lib.npyio.NpzFile", stem: str, side: str) -> str:
    if f"{stem}_{side}" in data.files:
        return f"{stem}_{side}"
    if stem in data.files:
        return stem
    raise KeyError(f"{stem}[_{side}] missing; available: {sorted(data.files)}")


def export_trajectory(
    object_name: str, traj: str, gt_path: Path, assets_root: str
) -> Path:
    left_file, right_file = resolve_with_fallback(object_name, traj, assets_root)
    keypoints = {}
    base_pose = None
    for side, npz_path in (("left", left_file), ("right", right_file)):
        with np.load(npz_path, allow_pickle=False) as data:
            joints = np.asarray(
                data[hand_key(data, "mano_joint_coords", side)], dtype=np.float64
            )
            if INDICES[-1] >= joints.shape[0]:
                raise ValueError(
                    f"{npz_path}: {joints.shape[0]} frames, need {INDICES[-1] + 1}"
                )
            keypoints[side] = joints[INDICES]                     # (T,21,3)
            if base_pose is None:
                # wxyz -> xyzw, same convention as export_retarget_wristcontact_gt.
                quaternion = np.asarray(data["object_quat"], dtype=np.float64)[
                    INDICES
                ][:, [1, 2, 3, 0]]
                base_rotation = Rotation.from_quat(quaternion).as_matrix()
                base_translation = np.asarray(data["object_pos"], dtype=np.float64)[
                    INDICES
                ]
    if keypoints["left"].shape != (T, 21, 3):
        raise ValueError(f"{traj}: unexpected keypoint shape {keypoints['left'].shape}")

    canonical = np.empty((T, 2, 21, 3), dtype=np.float32)
    for index, side in enumerate(("left", "right")):              # contract: left first
        canonical[:, index] = np.einsum(
            "fji,fkj->fki", base_rotation, keypoints[side] - base_translation[:, None]
        )
    if not np.isfinite(canonical).all():
        raise ValueError(f"{traj}: non-finite canonical keypoints")

    output = gt_path.with_name(
        gt_path.name.replace("_retarget_wristcontact_gt.npz", "_human_kp.npz")
    )
    np.savez_compressed(output, human_kp_cano=canonical.reshape(T, 126))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--objects", nargs="*", default=None,
                        help="default: every object folder under the robot's GT root")
    parser.add_argument("--robot", default="allegro", choices=sorted(ROBOTS))
    args = parser.parse_args()
    gt_root = ROBOTS[args.robot]["gt_root"]
    assets_root = str(ROBOTS[args.robot]["assets_root"])

    objects = args.objects or sorted(
        folder.name for folder in gt_root.iterdir() if folder.is_dir()
    )
    total = 0
    for object_name in objects:
        pattern = str(gt_root / object_name / "*_retarget_wristcontact_gt.npz")
        for gt_file in sorted(glob.glob(pattern)):
            gt_path = Path(gt_file)
            traj = gt_path.name.replace(f"{object_name}_", "", 1).replace(
                "_retarget_wristcontact_gt.npz", ""
            )
            output = export_trajectory(object_name, traj, gt_path, assets_root)
            total += 1
        print(f"[{object_name}] exported {len(glob.glob(pattern))} trajectories")
    print(f"Exported {total} human-keypoint sidecars")


if __name__ == "__main__":
    main()
