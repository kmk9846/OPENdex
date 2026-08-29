"""Zero-shot wrist+contact prediction for a trajectory a robot was never retargeted to.

The conditioning of the prior (object point track + object state + human
keypoints) is robot-independent, so a multi-embodiment checkpoint can predict
for any (robot, trajectory) pair as long as SOME robot's retarget GT carries
that trajectory's conditioning — e.g. predict Shadow wrist/contact for
microwave 04_01, which only the Allegro retarget covers. This is the deploy
path for the RL tracker: it writes ``pred_<robot>_<object>_<traj>.npz`` into
the run directory, the exact file ``--wrist_pred_path`` expects.

Mechanics: rebuilds the run's eval pipeline (closed-loop overlap-blended
windows) with the target robot's norm stats, embodiment tokens (from the
checkpoint) and rotation-anchor template. Because no GT wrist exists for the
target robot, the first window is seeded with the residual-zero
reconstruction (human wrist position + palm-anchor rotation) — the same
"robot start pose" stand-in role GT frame 0 plays in training eval; residuals
are 1-2cm so the seed is well inside the context-noise band the model was
trained with. The npz's ``gt_wrist`` field therefore holds this seed, NOT a
real GT, and the printed metrics are meaningless — only ``pred_wrist`` /
``pred_contact`` are.

Run (objdex env):
    python tasks/predict_wrist_traj.py --run prior_joint --robot shadow \
        --object microwave --traj 04_01
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from train_wrist_stage_curriculum import (
    CONTACT_W,
    NormStats,
    T,
    WRIST_W,
    mats_to_rot6d,
)
from train_wrist_retarget import (
    OUT_ROOT,
    REPO,
    RIGID_JOINTS,
    WristContactACT,
    evaluate,
    normalize_cond,
    plane_anchor,
    procrustes_anchor,
)

GT_ROOTS = ("results/retarget_gt", "results/retarget_gt_shadow", "results/retarget_gt_paxini", "results/retarget_gt_xhand")


def find_conditioning(object_name: str, traj: str) -> Path:
    """Any robot's GT works: the conditioning arrays are robot-independent."""
    candidates = [
        REPO / root / object_name /
        f"{object_name}_{sep}{traj}_retarget_wristcontact_gt.npz"
        for root in GT_ROOTS
        for sep in ("", "_")
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No retarget GT carries conditioning for {object_name} {traj}: "
        + ", ".join(str(c) for c in candidates)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--object", required=True)
    parser.add_argument("--traj", required=True, help="e.g. 04_01")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--eval-stride", type=int, default=16)
    args = parser.parse_args()

    device = torch.device(args.device)
    run_dir = OUT_ROOT / "runs" / args.run
    payload = torch.load(run_dir / "final.pth", map_location=device, weights_only=False)
    arch = payload["arch"]
    if arch.get("robot_width", 0) == 0:
        raise SystemExit(f"{args.run} was trained without embodiment tokens")
    tokens_np = payload["robot_tokens"]
    if isinstance(tokens_np, dict):
        if args.robot not in tokens_np:
            raise SystemExit(
                f"{args.run} has no tokens for {args.robot!r}; has {sorted(tokens_np)}"
            )
        tokens_np = tokens_np[args.robot]
    robot_tokens = torch.tensor(np.asarray(tokens_np, dtype=np.float32), device=device)

    net = WristContactACT(
        cond_width=arch["cond_width"], robot_width=arch["robot_width"]
    ).to(device)
    net.load_state_dict(payload["ema"])
    net.eval()

    # Conditioning (robot-independent) + this robot's normalisation stats.
    gt_path = find_conditioning(args.object, args.traj)
    gt = np.load(gt_path)
    human_path = gt_path.with_name(
        gt_path.name.replace("_retarget_wristcontact_gt.npz", "_human_kp.npz")
    )
    if not human_path.is_file():
        raise SystemExit(f"Missing human sidecar {human_path} (export_human_kp.py)")
    human = np.load(human_path)["human_kp_cano"].reshape(T, 2, 21, 3).astype(np.float64)
    joint_subset = {
        "wrist": [0], "palm": [0, 1, 7], "rigid": RIGID_JOINTS,
        "all": list(range(21)),
    }[arch["human_joints"]]
    cond = np.concatenate(
        [
            gt["obj_cano_bps"].reshape(T, -1).astype(np.float32),
            gt["obj_state"].astype(np.float32),
            human[:, :, joint_subset, :].reshape(T, -1).astype(np.float32),
        ],
        axis=1,
    )
    stats_path = run_dir / f"norm_stats_{args.robot}.npz"
    if not stats_path.is_file():
        stats_path = run_dir / "norm_stats.npz"
    stats = NormStats(stats_path, device)
    cond_n = normalize_cond(stats, torch.tensor(cond, device=device))[None]

    # Rotation anchor + residual-zero wrist seed (the "robot start pose"
    # stand-in for the closed-loop context of the first window).
    if not arch["wrist_residual"]:
        raise SystemExit("This script currently assumes --wrist-residual runs")
    human_wrist = human[:, :, 0, :].copy()                    # (T,2,3)
    palm_rot = np.empty((T, 2, 3, 3), dtype=np.float64)
    template_path = run_dir / f"rot_anchor_template_{args.robot}.npz"
    if not template_path.is_file():
        template_path = run_dir / "rot_anchor_template.npz"
    templates = np.load(template_path) if arch["rot_anchor"] == "procrustes" else None
    for hand, template_key in ((0, "left"), (1, "right")):
        palm_rot[:, hand] = (
            procrustes_anchor(human[:, hand], templates[template_key])
            if templates is not None
            else plane_anchor(human[:, hand])
        )
    seed = np.zeros((T, WRIST_W), dtype=np.float32)
    for hand, offset in ((0, 0), (1, 9)):
        seed[:, offset : offset + 3] = human_wrist[:, hand]
        seed[:, offset + 3 : offset + 9] = mats_to_rot6d(palm_rot[:, hand])

    key = f"{args.object}_{args.traj}"
    entry = {
        "wrist": seed,                                        # frame-0 seed only
        "contact": np.zeros((T, CONTACT_W), dtype=np.float32),
        "human_wrist": human_wrist,
        "palm_rot": palm_rot,
    }
    rows = evaluate(
        net, None, stats, {key: entry}, cond_n, [key], {key}, run_dir,
        int(payload.get("step", 0)), args.eval_stride,
        cond_wrist=arch["cond_wrist"], wrist_residual=True,
        robot_tokens=robot_tokens, file_prefix=f"{args.robot}_",
    )
    output = run_dir / f"pred_{args.robot}_{key}.npz"
    pred = np.load(output)["pred_wrist"]
    drift = np.linalg.norm(np.diff(pred[:, 0:3], axis=0), axis=1).max()
    print(
        f"[predict] wrote {output}\n"
        f"[predict] conditioning from {gt_path.name}, stats {stats_path.name}, "
        f"tokens {tuple(robot_tokens.shape)}\n"
        f"[predict] NOTE: gt_wrist in the npz is the residual-zero seed, not GT; "
        f"the eval row metrics are meaningless for this zero-shot trajectory\n"
        f"[predict] sanity: max frame-to-frame left wrist step {drift * 100:.2f} cm"
    )
    del rows


if __name__ == "__main__":
    main()
