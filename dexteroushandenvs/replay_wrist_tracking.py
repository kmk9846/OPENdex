"""Zero-action ARCTIC wrist-tracking replay without an RL policy."""

import csv
import os
from datetime import datetime

from retarget_wrist_targets import (
    arctic_frame_count,
    export_wrist_targets,
    resolve_retarget_files,
)
from utils.config import get_args, load_cfg, parse_sim_params, set_np_formatting, set_seed
from utils.parse_task import parse_task
import torch


def normalize_quat(quat):
    return quat / torch.clamp(torch.linalg.vector_norm(quat, dim=-1, keepdim=True), min=1e-8)


def rotation_error(actual, reference):
    """Return the shortest quaternion angular distance in radians."""
    actual = normalize_quat(actual)
    reference = normalize_quat(reference)
    dot = torch.sum(actual * reference, dim=-1).abs().clamp(max=1.0)
    return 2.0 * torch.acos(dot)


def scalar(tensor):
    return float(tensor.detach().cpu().reshape(-1)[0])


def vector(tensor):
    return tensor.detach().cpu().reshape(-1).tolist()


def summarize(rows, key):
    values = torch.tensor([row[key] for row in rows], dtype=torch.float64)
    return float(values.mean()), float(values.max()), float(values[-1])


def main():
    set_np_formatting()
    args = get_args(use_rlg_config=True)
    args.task_type = "RLgames"
    args.cfg_train = "cfg/arctic/arctic.yaml"

    cfg, cfg_train, _ = load_cfg(args, use_rlg_config=True)
    cfg["env"]["numEnvs"] = args.num_envs if args.num_envs > 0 else 1
    cfg["env"]["test"] = True
    cfg["env"]["test_wrist_tracking"] = True
    cfg["env"]["disable_collisions"] = True
    cfg["env"]["show_mano_skeleton"] = True
    cfg["env"]["replay_object_motion"] = True
    cfg["env"]["wrist_tracking_rotation_gain"] = 0.5
    cfg["env"]["right_wrist_tracking_rotation_gain"] = 1.0
    cfg["env"]["align_xarm_bases_to_wrist"] = False
    cfg["env"]["wrist_tracking_start_step"] = int(
        os.environ.get("WRIST_TRACKING_START_STEP", "30")
    )
    cfg["env"]["wrist_tracking_start_distance"] = float(
        os.environ.get("WRIST_TRACKING_START_DISTANCE", "0.4")
    )
    cfg["env"]["wrist_tracking_approach_steps"] = max(
        0, int(os.environ.get("WRIST_TRACKING_APPROACH_STEPS", "120"))
    )
    # Raise both wrist_link home targets along global z while the xArm bases
    # stay fixed; the arm IK settles into the lifted pose before tracking.
    wrist_home_z_offset = float(os.environ.get("WRIST_HOME_Z_OFFSET", "0.0"))
    cfg["env"]["wrist_home_z_offset"] = wrist_home_z_offset
    cfg["env"]["used_training_objects"] = [args.object or "box"]
    cfg["env"]["used_hand_type"] = args.hand
    cfg["env"]["traj_index"] = args.traj_index
    if getattr(args, "hide_right_hand", False):
        cfg["env"]["hide_right_hand"] = True
    if getattr(args, "fix_object_base", False):
        cfg["env"]["fix_object_base"] = True
    if args.wrist_pred_path:
        # Replace the ARCTIC/MANO wrist targets with a direct prediction so the
        # simulated Allegro arms track the predicted wrist poses instead.
        cfg["env"]["wrist_pred_path"] = args.wrist_pred_path
    elif args.retarget_npz:
        # Take only the two wrists out of a regrind retarget trajectory and feed
        # them through the same direct-prediction path; the object still follows
        # the ARCTIC sequence.
        object_name = cfg["env"]["used_training_objects"][0]
        left_file, right_file = resolve_retarget_files(
            args.retarget_npz, object_name, args.traj_index
        )
        cfg["env"]["wrist_pred_path"] = export_wrist_targets(
            os.path.join(
                "results",
                "wrist_tracking",
                "retarget",
                f"{object_name}_{args.traj_index}_wrist.npz",
            ),
            left_file,
            right_file,
            arctic_frame_count(
                cfg["env"]["arctic_raw_data_path"], object_name, args.traj_index
            ),
        )
    tracking_time_scale = max(1, int(os.environ.get("WRIST_TRACKING_TIME_SCALE", "1")))
    cfg["env"]["wrist_tracking_time_scale"] = tracking_time_scale
    cfg["record_video"] = False

    sim_params = parse_sim_params(args, cfg, cfg_train)
    default_seed = cfg_train.get("params", {}).get("config", {}).get("env_config", {}).get("seed", 42)
    cfg_train["seed"] = args.seed if args.seed is not None else default_seed
    set_seed(cfg_train["seed"], cfg_train.get("torch_deterministic", False))

    task, env = parse_task(args, cfg, cfg_train, sim_params, None)
    actions = torch.zeros((task.num_envs, task.num_actions), device=task.device)
    rows = []
    completed = False

    warmup_steps = int(os.environ.get("WRIST_TRACKING_WARMUP_STEPS", "2"))
    for _ in range(warmup_steps):
        # The first rigid-body tensor can still describe the pre-reset pose.
        # Re-capture while the common home pose settles instead of steering
        # back toward that stale transform.
        if hasattr(task, "wrist_tracking_home_pose_captured"):
            task.wrist_tracking_home_pose_captured.zero_()
        if hasattr(task, "wrist_tracking_approach_buf"):
            task.wrist_tracking_approach_buf.zero_()
        env.step(actions)
        task.progress_buf.zero_()
        task.reset_buf.zero_()
    if hasattr(task, "wrist_tracking_home_pose_captured"):
        task.wrist_tracking_home_pose_captured.zero_()
    if hasattr(task, "wrist_tracking_approach_buf"):
        task.wrist_tracking_approach_buf.zero_()
    if warmup_steps:
        print("Warm-up right arm q:", vector(task.dexterous_hand_dof_pos[:, :6]))
        print("Warm-up left arm q:", vector(task.dexterous_hand_another_dof_pos[:, :6]))

    if wrist_home_z_offset != 0.0:
        # Let the arm IK converge onto the lifted home pose (wrist_link raised
        # by wrist_home_z_offset in global z, bases fixed) before tracking.
        # Home stays captured so the lifted target is fixed; progress and
        # approach counters are held at zero so no trajectory frame is skipped.
        lift_steps = int(os.environ.get("WRIST_HOME_LIFT_STEPS", "60"))
        for _ in range(lift_steps):
            if hasattr(task, "wrist_tracking_approach_buf"):
                task.wrist_tracking_approach_buf.zero_()
            env.step(actions)
            task.progress_buf.zero_()
            task.reset_buf.zero_()
        print(
            f"Lifted wrist home pose by {wrist_home_z_offset:+.3f} m over "
            f"{lift_steps} settle steps."
        )
        print("Lifted right arm q:", vector(task.dexterous_hand_dof_pos[:, :6]))
        print("Lifted left arm q:", vector(task.dexterous_hand_another_dof_pos[:, :6]))

    if os.environ.get("WRIST_TRACKING_INFINITE", "1") == "1":
        print("Infinite wrist-tracking replay started. Press Ctrl+C to stop.")
        try:
            while True:
                env.step(actions)
        except KeyboardInterrupt:
            print("Infinite wrist-tracking replay stopped.")
        return

    expected_steps = 500 * tracking_time_scale
    requested_steps = int(os.environ.get("WRIST_TRACKING_STEPS", str(expected_steps)))
    # Do not call env.reset(): this repository's wrapper takes one random-action step.
    for step in range(requested_steps):
        _, _, done, _ = env.step(actions)

        if not torch.isfinite(task.dof_state).all() or not torch.isfinite(task.rigid_body_states).all():
            raise RuntimeError(f"Non-finite simulator state at step {step}")

        right_pos_error = torch.linalg.vector_norm(
            task.dexterous_right_hand_pos - task.r_pos_global, dim=-1
        )
        left_pos_error = torch.linalg.vector_norm(
            task.dexterous_left_hand_pos - task.l_pos_global, dim=-1
        )
        right_rot_error = rotation_error(task.dexterous_right_hand_rot, task.r_rot_global)
        left_rot_error = rotation_error(task.dexterous_left_hand_rot, task.l_rot_global)
        object_pos_error = torch.linalg.vector_norm(
            task.object_pos - task.object_replay_pos_global, dim=-1
        )
        object_rot_error = rotation_error(
            task.object_rot, task.object_replay_rot_global
        )
        object_joint_error = torch.abs(
            task.object_dof_pos[:, :1] - task.object_replay_joint_global
        )

        row = {
            "step": step,
            "progress": int(task.progress_buf[0].item()),
            "right_pos_error_m": scalar(right_pos_error),
            "left_pos_error_m": scalar(left_pos_error),
            "right_rot_error_rad": scalar(right_rot_error),
            "left_rot_error_rad": scalar(left_rot_error),
            "object_pos_error_m": scalar(object_pos_error),
            "object_rot_error_rad": scalar(object_rot_error),
            "object_joint_error_rad": scalar(object_joint_error),
            "done": int(done[0].item()),
        }
        for prefix, value in (
            ("right_reference_pos", task.r_pos_global),
            ("right_actual_pos", task.dexterous_right_hand_pos),
            ("left_reference_pos", task.l_pos_global),
            ("left_actual_pos", task.dexterous_left_hand_pos),
            ("right_reference_quat", task.r_rot_global),
            ("right_actual_quat", task.dexterous_right_hand_rot),
            ("left_reference_quat", task.l_rot_global),
            ("left_actual_quat", task.dexterous_left_hand_rot),
        ):
            names = ("x", "y", "z", "w") if "quat" in prefix else ("x", "y", "z")
            for name, component in zip(names, vector(value)):
                row[f"{prefix}_{name}"] = component
        for index in range(6):
            row[f"right_arm_q_{index + 1}"] = scalar(task.dexterous_hand_dof_pos[:, index])
            row[f"left_arm_q_{index + 1}"] = scalar(task.dexterous_hand_another_dof_pos[:, index])
            row[f"right_arm_target_{index + 1}"] = scalar(task.cur_targets[:, index])
            row[f"left_arm_target_{index + 1}"] = scalar(
                task.cur_targets[:, task.num_dexterous_hand_dofs + index]
            )
        rows.append(row)

        if bool(done[0].item()):
            completed = len(rows) == expected_steps and row["progress"] == expected_steps
            break

    output_dir = os.path.join("results", "wrist_tracking")
    os.makedirs(output_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(
        output_dir,
        f"{args.hand}_{args.object or 'box'}_{args.traj_index}_{stamp}.csv",
    )
    with open(output_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV: {os.path.abspath(output_path)}")
    print(
        f"{expected_steps}-step completed: {completed} "
        f"(envs={task.num_envs}, rows={len(rows)}, progress={rows[-1]['progress']})"
    )
    for side in ("right", "left"):
        for kind, unit in (("pos_error_m", "m"), ("rot_error_rad", "rad")):
            mean, maximum, final = summarize(rows, f"{side}_{kind}")
            print(
                f"{side} {kind}: mean={mean:.6f} {unit}, "
                f"max={maximum:.6f} {unit}, final={final:.6f} {unit}"
            )
    for kind, unit in (
        ("object_pos_error_m", "m"),
        ("object_rot_error_rad", "rad"),
        ("object_joint_error_rad", "rad"),
    ):
        mean, maximum, final = summarize(rows, kind)
        print(
            f"{kind}: mean={mean:.6f} {unit}, "
            f"max={maximum:.6f} {unit}, final={final:.6f} {unit}"
        )

    if requested_steps >= expected_steps and not completed:
        raise RuntimeError(
            f"Wrist-tracking replay ended before the expected {expected_steps}th transition"
        )


if __name__ == "__main__":
    main()
