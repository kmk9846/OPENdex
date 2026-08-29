"""Rollout evaluation of a trained checkpoint: completion rate + tracking errors.

Runs the policy for one full reference trajectory (500 action steps) with
failure resets disabled, and records per-step object tracking errors:

- position error [m] vs the reference trajectory
- rotation error [rad] (geodesic angle)
- articulation joint error [rad]
- contact error [m]: mean distance from each valid predicted-contact target
  point to the nearest hand probe (4 fingertips + palm), both hands

Completion rate follows the paper metric: a step counts as completed when
pos_err <= 5 cm, rot_err * L_max <= 2.5 cm (L_max = longest bbox axis of the
object collision mesh), and joint_err <= 0.5 rad. Reported both as the
fraction of steps within thresholds and as the fraction until the first
violation. Evaluate with --num_envs=1: in multi-env sims the deterministic
policy collapses env trajectories onto a single marginal grasp that fails
at episode start, which training-time (stochastic) statistics never show.

Run (objdex env, from dexteroushandenvs/):
    METRICS_OUT=results/eval_prior_predict/box_04_01.npz \
    python eval_checkpoint_metrics.py --task DexterousHandArctic --headless \
        --num_envs=8 --hand=allegro --object=box --traj_index=04_01 --play \
        --checkpoint=runs/.../nn/DexterousHandArctic_box_allegro_04_01.pth \
        --wrist_pred_path results/wrist_retarget/runs/prior_predictor_allegro/pred_box__04_01.npz
"""

import isaacgym  # noqa: F401  (must precede torch)
import numpy as np
import os
import torch
import yaml
from pathlib import Path

from utils.config import set_np_formatting, set_seed, get_args, parse_sim_params, load_cfg
from utils.parse_task import parse_task
from isaacgym.torch_utils import quat_apply
from rl_games.common.algo_observer import IsaacAlgoObserver
from rl_games.torch_runner import Runner

from rollout_data_utils import load_collision_meshes

MAX_STEPS = 500
POS_THR = 0.05        # [m]
ROTLEN_THR = 0.025    # [m] = L_max * angle
JOINT_THR = 0.5       # [rad]


def object_longest_axis(task):
    """Longest bounding-box side of the object collision mesh (rest pose)."""
    object_name = task.used_training_objects[0]
    urdf_path = Path(task._asset_abspath(task.asset_files_dict[object_name]))
    meshes = load_collision_meshes(urdf_path, lambda name: name in {"bottom", "top"})
    verts = np.concatenate([m.vertices for m in meshes.values()], axis=0)
    return float((verts.max(axis=0) - verts.min(axis=0)).max())


@torch.no_grad()
def step_pose_errors(task):
    """Object pos/rot/joint error vs the reference at the current frame."""
    seq = task.seq_idx_tensor.view(-1).long()
    idx = torch.clamp(task.progress_buf.long(), max=task.obj_params.shape[1] - 1)
    target_pos = task.obj_params[seq, idx, 4:7]
    target_rot = task.obj_rot_quat[seq, idx]
    pos_err = torch.linalg.vector_norm(task.object_base_pos - target_pos, dim=-1)
    quat_dot = torch.sum(task.object_base_rot * target_rot, dim=-1).abs().clamp(max=1.0)
    rot_err = 2.0 * torch.acos(quat_dot)
    joint_err = torch.abs(task.object_dof_pos[:, 0] - task.obj_params[seq, idx, 0])
    return pos_err, rot_err, joint_err


@torch.no_grad()
def step_contact_error(task):
    """(sum of nearest-probe distances, count) over valid predicted-contact
    target points, both hands; mirrors _update_contact_targets geometry."""
    if not task.use_contact_target:
        return None, None
    num_envs = task.num_envs
    idx = torch.clamp(task.progress_buf, max=task.contact_frames - 1)
    points = task.contact_target_pts[idx]      # (N, 2, K, 3) part-local
    mask = task.contact_target_mask[idx]       # (N, 2, K)
    door = task.contact_target_door[idx]
    cap = points.shape[2]

    half_angle = 0.5 * task.object_dof_pos[:, 0]
    door_quat = torch.cat(
        [
            task.contact_hinge_axis.unsqueeze(0) * torch.sin(half_angle).unsqueeze(-1),
            torch.cos(half_angle).unsqueeze(-1),
        ],
        dim=-1,
    )
    flat = points.reshape(num_envs, -1, 3)
    rotated = quat_apply(
        door_quat.unsqueeze(1).expand(-1, flat.shape[1], -1).reshape(-1, 4),
        flat.reshape(-1, 3),
    ).view(num_envs, -1, 3)
    local = torch.where(door.reshape(num_envs, -1, 1), rotated, flat)
    world = quat_apply(
        task.object_rot.unsqueeze(1).expand(-1, local.shape[1], -1).reshape(-1, 4),
        local.reshape(-1, 3),
    ).view(num_envs, -1, 3) + task.object_pos.unsqueeze(1)
    world = world.view(num_envs, 2, cap, 3)

    # Mirror _update_contact_targets: shadow adds the little finger.
    finger_order = (
        ["ff", "lf", "mf", "rf", "th"]
        if task.used_hand_type in ("shadow", "xhand")
        else ["ff", "mf", "rf", "th"]
    )
    probes = {
        side: torch.stack(
            [getattr(task, f"{side}_hand_{finger}_pos") for finger in finger_order]
            + [getattr(task, f"dexterous_{side}_hand_pos")],
            dim=1,
        )
        for side in ("left", "right")
    }

    dist_sum = torch.zeros(num_envs, device=task.device)
    count = torch.zeros(num_envs, device=task.device)
    for hand_index, side in enumerate(("left", "right")):  # left first
        hand_world = world[:, hand_index]
        hand_mask = mask[:, hand_index].float()
        nearest = torch.cdist(hand_world, probes[side]).min(dim=-1).values  # (N, K)
        dist_sum += (nearest * hand_mask).sum(dim=1)
        count += hand_mask.sum(dim=1)
    return dist_sum, count


def main():
    set_np_formatting()
    args = get_args(use_rlg_config=True)
    metrics_out = os.environ.get("METRICS_OUT")
    if not metrics_out:
        raise SystemExit("set METRICS_OUT=<path.npz> (argparse rejects unknown flags)")

    config_name = "cfg/arctic/arctic.yaml"
    args.task_type = "RLgames"
    args.cfg_train = config_name
    cfg, cfg_train, logdir = load_cfg(args, use_rlg_config=True)
    sim_params = parse_sim_params(args, cfg, cfg_train)
    cfg_train["seed"] = args.seed
    cfg["env"]["numEnvs"] = args.num_envs
    cfg["env"]["test"] = True
    cfg["env"]["used_training_objects"] = [args.object]
    cfg["env"]["used_hand_type"] = args.hand
    cfg["env"]["traj_index"] = args.traj_index
    cfg["env"]["wrist_pred_path"] = args.wrist_pred_path
    if args.hand_base_setback is not None:
        cfg["env"]["hand_base_setback"] = args.hand_base_setback
    if args.hand_base_spread is not None:
        cfg["env"]["hand_base_spread"] = args.hand_base_spread
    if args.no_contact_target:
        cfg["env"]["use_contact_target"] = False
    cfg["env"]["disableEarlyReset"] = True  # metric thresholds applied offline
    cfg["record_video"] = False
    set_seed(cfg_train.get("seed", -1), cfg_train.get("torch_deterministic", False))

    task, env = parse_task(args, cfg, cfg_train, sim_params, None)

    with open(config_name, "r") as stream:
        rlgames_cfg = yaml.safe_load(stream)
        rlgames_cfg["params"]["config"]["name"] = "eval"
        rlgames_cfg["params"]["config"]["num_actors"] = env.num_environments
        rlgames_cfg["params"]["seed"] = cfg_train["seed"]
        rlgames_cfg["params"]["config"]["env_config"]["seed"] = cfg_train["seed"]
        rlgames_cfg["params"]["config"]["vec_env"] = env
        rlgames_cfg["params"]["config"]["env_info"] = env.get_env_info()
        rlgames_cfg["params"]["config"]["device"] = args.rl_device

    runner = Runner(IsaacAlgoObserver())
    runner.load(rlgames_cfg)
    player = runner.create_player()
    player.restore(args.checkpoint)
    player.has_batch_dimension = True

    longest_axis = object_longest_axis(task)
    print(f"[eval] object={args.object} traj={args.traj_index} "
          f"longest_axis={longest_axis * 100:.1f} cm")

    num_envs = task.num_envs
    episodes = int(os.environ.get("EVAL_EPISODES", "3"))
    # Stochastic (sampled) actions reproduce the training-time behavior policy
    # that TensorBoard episode-length statistics are measured under; the
    # deterministic mu-rollout can fail systematically where the sampled
    # policy does not. Also decorrelates envs, so multi-env eval is safe.
    deterministic = not bool(int(os.environ.get("EVAL_STOCHASTIC", "0")))
    print(f"[eval] actions: {'deterministic (mu)' if deterministic else 'stochastic (sampled)'}")
    early_reset = bool(int(os.environ.get("EVAL_EARLY_RESET", "0")))
    if early_reset:
        # Training-faithful mode: failure resets stay enabled, so a failed
        # episode ends immediately (like the TensorBoard episode-length stats)
        # instead of dragging a fallen object to step 500 and poisoning the
        # stale action applied during the next reset transition.
        task.disable_early_reset = False
        print("[eval] early (failure) resets: enabled (training-faithful)")

    obs_dict = env.reset()

    # Episode 1 starts from the construction-time state, which differs from a
    # proper reset_idx state; run it without recording and measure the
    # following `episodes` episodes.
    for _ in range(MAX_STEPS + 5):
        actions = player.get_action(obs_dict["obs"], deterministic)
        obs_dict, _, dones, _ = env.step(actions)
        if dones.any():
            break

    ep_pos, ep_rot, ep_joint, ep_csum, ep_ccnt, ep_len = [], [], [], [], [], []
    for _ in range(episodes):
        pos_hist, rot_hist, joint_hist, csum_hist, ccnt_hist = [], [], [], [], []
        for _ in range(MAX_STEPS + 5):
            actions = player.get_action(obs_dict["obs"], deterministic)
            obs_dict, _, dones, _ = env.step(actions)
            pos_err, rot_err, joint_err = step_pose_errors(task)
            csum, ccnt = step_contact_error(task)
            pos_hist.append(pos_err.cpu().numpy())
            rot_hist.append(rot_err.cpu().numpy())
            joint_hist.append(joint_err.cpu().numpy())
            if csum is not None:
                csum_hist.append(csum.cpu().numpy())
                ccnt_hist.append(ccnt.cpu().numpy())
            if dones.any():
                break
        def pad(hist, fill):
            arr = np.stack(hist)
            if arr.shape[0] < MAX_STEPS:
                # Episode ended in a failure reset: the remaining steps were
                # not completed — pad errors with inf, contact counts with 0.
                padding = np.full((MAX_STEPS - arr.shape[0],) + arr.shape[1:], fill)
                arr = np.concatenate([arr, padding], axis=0)
            return arr[:MAX_STEPS]

        ep_pos.append(pad(pos_hist, np.inf))
        ep_rot.append(pad(rot_hist, np.inf))
        ep_joint.append(pad(joint_hist, np.inf))
        ep_csum.append(pad(csum_hist, 0.0) if csum_hist else np.zeros_like(ep_pos[-1]))
        ep_ccnt.append(pad(ccnt_hist, 0.0) if ccnt_hist else np.zeros_like(ep_pos[-1]))
        ep_len.append(len(pos_hist))

    pos = np.stack(ep_pos)                 # (E, F, N)
    rot = np.stack(ep_rot)
    joint = np.stack(ep_joint)
    csum = np.stack(ep_csum)
    ccnt = np.stack(ep_ccnt)
    ep_len = np.array(ep_len)

    ok = (pos <= POS_THR) & (rot * longest_axis <= ROTLEN_THR) & (joint <= JOINT_THR)
    completion_frac = ok.mean(axis=1)      # per (episode, env): fraction of steps ok
    until_fail = np.zeros((episodes, num_envs))
    for e in range(episodes):
        for n in range(num_envs):
            bad = np.nonzero(~ok[e, :, n])[0]
            until_fail[e, n] = (bad[0] if bad.size else MAX_STEPS) / MAX_STEPS

    contact_mean = csum.sum(axis=1) / np.maximum(ccnt.sum(axis=1), 1.0)  # (E, N)
    os.makedirs(os.path.dirname(metrics_out), exist_ok=True)
    np.savez(
        metrics_out,
        object=args.object,
        traj=args.traj_index,
        checkpoint=args.checkpoint,
        longest_axis=longest_axis,
        pos_err=pos,
        rot_err=rot,
        joint_err=joint,
        contact_sum=csum,
        contact_cnt=ccnt,
        completion_frac=completion_frac,
        until_fail=until_fail,
        ep_len=ep_len,
    )
    finite = np.isfinite(pos)
    print(f"[eval] episodes: {episodes}  steps/ep: {pos.shape[1]}  envs: {num_envs}")
    print(f"[eval] episode lengths (env resets): {ep_len.tolist()}  "
          f"mean {ep_len.mean():.0f} -> {ep_len.mean() / MAX_STEPS * 100:.1f}%")
    print(f"[eval] completion (steps within thresholds): "
          f"{completion_frac.mean() * 100:.1f}%  per-ep {np.round(completion_frac.mean(axis=1) * 100, 1)}")
    print(f"[eval] completion (until first violation): {until_fail.mean() * 100:.1f}%")
    print(f"[eval] mean pos err: {pos[finite].mean() * 100:.2f} cm  "
          f"rot err: {np.degrees(rot[finite].mean()):.2f} deg  "
          f"joint err: {np.degrees(joint[finite].mean()):.2f} deg  "
          f"contact err: {contact_mean.mean() * 100:.2f} cm  (over completed steps)")
    print(f"[eval] saved {metrics_out}")


if __name__ == "__main__":
    main()
