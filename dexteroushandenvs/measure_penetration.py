"""Measure hand-probe penetration into the articulated object during play.

Rolls out a trained checkpoint (same setup as eval_checkpoint_metrics.py) and,
at every step, transforms the hand probes (fingertips + palm, both hands) into
each object part's local frame and computes their depth inside the part's
convex hull. The physics collides against VHACD hulls of the same meshes
(1-2 hulls per notebook part, i.e. nearly the convex hull), so hull depth is a
faithful proxy for what PhysX itself failed to push out.

Probe positions are tip-body origins: depths up to ~1.5 cm can be ordinary
surface contact (fingertip radius); anything beyond that is real penetration.

Run (objdex env, from dexteroushandenvs/, env bin on PATH for ninja):
    PEN_OUT=results/penetration/notebook_paxini.npz \
    EVAL_STOCHASTIC=1 EVAL_EARLY_RESET=1 \
    python measure_penetration.py --task DexterousHandArctic --headless \
        --seed 22 --num_envs=1 --hand=paxini --object=notebook \
        --traj_index=08_03 --play --checkpoint=... --wrist_pred_path=...
"""

import isaacgym  # noqa: F401  (must precede torch)
import numpy as np
import os
import torch
import yaml
from pathlib import Path

from scipy.spatial import ConvexHull

from utils.config import set_np_formatting, set_seed, get_args, parse_sim_params, load_cfg
from utils.parse_task import parse_task
from isaacgym.torch_utils import quat_apply, quat_conjugate
from rl_games.common.algo_observer import IsaacAlgoObserver
from rl_games.torch_runner import Runner

MAX_STEPS = 500


def load_part_hulls(task):
    """Convex-hull face planes (A|b, inside: A.x+b<=0) for bottom/top meshes."""
    object_name = task.used_training_objects[0]
    urdf_path = Path(task._asset_abspath(task.asset_files_dict[object_name]))
    mesh_dir = urdf_path.parent.parent / "object_vtemplates" / object_name
    planes = {}
    for part in ("bottom", "top"):
        verts = []
        with open(mesh_dir / f"{part}.obj") as f:
            for line in f:
                if line.startswith("v "):
                    verts.append([float(x) for x in line.split()[1:4]])
        verts = np.asarray(verts) * 0.001  # URDF scale
        hull = ConvexHull(verts)
        planes[part] = torch.tensor(
            hull.equations, dtype=torch.float, device=task.device
        )
    return planes


@torch.no_grad()
def step_depths(task, planes, finger_order):
    """Depth [m] of each probe inside each part hull; >0 means inside.

    Returns (probes_world, depth) with depth shaped (N, 2 sides, P probes,
    2 parts); parts ordered (bottom, top).
    """
    probes = torch.stack(
        [
            torch.stack(
                [getattr(task, f"{side}_hand_{finger}_pos") for finger in finger_order]
                + [getattr(task, f"dexterous_{side}_hand_pos")],
                dim=1,
            )
            for side in ("left", "right")
        ],
        dim=1,
    )  # (N, 2, P, 3)
    n, s, p, _ = probes.shape
    flat = probes.reshape(n, s * p, 3)

    inv_obj = quat_conjugate(task.object_rot)
    local = quat_apply(
        inv_obj.unsqueeze(1).expand(-1, s * p, -1).reshape(-1, 4),
        (flat - task.object_pos.unsqueeze(1)).reshape(-1, 3),
    ).view(n, s * p, 3)

    # The articulated part (top) additionally rotates about the hinge, which
    # passes through the URDF origin (checked: joint1 origin xyz = 0).
    half_angle = 0.5 * task.object_dof_pos[:, 0]
    door_quat = torch.cat(
        [
            task.contact_hinge_axis.unsqueeze(0) * torch.sin(half_angle).unsqueeze(-1),
            torch.cos(half_angle).unsqueeze(-1),
        ],
        dim=-1,
    )
    local_top = quat_apply(
        quat_conjugate(door_quat).unsqueeze(1).expand(-1, s * p, -1).reshape(-1, 4),
        local.reshape(-1, 3),
    ).view(n, s * p, 3)

    depths = []
    for part, pts in (("bottom", local), ("top", local_top)):
        eq = planes[part]  # (F, 4)
        signed = pts @ eq[:, :3].T + eq[:, 3]  # (N, S*P, F); inside: all <= 0
        depths.append((-signed.max(dim=-1).values).view(n, s, p))
    locals_part = torch.stack([local, local_top], dim=-2).view(n, s, p, 2, 3)
    return locals_part, torch.stack(depths, dim=-1)  # (N,2,P,2,3), (N,2,P,2)


def main():
    set_np_formatting()
    args = get_args(use_rlg_config=True)
    pen_out = os.environ.get("PEN_OUT")
    if not pen_out:
        raise SystemExit("set PEN_OUT=<path.npz>")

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
    cfg["env"]["disableEarlyReset"] = True
    pos_iters = int(os.environ.get("OBJDEX_POS_ITERS", "0"))
    if pos_iters > 0:
        sim_params.physx.num_position_iterations = pos_iters
        print(f"[pen] num_position_iterations = {pos_iters}")
    # Stock physics by default; set OBJDEX_REST_OFFSET to measure the play
    # rest-offset variant (train_rlgames --play defaults it to 0.005).
    rest_offset = float(os.environ.get("OBJDEX_REST_OFFSET", "0"))
    if rest_offset > 0.0:
        cfg["env"]["play_rest_offset"] = rest_offset
        print(f"[pen] play_rest_offset = {rest_offset * 1000:.1f} mm")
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

    planes = load_part_hulls(task)
    finger_order = (
        ["ff", "lf", "mf", "rf", "th"]
        if task.used_hand_type == "shadow"
        else ["ff", "mf", "rf", "th"]
    )
    probe_names = [f"{s}_{n}" for s in ("L", "R") for n in finger_order + ["palm"]]

    deterministic = not bool(int(os.environ.get("EVAL_STOCHASTIC", "0")))
    if bool(int(os.environ.get("EVAL_EARLY_RESET", "0"))):
        task.disable_early_reset = False
    episodes = int(os.environ.get("EVAL_EPISODES", "3"))
    print(f"[pen] hand={args.hand} object={args.object} traj={args.traj_index} "
          f"probes/side={len(finger_order) + 1} "
          f"actions={'mu' if deterministic else 'sampled'}")

    obs_dict = env.reset()
    # Warm-up episode: construction-time state differs from a reset state.
    for _ in range(MAX_STEPS + 5):
        actions = player.get_action(obs_dict["obs"], deterministic)
        obs_dict, _, dones, _ = env.step(actions)
        if dones.any():
            break

    all_depth, all_local, all_joint, ep_len = [], [], [], []
    for _ in range(episodes):
        d_hist, l_hist, j_hist = [], [], []
        for _ in range(MAX_STEPS + 5):
            actions = player.get_action(obs_dict["obs"], deterministic)
            obs_dict, _, dones, _ = env.step(actions)
            locals_part, depth = step_depths(task, planes, finger_order)
            d_hist.append(depth.cpu().numpy())
            l_hist.append(locals_part.cpu().numpy())
            j_hist.append(task.object_dof_pos[:, 0].cpu().numpy())
            if dones.any():
                break
        all_depth.append(np.stack(d_hist))  # (F, N, 2, P, 2)
        all_local.append(np.stack(l_hist))  # (F, N, 2, P, 2, 3)
        all_joint.append(np.stack(j_hist))
        ep_len.append(len(d_hist))

    os.makedirs(os.path.dirname(pen_out), exist_ok=True)
    np.savez(
        pen_out,
        hand=args.hand,
        object=args.object,
        traj=args.traj_index,
        checkpoint=args.checkpoint,
        probe_names=probe_names,
        ep_len=np.array(ep_len),
        **{f"depth_ep{i}": d for i, d in enumerate(all_depth)},
        **{f"local_ep{i}": l for i, l in enumerate(all_local)},
        **{f"joint_ep{i}": j for i, j in enumerate(all_joint)},
    )

    depth = np.concatenate([d.reshape(d.shape[0], -1, 2) for d in all_depth])
    per_step = depth.max(axis=(1, 2)) * 100  # worst probe depth per step, cm
    print(f"[pen] episode lengths: {ep_len}")
    print(f"[pen] worst-probe depth per step [cm]: "
          f"mean {per_step.mean():.2f}  p50 {np.percentile(per_step, 50):.2f}  "
          f"p90 {np.percentile(per_step, 90):.2f}  max {per_step.max():.2f}")
    for thr in (1.0, 2.0, 3.0):
        print(f"[pen] steps with any probe deeper than {thr:.0f} cm: "
              f"{(per_step > thr).mean() * 100:.1f}%")
    flat = np.concatenate([d.reshape(d.shape[0] * d.shape[1], len(probe_names), 2)
                           for d in all_depth])
    worst = flat.max(axis=(0, 2)) * 100
    ranked = sorted(zip(probe_names, worst), key=lambda kv: -kv[1])
    print("[pen] max depth per probe [cm]: "
          + "  ".join(f"{k}={v:.1f}" for k, v in ranked))
    print(f"[pen] saved {pen_out}")


if __name__ == "__main__":
    main()
