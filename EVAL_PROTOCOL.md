# Checkpoint Rollout Evaluation Protocol (ObjDex / DexterousHandArctic)

이 문서는 학습된 RL 체크포인트(.pth)를 시뮬레이션에서 rollout하여 아래 표 형식의
정량 결과를 만드는 **검증된 평가 절차**를 기술한다. OPENdex 레포에서 개발/검증되었으며
(2026-08-11), 같은 계열 코드베이스(원본 ObjDex, DexterousHands 파생 rl_games 기반)에
그대로 적용하는 것을 목적으로 한다.

최종 산출물 예시 (per-object, 에피소드 10회 mean±std):

| Object | Success Rate (%) | Completion (%) | Pos err (cm) | Rot err (deg) | Joint err (deg) | Contact err (cm) |
|---|---|---|---|---|---|---|
| box | 97.6±7.2 | 71.2±8.5 | 2.05±0.24 | 3.02±0.32 | 1.92±0.27 | 2.35±0.06 |

---

## 1. 지표 정의

한 에피소드는 참조 궤적 **500 action step** (`tracking_steps=500`)이다.
매 스텝, 시뮬레이션 물체 상태를 참조 궤적의 같은 프레임과 비교한다.

각 스텝의 오차 (환경 버퍼에서 직접 계산; 아래 §4.3 코드 참고):

- **Pos err** [m]: `‖object_base_pos − obj_params[seq, t, 4:7]‖₂`
- **Rot err** [rad]: geodesic angle `2·acos(|⟨object_base_rot, obj_rot_quat[seq, t]⟩|)`
- **Joint err** [rad]: `|object_dof_pos[:,0] − obj_params[seq, t, 0]|` (관절 물체의 articulation)
- **Contact err** [m]: 예측 contact 목표점(유효한 것만) 각각에서 가장 가까운
  손 프로브(손끝 4개 + 손바닥, 양손)까지 거리의 평균. 환경의
  `_update_contact_targets()` 기하를 그대로 재현한다 (§4.4).
  `pred_*.npz`에 `pred_contact`가 없으면 이 열은 생략.

### 1.1 Success Rate (TB 학습 곡선과 동일 정의)

**실패 리셋이 발생하기 전까지 진행한 스텝 수 / 500.**
실패 리셋 임계값은 학습 환경의 것을 그대로 사용:
- `object_pos_reset = 0.05` m
- `object_rot_reset = 0.5` rad
- `object_joint_reset = 0.5` rad (단, **espressomachine은 0.2 rad** — env 코드의 per-object default)

이 정의는 TensorBoard `episode_lengths/iter`의 평균/500과 같으므로,
**학습 곡선의 수렴 성공률과 직접 비교(sanity check)가 가능**하다.
평가가 올바르면 두 값이 수 %p 이내로 일치해야 한다 (§6 검증 결과 참고).

### 1.2 Completion Rate (논문 주 지표, 더 엄격)

500 스텝 중 아래 세 조건을 **모두 만족한 스텝의 비율**:
- Pos err ≤ 5 cm
- **L_max × Rot err ≤ 2.5 cm** — L_max는 물체 collision mesh의 최장 bbox 축 길이 [m].
  (URDF의 `bottom`/`top` 링크 collision mesh 정점을 합쳐 `max(bbox_size)`로 계산)
- Joint err ≤ 0.5 rad

실패 리셋으로 에피소드가 500 스텝 전에 끝나면 **남은 스텝은 전부 미완수로 계산**
(분모는 항상 500).

### 1.3 오차 열 (Pos/Rot/Joint/Contact err)

**완주한(기록된) 스텝에 대한 평균**. 실패 리셋 이후의 낙하 구간은 포함하지 않는다.
mean±std는 에피소드 간(10회) 통계.

---

## 2. 평가 프로토콜 — 반드시 지킬 것

아래 4개 조건이 핵심이다. 하나라도 어기면 결과가 크게 왜곡된다 (§3의 함정 참고).

1. **`num_envs = 1`** 로 평가한다.
2. **Stochastic 행동** (정책 분포에서 샘플링, rl_games `get_action(obs, is_determenistic=False)`).
   TB 학습 통계가 샘플링 행동 기준이므로 이것이 apples-to-apples다.
3. **실패(early) 리셋을 켠 채로** 평가한다 (학습과 동일). `disableEarlyReset` 금지.
4. **첫 에피소드는 버린다** (환경 생성 직후 상태는 정상 reset 상태와 다름).
   이후 **10 에피소드**를 측정한다.

권장 실행 형태 (OPENdex의 스크립트 기준; 원본 ObjDex에서는 §4의 스크립트를 이식):

```bash
export PATH=<conda_env>/bin:$PATH   # isaacgym JIT가 env 안의 ninja를 찾도록 필수
METRICS_OUT=results/eval/<obj>_<traj>.npz EVAL_EPISODES=10 EVAL_STOCHASTIC=1 EVAL_EARLY_RESET=1 \
python eval_checkpoint_metrics.py --task DexterousHandArctic --headless --seed 22 \
    --num_envs=1 --hand=allegro --object=<obj> --traj_index=<traj> --play \
    --checkpoint=<run_dir>/nn/<best>.pth \
    --wrist_pred_path <pred_npz>          # 학습에 썼던 것과 같은 wrist/contact 예측 파일
```

체크포인트는 각 run 폴더 `nn/`의 **best**(이름에 `last_`가 붙지 않은 것)를 사용.
`--wrist_pred_path`는 **그 체크포인트 학습에 사용했던 것과 동일한 파일**이어야
observation 차원이 맞는다 (contact BPS obs가 pred_contact 유무에 따라 붙음).

---

## 3. 함정 (실측으로 확인된 실패 모드 — 그대로 재현됨)

### 3.1 멀티 env 평가는 깨진다 (가장 중요)

frame 0에서 ARCTIC 물체는 **공중에 떠 있고** (예: box z=1.04 m, support box 상단 0.96 m),
리셋 직후 ~5 프레임 안에 손이 받아야 한다. 그런데 rl_games 루프 구조상
**리셋이 일어나는 스텝에 적용되는 행동은 직전 에피소드 마지막 obs로 계산된 stale action**이다
(`pre_physics_step`: reset(env_ids) 후 그 행동을 그대로 적용).

- 직전 에피소드가 성공 상태로 끝난 env → stale action이 "잡고 있는" 행동 → 캐치 성공.
- 직전 에피소드가 실패(물체 낙하) 상태로 끝난 env → 쓰레기 행동 → 물체 자유낙하
  (v_z = −g·t 시그니처, 정확히 step ~5에서 pos 5cm 초과) → **영구 실패 루프**.

멀티 env에서는 생성 직후 첫 에피소드에서 우연히 성공한 env(경험상 마지막 env 하나)만
계속 성공하고 나머지는 전부 위 루프에 빠진다. 학습(2048 env)에서는 리셋 시점에 대부분의
env가 추적 중이라 이 문제가 통계에 안 드러난다. **따라서 num_envs=1이 학습 조건과 등가.**

### 3.2 Deterministic(mu) 행동은 성공률을 크게 낮춘다

box 기준: deterministic 44% vs stochastic 98% (TB 97.9%). TB와 비교하려면 반드시 샘플링.

### 3.3 실패 리셋을 끄면(disableEarlyReset) 실패가 전파된다

실패한 에피소드가 "떨어진 물체" 상태로 500 스텝까지 끌리고, 그 마지막 obs의 stale action이
다음 에피소드의 캐치를 망친다. 실패가 잦은 물체(espressomachine, notebook)가 크게
저평가된다 (espresso 75.9% → early reset 켜면 99.8%).

### 3.4 기타

- 첫 에피소드(환경 생성 직후)는 reset_idx를 거친 상태와 달라 측정에서 제외.
- 이 코드베이스의 `get_args()`는 unknown flag에서 argparse 에러 → 추가 옵션은
  **환경변수**(METRICS_OUT 등)로 전달.
- isaacgym gymtorch JIT 빌드에 `ninja` 필요 → conda env의 bin을 PATH에 추가하고 실행.
- 한 프로세스에 Isaac Gym sim은 1개만 → 물체(체크포인트)마다 **별도 프로세스**로 순차 실행.

---

## 4. 구현 (self-contained 참조 스크립트)

아래는 OPENdex에서 검증된 `eval_checkpoint_metrics.py` 전문이다.
원본 ObjDex에 넣을 때 확인할 것:

- `config_name`(rl_games 학습 yaml 경로), `parse_task`/`load_cfg` 시그니처가 같은지
- task 속성명: `obj_params`, `obj_rot_quat`, `seq_idx_tensor`, `progress_buf`,
  `object_base_pos/rot`, `object_dof_pos`, (contact 관련) `contact_target_pts/mask/door`,
  `contact_hinge_axis`, `contact_frames`, `left/right_hand_{ff,mf,rf,th}_pos`,
  `dexterous_left/right_hand_pos`, `use_contact_target`, `disable_early_reset`
- 이들이 없거나 이름이 다르면 해당 레포의 대응 버퍼로 치환 (오차 정의는 §1 유지)
- rl_games는 config에 `vec_env`/`env_info`를 넣으면 BasePlayer가 그 env를 쓰는
  버전이어야 함 (`player.py`: `self.env = config.get('vec_env')`)

```python
"""Rollout evaluation of a trained checkpoint: completion rate + tracking errors.

Runs the policy for full reference trajectories (500 action steps) and records
per-step object tracking errors:

- position error [m] vs the reference trajectory
- rotation error [rad] (geodesic angle)
- articulation joint error [rad]
- contact error [m]: mean distance from each valid predicted-contact target
  point to the nearest hand probe (4 fingertips + palm), both hands

Completion rate: a step counts as completed when pos_err <= 5 cm,
rot_err * L_max <= 2.5 cm (L_max = longest bbox axis of the object collision
mesh), and joint_err <= 0.5 rad; fraction of 500 steps.

Success rate (TB-comparable): steps until the env's own failure reset / 500.

Protocol: --num_envs=1, EVAL_STOCHASTIC=1, EVAL_EARLY_RESET=1, skip episode 1,
measure EVAL_EPISODES=10 episodes.

Run (from dexteroushandenvs/, conda env bin on PATH):
    METRICS_OUT=results/eval/box_04_01.npz EVAL_EPISODES=10 \
    EVAL_STOCHASTIC=1 EVAL_EARLY_RESET=1 \
    python eval_checkpoint_metrics.py --task DexterousHandArctic --headless \
        --seed 22 --num_envs=1 --hand=allegro --object=box --traj_index=04_01 \
        --play --checkpoint=<...>.pth --wrist_pred_path <pred_...npz>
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

    probes = {
        "left": torch.stack(
            [
                task.left_hand_ff_pos,
                task.left_hand_mf_pos,
                task.left_hand_rf_pos,
                task.left_hand_th_pos,
                task.dexterous_left_hand_pos,
            ],
            dim=1,
        ),
        "right": torch.stack(
            [
                task.right_hand_ff_pos,
                task.right_hand_mf_pos,
                task.right_hand_rf_pos,
                task.right_hand_th_pos,
                task.dexterous_right_hand_pos,
            ],
            dim=1,
        ),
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
    cfg["env"]["disableEarlyReset"] = True  # overridden below by EVAL_EARLY_RESET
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
    # policy does not.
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
```

### 4.1 실행 드라이버 (객체별 별도 프로세스, 순차)

```bash
#!/bin/bash
set -u
cd <repo>/dexteroushandenvs
export PATH=<conda_env>/bin:$PATH
OUT=results/eval_final; mkdir -p "$OUT"

# "<object> <traj> <run_dir> <pred_npz>" 목록을 레포에 맞게 채울 것
declare -a JOBS=(
  "box 04_01 <run_dir_box> pred_box__04_01.npz"
  # ...
)
for job in "${JOBS[@]}"; do
  read -r obj traj rundir pred <<< "$job"
  METRICS_OUT="$OUT/${obj}_${traj}.npz" EVAL_EPISODES=10 EVAL_STOCHASTIC=1 EVAL_EARLY_RESET=1 \
  python eval_checkpoint_metrics.py --task DexterousHandArctic --headless --seed 22 \
    --num_envs=1 --hand=allegro --object="$obj" --traj_index="$traj" --play \
    --checkpoint="runs/.../$rundir/nn/DexterousHandArctic_${obj}_allegro_${traj}.pth" \
    --wrist_pred_path "results/.../$pred" > "eval_${obj}_${traj}.log" 2>&1
  grep -E "^\[eval\]" "eval_${obj}_${traj}.log"
done
```

### 4.2 TB sanity check (필수)

평가 전/후로 TensorBoard `episode_lengths/iter`의 수렴 구간 평균/500을 구해
Success Rate와 비교한다. **몇 %p 이내로 일치해야 평가 하네스가 올바른 것.**
(OPENdex의 `eval_success_rate.py` 참고: 후반 20% plateau 평균, smoothing 후
plateau 밴드 아래로 다시 떨어지지 않는 첫 지점부터 window.)

### 4.3 / 4.4

오차·contact 계산 코드는 위 스크립트의 `step_pose_errors` / `step_contact_error`.
contact 기하 요점: 목표점은 part-local → 문(door) 파트는 시뮬 관절각으로 힌지 회전
→ 시뮬 물체 base pose로 world 변환 → 유효 마스크된 점만 손 프로브와의 최근접 거리.

---

## 5. 집계 및 표 생성

npz 스키마: `pos_err/rot_err/joint_err` (E=에피소드, F=500, N=1; 실패 이후 inf 패딩),
`contact_sum/contact_cnt` (E,F,N), `completion_frac` (E,N), `ep_len` (E,), `longest_axis`.

에피소드별 통계 → mean±std:

```python
import glob, numpy as np
for p in sorted(glob.glob("results/eval_final/*.npz")):
    d = np.load(p)
    succ = d["ep_len"] / 500.0                       # Success Rate (TB-comparable)
    comp = d["completion_frac"][:, 0]                # Completion (논문 기준)
    pos, rot, joint = d["pos_err"], d["rot_err"], d["joint_err"]
    csum, ccnt = d["contact_sum"], d["contact_cnt"]
    pe, re_, je, ce = [], [], [], []
    for e in range(pos.shape[0]):
        fin = np.isfinite(pos[e, :, 0])
        pe.append(pos[e, fin, 0].mean() * 100)       # cm
        re_.append(np.degrees(rot[e, fin, 0].mean()))
        je.append(np.degrees(joint[e, fin, 0].mean()))
        ce.append(csum[e, :, 0].sum() / max(ccnt[e, :, 0].sum(), 1.0) * 100)
    print(str(d["object"]), str(d["traj"]),
          f"succ {succ.mean()*100:.1f}±{succ.std()*100:.1f}",
          f"comp {comp.mean()*100:.1f}±{comp.std()*100:.1f}",
          f"pos {np.mean(pe):.2f}±{np.std(pe):.2f}",
          f"rot {np.mean(re_):.2f}±{np.std(re_):.2f}",
          f"joint {np.mean(je):.2f}±{np.std(je):.2f}",
          f"contact {np.mean(ce):.2f}±{np.std(ce):.2f}")
```

LaTeX 템플릿 (프리앰블에 `\newcommand{\std}[1]{{\scriptsize$\pm$#1}}` 필요):

```latex
\begin{table}[t]
\centering
\caption{Results of policy execution with predicted wrist and contact priors.}
\label{tab:policy_eval}
\footnotesize\setlength{\tabcolsep}{1.5pt}
\begin{tabular}{l c c c c c c}
\toprule
Trajectory & Success Rate & Completion & Pos. err. & Rot. err. & Joint err. & Contact err. \\
 & (\%) & (\%) & (cm) & ($^\circ$) & ($^\circ$) & (cm) \\
\midrule
Box (s04\_01) & 97.6\std{7.2} & 71.2\std{8.5} & 2.05\std{0.24} & 3.02\std{0.32} & 1.92\std{0.27} & 2.35\std{0.06} \\
% ... 나머지 행
\midrule
Mean & ... \\
\bottomrule
\end{tabular}
\end{table}
```

---

## 6. 기대 결과 (OPENdex prior-predict 체크포인트에서의 검증값)

이 프로토콜이 올바르게 이식되었는지 판단 기준: Success Rate가 TB 수렴 성공률과
아래처럼 일치해야 한다.

| Object | Rollout Success (%) | TB (수렴) (%) |
|---|---|---|
| box | 97.6 | 97.9 |
| espressomachine | 99.8 | 97.2 |
| laptop | 100.0 | 97.3 |
| microwave | 100.0 | 99.4 |
| mixer | 100.0 | 98.1 |
| notebook | 61.5 | 65.0 |

Completion(엄격 기준)은 Success보다 상당히 낮은 것이 정상 (평균 74.4% vs 93.1%).
회전 기준(L_max×각 ≤2.5cm ≈ 4–6°)이 지배적 제약이기 때문.
