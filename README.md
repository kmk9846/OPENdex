# OPEN : Object-Human Prior to Object-Robot Prior for Dexterous Manipulation of Articulated Objects

Bimanual Allegro hand manipulation of articulated ARCTIC objects in Isaac Gym.
A wrist-pose prediction model is trained on retargeted human demonstrations,
and its predictions drive the wrist targets of an RL policy
(`DexterousHandArctic`).

All commands run from `dexteroushandenvs/` in the `objdex` conda env:

```bash
cd dexteroushandenvs
conda activate objdex
```

## Data layout

| Path | Content |
|---|---|
| `assets/<object>/sXX_YY/<object>_XX_YY_{left,right}.npz` | Source: regrind retargets (robot wrist/fingers, MANO joints, object motion) |
| `results/retarget_gt/<object>/*_retarget_wristcontact_gt.npz` | Derived GT: canonical wrist + contact maps, T=500 |
| `results/retarget_gt/<object>/*_human_kp.npz` | Derived: canonicalised MANO keypoints (conditioning sidecar) |
| `results/wrist_retarget/runs/<run>/` | Training runs + exported predictions `pred_<object>_<traj>.npz` |

Objects: box, capsulemachine, espressomachine, ketchup, laptop, microwave,
mixer, notebook, waffleiron.

## Pipeline

### 1. Export ground truth from the retargets

```bash
python export_retarget_wristcontact_gt.py --object all
python export_human_kp.py
```

The first command converts every `assets/<object>/sXX_YY` retarget into a
`results/retarget_gt/<object>/..._retarget_wristcontact_gt.npz` (canonical
wrist pose, contact map, object BPS points on the fixed T=500 timeline).
The second writes the `..._human_kp.npz` sidecars next to them — **required**,
since training conditions on human keypoints by default (`--cond-human on`).

### 2. Train the wrist prediction model

```bash
python tasks/train_wrist_retarget.py --run test --steps 30000
```

Loads all GT + human-keypoint pairs, trains the wrist/contact model, and
writes checkpoints and per-trajectory predictions to
`results/wrist_retarget/runs/test/`.

### 3. Visualize a prediction (Isaac Gym viewer)

```bash
python tasks/visualize_wrist_retarget.py --run retarget_lmn_cont --object microwave --traj 04_01
```

Kinematic playback of the predicted wrists against the GT for one trajectory.

### 4. Train the RL policy with predicted wrist targets

```bash
python train_rlgames.py --task DexterousHandArctic --seed 22 --num_envs=2048 \
    --hand=allegro --traj_index=04_01 --object=microwave \
    --sim_device=cuda:0 --rl_device=cuda:0 --headless \
    --wrist_pred_path results/wrist_retarget/runs/test/pred_microwave_04_01.npz
```

`--wrist_pred_path` feeds the model's wrist prediction as the tracking target.
Canonical-frame predictions are lifted to the world frame using the object
poses stored in the matching `results/retarget_gt` file. Checkpoints land in
`runs/DexterousHandArctic_<object>_allegro_<traj>_<seed>-<timestamp>/nn/`.

### 5. Play / evaluate a trained policy

```bash
python train_rlgames.py --task DexterousHandArctic --seed 22 --num_envs=1 \
    --hand=allegro --traj_index=04_01 --object=microwave --play \
    --checkpoint=runs/DexterousHandArctic_microwave_allegro_04_01_22-15-51-30/nn/DexterousHandArctic_microwave_allegro_04_01.pth \
    --wrist_pred_path results/wrist_retarget/runs/mw_act_all/pred_microwave_04_01.npz
```

## Key files

| File | Role |
|---|---|
| `export_retarget_wristcontact_gt.py` | Step 1: retarget npz → GT npz |
| `export_human_kp.py` | Step 1: MANO keypoint sidecars |
| `retarget_wrist_targets.py` | Shared helpers: retarget file resolution, timeline constants |
| `rollout_data_utils.py` | Shared helpers: meshes, contacts, canonical frames |
| `tasks/train_wrist_retarget.py` | Step 2: wrist model training + prediction export |
| `tasks/train_wrist_stage_curriculum.py` | Library for step 2: network classes, diffusion, constants |
| `tasks/visualize_wrist_retarget.py` | Step 3: prediction viewer |
| `train_rlgames.py` | Steps 4–5: RL training / play |
| `tasks/dexterous_hand_arctic.py` | DexterousHandArctic task (consumes `--wrist_pred_path`) |
