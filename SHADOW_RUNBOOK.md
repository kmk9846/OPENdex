# Shadow 합류 런북 (multi-embodiment prior)

**2026-08-15 업데이트: 아래 1번(GT export)까지 전부 완료됨.**
`export_retarget_wristcontact_gt.py --robot shadow` + `export_human_kp.py
--robot shadow`로 138 traj / 11 객체가 `results/retarget_gt_shadow/`에 생성됐고
(FK 0.0mm 검증), 실데이터 joint 스모크까지 통과. 남은 것은 2~4번 학습 실행뿐.

2026-08-14 기준 준비 상태와, Shadow retarget이 도착한 날 실행할 순서.

## 이미 준비 완료 (재실행 불필요)

- **Embodiment 토큰**: `dexteroushandenvs/results/robot_tokens/{allegro,shadow}.npz`
  (Allegro 10×60, Shadow 12×60). 재추출:
  `python export_robot_structure_tokens.py --robot shadow`
- **트레이너 multi-robot 지원**: `--robot allegro,shadow` → robot별 GT bank,
  스텝별 round-robin 배치, robot별 norm stats(`norm_stats_<robot>.npz`),
  robot 접두사 eval(`curve.csv`의 `allegro:box__01_01` 형식,
  `pred_<robot>_<traj>.npz`), 체크포인트에 robot별 토큰 내장.
- **Warm start 호환 검증됨**: `prior_allegro_urdf/final.pth` → multi-robot
  모델에 state_dict 그대로 로딩됨.

## Shadow retarget 도착 후 순서

### 1. Shadow GT export (유일하게 남은 코드 작업)

`export_retarget_wristcontact_gt.py`는 Allegro 전용이므로 일반화 필요:

- `AllegroFK`(joint_ prefix, 16 DOF, base_link 가정) →
  `export_robot_structure_tokens.py`의 `HandTree`(generic FK) 재사용
- Shadow용 상수: URDF 경로, wrist 체인/오프셋(Allegro의
  `WRIST_OFFSET (0,0,-0.095)` 대응), `CONTACT_LINK_SELECTOR`
  (Shadow 링크명: palm, {ff,mf,rf,lf,th}{knuckle,proximal,middle,distal}, lfmetacarpal),
  hand DOF 수·retarget npz의 joint 순서 (**retarget 파일 열어서 확정할 것** —
  WRJ1/2 포함 여부 확인)
- wrist_cano의 기준 프레임을 정하면 토큰의 wrist 프레임과 일치시킬 것
  (현재 토큰은 palm 프레임 기준 — 다르면 토큰 재추출, 수 초 소요)
- 출력 경로 규약: `results/retarget_gt_shadow/<object>/<object>_<traj>_retarget_wristcontact_gt.npz`
  (트레이너가 `--robot`에 shadow가 있으면 이 경로를 기본으로 찾음)
- human_kp sidecar는 robot 무관이므로 기존 `results/retarget_gt/`에서 복사:
  ```bash
  for d in dexteroushandenvs/results/retarget_gt/*/; do
    o=$(basename $d); mkdir -p dexteroushandenvs/results/retarget_gt_shadow/$o
    cp $d/*_human_kp.npz dexteroushandenvs/results/retarget_gt_shadow/$o/
  done
  ```
- 품질 검증: export의 keypoint_report(FK vs retarget keypoint 거리)가
  Allegro 수준인지 확인 후 학습에 투입

### 2. Joint 학습 (scratch)

```bash
cd dexteroushandenvs
python tasks/train_wrist_retarget.py --robot allegro,shadow --run prior_joint \
    --steps 60000 \
    --holdout box__04_01,capsulemachine_07_02,espressomachine_01_01,ketchup__02_01,laptop_09_02,microwave_02_01,microwave_04_01,mixer_08_01,notebook_08_03,waffleiron__04_01
```

- round-robin이라 robot당 유효 스텝은 절반 → 60k = robot당 30k
- Shadow GT가 일부 trajectory만 먼저 나오면 그대로 돌려도 됨
  (holdout은 bank별 교집합으로 적용됨)

### 3. Warm start 버전 (수렴 비교용)

```bash
python tasks/train_wrist_retarget.py --robot allegro,shadow --run prior_joint_warm \
    --init-ckpt results/wrist_retarget/runs/prior_allegro_urdf/final.pth \
    --steps 30000 --holdout <위와 동일>
```

### 4. Ablation (논문 표)

- single-embodiment 베이스라인: `prior_allegro_urdf` (완료) + Shadow 단독 런
- no-token joint (토큰 없이 두 robot 혼합 — 토큰 기여 증명):
  현재는 `--robot`이 곧 토큰이므로, 필요 시 zero-token 플래그 추가 (10분 작업)
- held-out hand zero-shot은 3번째 손이 생겨야 가능

### 평가 읽는 법

- `curve.csv`: traj가 `<robot>:<traj>`로 접두사됨, split은 기존과 동일
- robot별 집계: traj 접두사로 필터 (eval print는 robot 통합 평균이므로 주의)
