#!/usr/bin/env python3
"""Overnight supervisor for the stiff-contact from-scratch training queue.

Runs detached (setsid) and works through OBJECTS in order: watches the active
training's periodic checkpoints (last_*_ep_N_rew_R.pth), stops the run when it
plateaus or hits the epoch cap, then launches the next object from scratch.
Crashed runs are resumed from their latest checkpoint (bounded retries).

Stop rule per object (user-approved plan 2026-08-25): converged enough =
best checkpoint is STALL_CKPTS*1000 epochs older than the newest one and the
newest epoch >= MIN_EP_STOP; hard cap at EP_CAP. "Doesn't fully work" objects
simply plateau low and get the same treatment - best checkpoint is kept and
the queue moves on.

Decisions are appended to runs/stiff_supervisor.log.
"""

import glob
import os
import re
import signal
import subprocess
import time

REPO = os.path.dirname(os.path.abspath(__file__))
ENVBIN = "/home/david/miniforge3/envs/objdex/bin"
LOG = os.path.join(REPO, "runs/stiff_supervisor.log")
PRED = "results/wrist_retarget/runs/prior_robot_all"

OBJECTS = [
    # (object, traj, already-running run dirs to adopt)
    # microwave DONE 2026-08-25 08:04: best rew 650 @ ep 11000
    # (runs/DexterousHandArctic_microwave_paxini_04_01_24-23-44-41).
    ("notebook", "08_03", []),
    ("laptop", "09_02", []),
]

MIN_EP_STOP = 6000   # never plateau-stop before this many epochs
STALL_CKPTS = 3      # stop when best is this many checkpoints (x1000 ep) old
EP_CAP = 12000       # hard stop
POLL_S = 300
MAX_RESUMES = 5


def say(msg):
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")


def training_pids():
    """All live pids whose cmdline matches the trainer (wrappers included) -
    killing only the first pgrep hit can leave the real python alive (bug
    seen 2026-08-25: killed an env/nohup wrapper, adopted microwave as
    notebook)."""
    try:
        pids = subprocess.check_output(
            ["pgrep", "-f", "python -u train_rlgames.py"], text=True
        ).split()
        return [int(p) for p in pids]
    except subprocess.CalledProcessError:
        return []


def training_pid():
    pids = training_pids()
    return pids[0] if pids else None


def checkpoints(run_dirs):
    """(epoch, reward, path) across the object's run dirs, epoch-sorted.
    A resumed run re-saves earlier epochs; keep the newest file per epoch."""
    by_ep = {}
    for d in run_dirs:
        for f in glob.glob(os.path.join(REPO, "runs", d, "nn", "last_*_ep_*_rew_*.pth")):
            m = re.search(r"_ep_(\d+)_rew_(-?[\d.]+)\.pth$", f)
            if m:
                ep = int(m.group(1))
                if ep not in by_ep or os.path.getmtime(f) > os.path.getmtime(by_ep[ep][2]):
                    by_ep[ep] = (ep, float(m.group(2)), f)
    return sorted(by_ep.values())


def launch(obj, traj, checkpoint=None):
    log_path = os.path.join(REPO, f"runs/{obj}_paxini_stiff_scratch.log")
    cmd = [
        os.path.join(ENVBIN, "python"), "-u", "train_rlgames.py",
        "--task", "DexterousHandArctic", "--seed", "22", "--num_envs=2048",
        "--hand=paxini", f"--traj_index={traj}", f"--object={obj}",
        "--sim_device=cuda:0", "--rl_device=cuda:0", "--headless",
        "--stiff_contact",
        "--wrist_pred_path", f"{PRED}/pred_paxini_{obj}_{traj}.npz",
    ]
    if checkpoint:
        cmd.append(f"--checkpoint={checkpoint}")
    env = dict(os.environ, PATH=f"{ENVBIN}:{os.environ.get('PATH', '')}")
    with open(log_path, "a") as lf:
        subprocess.Popen(cmd, cwd=REPO, stdout=lf, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, env=env, start_new_session=True)
    say(f"[{obj}] launched ({'resume ' + os.path.basename(checkpoint) if checkpoint else 'from scratch'})")


def stop_training(pid, obj):
    say(f"[{obj}] stopping pids {training_pids()}")
    for _ in range(30):
        pids = training_pids()
        if not pids:
            time.sleep(5)
            return
        for p in pids:
            try:
                os.kill(p, signal.SIGTERM)
            except ProcessLookupError:
                pass
        time.sleep(2)
    for p in training_pids():
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass
    time.sleep(5)


def newest_dirs_for(obj, traj, since):
    pat = os.path.join(REPO, "runs", f"DexterousHandArctic_{obj}_paxini_{traj}_*")
    return [os.path.basename(d) for d in glob.glob(pat) if os.path.getmtime(d) >= since]


def supervise(obj, traj, run_dirs):
    resumes = 0
    while True:
        time.sleep(POLL_S)
        cks = checkpoints(run_dirs)
        pid = training_pid()
        if pid is None:
            if resumes >= MAX_RESUMES or not cks:
                say(f"[{obj}] died with no resume budget/checkpoint; moving on")
                return cks
            resumes += 1
            latest = cks[-1]
            say(f"[{obj}] process died at ep~{latest[0]}; resume #{resumes}")
            t0 = time.time()
            launch(obj, traj, checkpoint=latest[2])
            time.sleep(120)
            run_dirs += newest_dirs_for(obj, traj, t0)
            continue
        if not cks:
            continue
        last_ep, last_rew, _ = cks[-1]
        best_ep, best_rew, _ = max(cks, key=lambda c: c[1])
        say(f"[{obj}] alive; last ep {last_ep} rew {last_rew:.0f} (best {best_rew:.0f} @ {best_ep})")
        stalled = last_ep >= MIN_EP_STOP and (last_ep - best_ep) >= STALL_CKPTS * 1000
        if stalled or last_ep >= EP_CAP:
            say(f"[{obj}] {'plateau' if stalled else 'epoch cap'}: stopping. best rew {best_rew:.0f} @ ep {best_ep}")
            stop_training(pid, obj)
            return cks


def main():
    say(f"=== supervisor start (queue: {', '.join(o for o, _, _ in OBJECTS)}) ===")
    for obj, traj, adopt in OBJECTS:
        if training_pid() is None:
            t0 = time.time()
            launch(obj, traj)
            time.sleep(120)
            adopt = adopt + newest_dirs_for(obj, traj, t0)
        else:
            say(f"[{obj}] adopting already-running training")
        cks = supervise(obj, traj, list(adopt))
        if cks:
            best = max(cks, key=lambda c: c[1])
            say(f"[{obj}] DONE. best: rew {best[1]:.0f} @ ep {best[0]} -> {best[2]}")
    say("=== queue complete ===")


if __name__ == "__main__":
    main()
