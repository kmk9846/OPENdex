#!/usr/bin/env python3
"""Overnight supervisor for the XHAND stiff-contact training queue (v2).

Adapted from stiff_supervisor.py (paxini). Additions: a decline rule that
restarts from the BEST checkpoint with a rotated seed, and freshness-aware
progress judging (only checkpoints written by the CURRENT attempt count as
"latest"; stale files from a killed attempt once tripped the decline rule on
a healthy run).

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
LOG = os.path.join(REPO, "runs/xhand_supervisor.log")
PRED = "results/wrist_retarget/runs/prior_4_robot"
HAND = "xhand"
DOUBLE_UNDERSCORE = {"box", "ketchup", "waffleiron"}

OBJECTS = [
    # (object, traj, run dirs to adopt, initial checkpoint or None)
    # User 2026-08-30: notebook ONLY until it succeeds.
    ("notebook", "08_03",
     ["DexterousHandArctic_notebook_xhand_08_03_30-14-19-42",
      "DexterousHandArctic_notebook_xhand_08_03_30-18-24-37"],
     None),
]

# Long-grind mode (2026-08-30 evening): paxini's stiff notebook only broke
# its plateau in a ~29k-epoch CONTINUOUS run (147 @12k -> 321 @29k, stable).
# Restart only on outright collapse, and let everything else grind.
DECLINE_FRAC = 0.25
DECLINE_EPOCHS = 4000

MIN_EP_STOP = 20000  # never plateau-stop before this many epochs
STALL_CKPTS = 8      # stop when best is this many checkpoints (x1000 ep) old
EP_CAP = 30000       # hard stop (paxini stiff notebook needed ~29k)
POLL_S = 300
MAX_RESUMES = 10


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
                mt = os.path.getmtime(f)
                if ep not in by_ep or mt > by_ep[ep][3]:
                    by_ep[ep] = (ep, float(m.group(2)), f, mt)
    return sorted(by_ep.values())


def pred_file(obj, traj):
    sep = "__" if obj in DOUBLE_UNDERSCORE else "_"
    return f"{PRED}/pred_{HAND}_{obj}{sep}{traj}.npz"


def launch(obj, traj, checkpoint=None, seed=22):
    log_path = os.path.join(REPO, f"runs/{obj}_{HAND}_stiff.log")
    cmd = [
        os.path.join(ENVBIN, "python"), "-u", "train_rlgames.py",
        "--task", "DexterousHandArctic", "--seed", str(seed), "--num_envs=2048",
        f"--hand={HAND}", f"--traj_index={traj}", f"--object={obj}",
        "--sim_device=cuda:0", "--rl_device=cuda:0", "--headless",
        "--stiff_contact",
        "--wrist_pred_path", pred_file(obj, traj),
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
    pat = os.path.join(REPO, "runs", f"DexterousHandArctic_{obj}_{HAND}_{traj}_*")
    return [os.path.basename(d) for d in glob.glob(pat) if os.path.getmtime(d) >= since]


def supervise(obj, traj, run_dirs, launched_at):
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
            latest = max(cks, key=lambda c: c[3])
            say(f"[{obj}] process died at ep~{latest[0]}; resume #{resumes}")
            launched_at = time.time()
            launch(obj, traj, checkpoint=latest[2], seed=22 + resumes)
            time.sleep(120)
            run_dirs += newest_dirs_for(obj, traj, launched_at)
            continue
        if not cks:
            continue
        best_ep, best_rew, best_path, _ = max(cks, key=lambda c: c[1])
        fresh = [c for c in cks if c[3] >= launched_at]
        if not fresh:
            say(f"[{obj}] alive; no checkpoint from this attempt yet "
                f"(best {best_rew:.0f} @ {best_ep})")
            continue
        last_ep, last_rew, _, _ = max(fresh, key=lambda c: c[3])
        say(f"[{obj}] alive; last ep {last_ep} rew {last_rew:.0f} (best {best_rew:.0f} @ {best_ep})")
        declined = (
            last_rew < DECLINE_FRAC * best_rew
            and (last_ep - best_ep) >= DECLINE_EPOCHS
            and resumes < MAX_RESUMES
        )
        if declined:
            resumes += 1
            say(f"[{obj}] decline: rew {last_rew:.0f} < {DECLINE_FRAC}x best "
                f"{best_rew:.0f}; restart #{resumes} from best ep {best_ep} "
                f"(seed {22 + resumes})")
            stop_training(pid, obj)
            launched_at = time.time()
            launch(obj, traj, checkpoint=best_path, seed=22 + resumes)
            time.sleep(120)
            run_dirs += newest_dirs_for(obj, traj, launched_at)
            continue
        stalled = last_ep >= MIN_EP_STOP and (last_ep - best_ep) >= STALL_CKPTS * 1000
        if stalled or last_ep >= EP_CAP:
            say(f"[{obj}] {'plateau' if stalled else 'epoch cap'}: stopping. best rew {best_rew:.0f} @ ep {best_ep}")
            stop_training(pid, obj)
            return cks


def main():
    say(f"=== supervisor start (queue: {', '.join(o for o, _, _, _ in OBJECTS)}) ===")
    for obj, traj, adopt, init_ckpt in OBJECTS:
        t0 = time.time()
        if training_pid() is None:
            launch(obj, traj, checkpoint=init_ckpt)
            time.sleep(120)
            adopt = adopt + newest_dirs_for(obj, traj, t0)
        else:
            say(f"[{obj}] adopting already-running training")
        cks = supervise(obj, traj, list(adopt), t0)
        if cks:
            best = max(cks, key=lambda c: c[1])
            say(f"[{obj}] DONE. best: rew {best[1]:.0f} @ ep {best[0]} -> {best[2]}")
    say("=== queue complete ===")


if __name__ == "__main__":
    main()
