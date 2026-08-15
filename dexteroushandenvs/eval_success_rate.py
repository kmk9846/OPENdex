"""Success rate from TensorBoard ``episode_lengths/iter``.

An episode is cut short only by a failure reset (object deviation, arm contact,
fall); a clean run reaches ``tracking_steps`` = 500 (dexterous_hand_arctic.py:
``end_step_buf = init_step + tracking_steps``, reset at
``progress_buf >= end_step_buf``). So the mean episode length divided by 500 is
the fraction of the reference trajectory the policy actually completes, and we
report that as the success rate.

The measurement window is the converged tail: smooth the curve, take the plateau
as the mean of the last ``--tail`` fraction, and start the window at the first
iteration from which the smoothed curve never again drops below
``(1 - --band)`` x plateau. Override per object with ``--from``.

Run (objdex env, from dexteroushandenvs/):
    python eval_success_rate.py
    python eval_success_rate.py --from microwave=4000 notebook=6000
"""

from __future__ import annotations

import argparse
import glob
import os
import re

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

MAX_STEPS = 500.0
TAG = "episode_lengths/iter"


def load(summary_dir):
    ea = EventAccumulator(summary_dir, size_guidance={"scalars": 0})
    ea.Reload()
    events = ea.Scalars(TAG)
    return [e.step for e in events], [e.value for e in events]


def smooth(ys, window):
    """Centered moving average; window is clamped to the series length."""
    n = len(ys)
    window = max(1, min(window, n))
    half = window // 2
    cum = [0.0]
    for y in ys:
        cum.append(cum[-1] + y)
    out = []
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        out.append((cum[hi] - cum[lo]) / (hi - lo))
    return out


def converged_index(ys, tail, band):
    """First index from which the smoothed curve stays inside the plateau band."""
    n = len(ys)
    sm = smooth(ys, max(21, n // 100))
    start_tail = int(n * (1.0 - tail))
    plateau = sum(sm[start_tail:]) / (n - start_tail)
    threshold = plateau * (1.0 - band)
    idx = start_tail
    for i in range(start_tail - 1, -1, -1):
        if sm[i] < threshold:
            break
        idx = i
    return idx, plateau


def label_of(run_dir):
    m = re.match(r"DexterousHandArctic_(.+?)_allegro_(\d\d_\d\d)", run_dir)
    return (m.group(1), m.group(2)) if m else (run_dir, "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/prioir_predict_allegro")
    ap.add_argument("--tail", type=float, default=0.2, help="tail fraction defining the plateau")
    ap.add_argument("--band", type=float, default=0.02, help="relative band around the plateau")
    ap.add_argument(
        "--from",
        dest="from_iter",
        nargs="*",
        default=[],
        metavar="OBJECT=ITER",
        help="override the window start for an object, e.g. microwave=4000",
    )
    args = ap.parse_args()

    overrides = dict(
        (kv.split("=")[0], int(kv.split("=")[1])) for kv in args.from_iter
    )

    rows = []
    for summary in sorted(glob.glob(os.path.join(args.runs, "*", "summaries"))):
        run = os.path.basename(os.path.dirname(summary))
        obj, traj = label_of(run)
        xs, ys = load(summary)
        if obj in overrides:
            start = next(
                (i for i, x in enumerate(xs) if x >= overrides[obj]), len(xs) - 1
            )
            note = "manual"
        else:
            start, _ = converged_index(ys, args.tail, args.band)
            note = "auto"
        window = ys[start:]
        mean = sum(window) / len(window)
        var = sum((y - mean) ** 2 for y in window) / len(window)
        rows.append(
            dict(
                obj=obj,
                traj=traj,
                total=xs[-1],
                start=xs[start],
                n=len(window),
                mean=mean,
                std=var**0.5,
                lo=min(window),
                hi=max(window),
                note=note,
            )
        )

    head = (
        f"{'object':<16}{'traj':<8}{'iters':>8}{'window from':>13}"
        f"{'mean len':>10}{'std':>8}{'min':>8}{'success':>10}"
    )
    print(head)
    print("-" * len(head))
    for r in rows:
        print(
            f"{r['obj']:<16}{r['traj']:<8}{r['total']:>8}"
            f"{r['start']:>10} ({r['note'][:4]}){r['mean']:>10.1f}{r['std']:>8.1f}"
            f"{r['lo']:>8.0f}{r['mean'] / MAX_STEPS * 100:>9.1f}%"
        )
    print("-" * len(head))
    overall = sum(r["mean"] for r in rows) / len(rows)
    print(f"{'mean over ' + str(len(rows)) + ' objects':<62}{overall / MAX_STEPS * 100:>9.1f}%")


if __name__ == "__main__":
    main()
