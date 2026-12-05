"""Time to target of one or more evaluated runs (tools/evaluate.py output).

For each run directory (or direct eval CSV path), reads ``--file`` (default: auto-detect ``eval.csv`` or a unique
``eval_*.csv``): one row per checkpoint with ``train_wall_h``, ``norm_return`` and ``n_failed``. Reports, in minutes
of training wall-clock:

  first >= thr      first checkpoint with normalized return >= thr
  stable k          first checkpoint from which k consecutive checkpoints on the ``ckpt_every`` grid all have
                    normalized return >= thr and failed clips <= ``--max_fail``

Consecutive checkpoints are ``ckpt_every`` iterations apart (from the run's ``args.json`` or ``--step``): off-grid
checkpoints (e.g. from ``--max_hours`` or ``--ckpt_minutes``) count for "first" only, and a missing grid checkpoint
breaks a stable run.

Usage:
    python tools/time_to_target.py logs/reproduce/s1 logs/reproduce/s2 logs/reproduce/s3 --file eval_2000.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics


def resolve_eval_csv(run_or_csv: str, file_name: str | None = None) -> str:
    if os.path.isfile(run_or_csv):
        return run_or_csv
    if file_name:
        path = os.path.join(run_or_csv, file_name)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"eval CSV not found: {path}")
        return path
    default = os.path.join(run_or_csv, "eval.csv")
    if os.path.isfile(default):
        return default
    matches = sorted(glob.glob(os.path.join(run_or_csv, "eval_*.csv")))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(os.path.basename(m) for m in matches)
        raise ValueError(f"{run_or_csv}: multiple eval CSVs found ({names}); pass --file <name>")
    raise FileNotFoundError(f"{run_or_csv}: no eval.csv or eval_*.csv found")


def find_ckpt_step(run_or_csv: str, step_override: int | None = None) -> int | None:
    if step_override is not None:
        return step_override
    base = os.path.dirname(os.path.abspath(run_or_csv)) if os.path.isfile(run_or_csv) else os.path.abspath(run_or_csv)
    for cand in (os.path.join(base, "args.json"), os.path.join(os.path.dirname(base), "args.json")):
        if os.path.isfile(cand):
            with open(cand) as fh:
                a = json.load(fh)
            if "ckpt_every" in a and int(a["ckpt_every"]) > 0:
                return int(a["ckpt_every"])
    return None


def read_run(run_or_csv: str, file_name: str | None = None, step_override: int | None = None) -> tuple[list[tuple[int, float, float, float]], int | None]:
    path = resolve_eval_csv(run_or_csv, file_name)
    with open(path, newline="") as fh:
        rows = [
            (int(r["iteration"]), float(r["train_wall_h"]) * 60.0, float(r["norm_return"]), float(r["n_failed"]))
            for r in csv.DictReader(fh)
        ]
    return sorted(rows), find_ckpt_step(run_or_csv, step_override)


def first_hit(rows: list[tuple[int, float, float, float]], thr: float) -> tuple[int, float] | None:
    return next(((it, m) for it, m, ret, _ in rows if ret >= thr), None)


def stable_hit(rows: list[tuple[int, float, float, float]], step: int | None, thr: float, k: int, max_fail: float = 0.0) -> tuple[int, float] | None:
    if step is None:
        ok = [ret >= thr and nf <= max_fail for _, _, ret, nf in rows]
        return next(((rows[i][0], rows[i][1]) for i in range(len(rows) - k + 1) if all(ok[i : i + k])), None)
    ok_by_it = {it: (ret >= thr and nf <= max_fail) for it, _, ret, nf in rows}
    return next(
        ((it, m) for it, m, _, _ in rows if it % step == 0 and all(ok_by_it.get(it + j * step, False) for j in range(k))),
        None,
    )


def format_hit(t: tuple[int, float] | None) -> str:
    return "   --   " if t is None else f"{t[1]:5.2f} min (it {t[0]})"


def summarize_runs(
    runs: list[str],
    *,
    file_name: str | None = None,
    thr: float = 0.82,
    ks: tuple[int, ...] = (3, 6),
    max_fail: float = 0.0,
    step_override: int | None = None,
) -> tuple[list[str], dict]:
    res: dict[str | int, list[tuple[int, float] | None]] = {"first": []} | {k: [] for k in ks}
    lines = []
    for run in runs:
        rows, step = read_run(run, file_name=file_name, step_override=step_override)
        f = first_hit(rows, thr)
        st = {k: stable_hit(rows, step, thr, k, max_fail=max_fail) for k in ks}
        res["first"].append(f)
        for k in ks:
            res[k].append(st[k])
        lines.append(f"{run}: first >= {thr:g} {format_hit(f)} | " + " | ".join(f"stable {k} {format_hit(st[k])}" for k in ks))
    if len(runs) > 1:
        for key, vals in res.items():
            got = [v[1] for v in vals if v is not None]
            name = f"first >= {thr:g}" if key == "first" else f"stable {key}"
            mean = f"{statistics.mean(got):.2f} min" if len(got) == len(vals) else f"not reached in {len(vals) - len(got)} run(s)"
            lines.append(f"mean {name}: {mean}")
    return lines, res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories or eval CSV files")
    ap.add_argument("--file", type=str, default=None, help="eval CSV filename inside each run directory (default: auto-detect)")
    ap.add_argument("--thr", type=float, default=0.82, help="normalized return threshold")
    ap.add_argument("--k", type=int, nargs="+", default=[3, 6], help="consecutive checkpoint counts for stable target")
    ap.add_argument("--max_fail", type=float, default=0.0, help="maximum allowed failed clips for stable target")
    ap.add_argument("--step", type=int, default=None, help="override checkpoint grid spacing (default: args.json['ckpt_every'])")
    args = ap.parse_args()

    lines, _ = summarize_runs(
        args.runs,
        file_name=args.file,
        thr=args.thr,
        ks=tuple(args.k),
        max_fail=args.max_fail,
        step_override=args.step,
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
