"""Compare training runs from evaluation CSVs (tools/evaluate.py): time to target return, time to target with <= max_fail
failed clips, return / failed clips at fixed wall-clock budgets, and a two-panel learning curve plot.

Each positional argument may be a run directory (containing ``eval.csv`` or a unique ``eval_*.csv``), a direct CSV path,
or ``label=path``.

Usage:
    python tools/compare.py logs/base_s1 logs/main_s1 --file eval_2000.csv --out results/compare
"""

from __future__ import annotations

import argparse
import csv
import glob
import os

PALETTE = ["#8a8984", "#2a78d6", "#d6562a", "#2aa876", "#8f4fd6", "#d6a12a"]


def resolve_eval_csv(run_or_csv: str, file_name: str | None = None) -> str | None:
    """Resolve a run directory or direct CSV path to an evaluation CSV file path (or None if missing)."""
    if os.path.isfile(run_or_csv):
        return run_or_csv
    if file_name:
        path = os.path.join(run_or_csv, file_name)
        return path if os.path.isfile(path) else None
    default = os.path.join(run_or_csv, "eval.csv")
    if os.path.isfile(default):
        return default
    matches = sorted(glob.glob(os.path.join(run_or_csv, "eval_*.csv")))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(os.path.basename(m) for m in matches)
        raise ValueError(f"{run_or_csv}: multiple eval CSVs found ({names}); pass --file <name>")
    return None


def read_eval(run_or_csv: str, file_name: str | None = None) -> list[tuple[float, float, float, int]]:
    """Read evaluation rows as sorted ``(train_wall_h, norm_return, n_failed, iteration)`` tuples."""
    path = resolve_eval_csv(run_or_csv, file_name)
    if path is None:
        return []
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = [
        (float(r["train_wall_h"]), float(r["norm_return"]), float(r["n_failed"]), int(r["iteration"]))
        for r in rows
    ]
    return sorted(out, key=lambda x: (x[0], x[3]))


def first_reaching(rows: list[tuple[float, float, float, int]], cond, hold: int = 1, field: int = 0):
    """First row's ``field`` (0 = hours, 3 = iteration) from which ``cond(ret, nf)`` holds for ``hold`` consecutive rows."""
    ok = [cond(ret, nf) for _, ret, nf, _ in rows]
    return next((rows[i][field] for i in range(len(rows) - hold + 1) if all(ok[i : i + hold])), None)


def at_budget(rows: list[tuple[float, float, float, int]], hours: float):
    """Last evaluated checkpoint at or before ``hours``."""
    prev = [r for r in rows if r[0] <= hours + 1e-6]
    return prev[-1] if prev else None


def fmt_h(x: float | None) -> str:
    return "–" if x is None else f"{x:.2f} h"


def parse_run_specs(specs: list[str]) -> list[tuple[str, str]]:
    """Parse ``path`` or ``label=path`` arguments into unique ``(label, path)`` pairs."""
    parsed = []
    for s in specs:
        if "=" in s and not os.path.exists(s):
            label, path = s.split("=", 1)
            parsed.append((label, path))
        else:
            p = s.rstrip("/")
            base = os.path.basename(p)
            if base.endswith(".csv") or base == "policy":
                parent = os.path.basename(os.path.dirname(p))
                base = f"{parent}/{base}" if parent else base
            parsed.append((base, p))
    counts: dict[str, int] = {}
    for label, _ in parsed:
        counts[label] = counts.get(label, 0) + 1
    out = []
    for label, path in parsed:
        if counts[label] > 1:
            parent = os.path.basename(os.path.dirname(path.rstrip("/")))
            label = f"{parent}/{label}" if parent else path
        out.append((label, path))
    return out


def format_comparison_table(
    data: dict[str, list[tuple[float, float, float, int]]],
    *,
    target: float = 0.82,
    max_fail: float = 0.0,
    hold: int = 3,
    budgets: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0),
) -> str:
    fail_lbl = "0 fail" if max_fail == 0 else f"≤{max_fail:g} fail"
    budget_hdr = " | ".join(f"@{h:g} h" if i > 0 else f"return / fail @{h:g} h" for i, h in enumerate(budgets))
    lines = [
        f"| run | T→{target:g} (first / held ×{hold}) | T→{target:g} & {fail_lbl} (first / held ×{hold}) "
        f"| iteration at held | best return (h) | {budget_hdr} |",
        "|---" * (5 + len(budgets)) + "|",
    ]
    for name, rows in data.items():
        if not rows:
            lines.append(f"| {name} | no eval csv" + " |" * (4 + len(budgets)))
            continue
        c1 = lambda ret, nf: ret >= target  # noqa: E731
        c2 = lambda ret, nf: ret >= target and nf <= max_fail  # noqa: E731
        t1 = f"{fmt_h(first_reaching(rows, c1))} / {fmt_h(first_reaching(rows, c1, hold))}"
        t2 = f"{fmt_h(first_reaching(rows, c2))} / {fmt_h(first_reaching(rows, c2, hold))}"
        it_held = first_reaching(rows, c2, hold, field=3)
        best = max(rows, key=lambda r: r[1])
        cells = []
        for h in budgets:
            r = at_budget(rows, h)
            cells.append("–" if r is None else f"{r[1]:.3f} / {r[2]:g}")
        lines.append(
            f"| {name} | {t1} | {t2} | {it_held if it_held is not None else '–'} "
            f"| {best[1]:.3f} ({best[0]:.2f}) | " + " | ".join(cells) + " |"
        )
    return "\n".join(lines)


def plot_comparison(
    data: dict[str, list[tuple[float, float, float, int]]],
    out_png: str,
    *,
    target: float = 0.82,
    xlabel: str = "training wall-clock (h)",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, (name, rows) in enumerate(data.items()):
        if not rows:
            continue
        c = PALETTE[i % len(PALETTE)]
        x = [r[0] for r in rows]
        axes[0].plot(x, [r[1] for r in rows], color=c, lw=2, marker="o", ms=3, label=name)
        axes[1].plot(x, [r[2] for r in rows], color=c, lw=2, marker="o", ms=3, label=name)
    axes[0].axhline(target, color="#8a8984", ls="--", lw=1)
    axes[0].set_title("Evaluation normalized return", loc="left", fontsize=10)
    axes[1].set_title("Failed clips", loc="left", fontsize=10)
    for ax in axes:
        ax.set_xlabel(xlabel)
        ax.grid(True, color="#e4e3df")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 1)
    if any(data.values()):
        axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories, eval CSV paths, or label=path pairs")
    ap.add_argument("--file", type=str, default=None, help="eval CSV filename inside run directories (default: auto-detect)")
    ap.add_argument("--target", type=float, default=0.82, help="target normalized return threshold")
    ap.add_argument("--max_fail", type=float, default=0.0, help="maximum allowed failed clips for the failure-free criterion")
    ap.add_argument("--hold", type=int, default=3, help="consecutive checkpoints required for the held criterion")
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0], help="wall-clock budgets in hours")
    ap.add_argument("--out", default="results/compare", help="output prefix (<out>.md and <out>.png)")
    ap.add_argument("--no_plot", action="store_true", help="write markdown table only (skip PNG plot)")
    a = ap.parse_args()

    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    specs = parse_run_specs(a.runs)
    data = {label: read_eval(path, a.file) for label, path in specs}
    table = format_comparison_table(data, target=a.target, max_fail=a.max_fail, hold=a.hold, budgets=tuple(a.budgets))
    print(table)
    with open(a.out + ".md", "w") as fh:
        fh.write(table + "\n")
    wrote = [a.out + ".md"]
    if not a.no_plot:
        plot_comparison(data, a.out + ".png", target=a.target)
        wrote.append(a.out + ".png")
    print("wrote", *wrote)


if __name__ == "__main__":
    main()
