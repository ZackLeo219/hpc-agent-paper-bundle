"""aggregate_stats — bootstrap CI + Wilcoxon paired test for paper §6."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger("scoring.aggregate_stats")
if not log.handlers:
    log.setLevel(logging.INFO)
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s"))
    log.addHandler(h)


def _import_np_scipy():
    try:
        import numpy as np
    except ImportError as e:
        log.error("numpy unavailable: %s", e)
        raise
    try:
        from scipy import stats
        return np, stats
    except ImportError as e:
        log.warning("scipy unavailable (%s); Wilcoxon test skipped (CI bootstrap still runs)", e)
        return np, None


def load_task_to_pattern(tasks_dir: Path) -> dict[str, str]:
    out = {}
    for p in sorted(tasks_dir.glob("T-*.yaml")):
        try:
            d = yaml.safe_load(p.read_text(encoding="utf-8"))
            tid = d.get("task_id") or p.stem
            hp = (d.get("hpc_pattern") or {}).get("primary") or "unknown"
            out[tid] = hp
        except Exception:
            pass
    return out


def load_task_to_fault(tasks_dir: Path) -> dict[str, str]:
    """Map task_id to fault_type ('' means no fault)."""
    out = {}
    for p in sorted(tasks_dir.glob("T-*.yaml")):
        try:
            d = yaml.safe_load(p.read_text(encoding="utf-8"))
            tid = d.get("task_id") or p.stem
            fa = d.get("fault_axis") or {}
            ft = fa.get("fault_type") or d.get("fault_type") or ""
            out[tid] = ft
        except Exception:
            pass
    return out


def bootstrap_ci(values: list[float], n_resample: int = 1000,
                 ci_level: float = 0.95, seed: int = 20260522) -> dict[str, float]:
    """Percentile bootstrap mean CI."""
    np, _ = _import_np_scipy()
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0,
                "n": 0, "n_resample": n_resample, "ci_level": ci_level,
                "note": "no data"}
    mean = float(np.mean(values))
    if n < 2:
        return {"mean": mean, "ci_lo": mean, "ci_hi": mean,
                "n": n, "n_resample": n_resample, "ci_level": ci_level,
                "note": f"n={n} < 2; CI degenerate"}
    rng = np.random.default_rng(seed)
    boot_means = []
    arr = np.asarray(values, dtype=float)
    for _ in range(n_resample):
        sample = rng.choice(arr, size=n, replace=True)
        boot_means.append(float(np.mean(sample)))
    boot_means = np.asarray(boot_means)
    alpha = 1 - ci_level
    lo = float(np.percentile(boot_means, 100 * alpha / 2))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return {
        "mean": round(mean, 3),
        "ci_lo": round(lo, 3),
        "ci_hi": round(hi, 3),
        "n": n,
        "n_resample": n_resample,
        "ci_level": ci_level,
        "note": "" if n >= 5 else f"small sample n={n}; CI may be wide",
    }


def wilcoxon_paired(diffs: list[float]) -> dict[str, Any]:
    """Wilcoxon signed-rank on paired diffs (a - b). Return statistic / p_value / n_pairs."""
    _, stats = _import_np_scipy()
    if stats is None:
        return {"n_pairs": len(diffs), "skipped": "scipy not available"}
    nonzero = [d for d in diffs if d != 0]
    if len(nonzero) < 5:
        return {"n_pairs": len(diffs), "skipped": f"n_nonzero={len(nonzero)} < 5"}
    try:
        res = stats.wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided")
        return {
            "n_pairs": len(diffs),
            "n_nonzero": len(nonzero),
            "statistic": float(res.statistic),
            "p_value": float(res.pvalue),
            "median_diff": float(sum(diffs) / max(1, len(diffs))),
        }
    except Exception as e:
        return {"n_pairs": len(diffs), "error": str(e)}


def load_scores(scores_csv: Path) -> list[dict]:
    rows = []
    with scores_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def aggregate_baseline_pattern_ci(rows: list[dict], task_to_pat: dict[str, str],
                                   baselines: list[str], n_bootstrap: int,
                                   ) -> list[dict]:
    bucket: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        b = r.get("baseline", "")
        if b not in baselines:
            continue
        tid = r.get("task_id", "")
        pat = task_to_pat.get(tid, "unknown")
        try:
            v = float(r.get("score_total", "") or 0)
        except ValueError:
            continue
        bucket[(b, pat)].append(v)

    out = []
    for (b, pat), vals in sorted(bucket.items()):
        ci = bootstrap_ci(vals, n_resample=n_bootstrap)
        out.append({"baseline": b, "hpc_pattern": pat, **ci})
    return out


def aggregate_wilcoxon_pairs(rows: list[dict], baselines: list[str]) -> list[dict]:
    """Wilcoxon paired test for each (baseline_a, baseline_b) pair over the per-task replicate means."""
    sub: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        b = r.get("baseline", "")
        if b not in baselines:
            continue
        tid = r.get("task_id", "")
        try:
            v = float(r.get("score_total", "") or 0)
        except ValueError:
            continue
        sub[(b, tid)].append(v)
    mean_b_t: dict[tuple[str, str], float] = {
        k: sum(vs) / len(vs) for k, vs in sub.items()
    }
    all_tasks = sorted({k[1] for k in mean_b_t})

    out = []
    for i, a in enumerate(baselines):
        for b in baselines[i + 1:]:
            diffs = []
            for t in all_tasks:
                va = mean_b_t.get((a, t))
                vb = mean_b_t.get((b, t))
                if va is None or vb is None:
                    continue
                diffs.append(va - vb)
            if not diffs:
                out.append({
                    "baseline_a": a, "baseline_b": b,
                    "n_pairs": 0, "skipped": "no overlapping tasks",
                })
                continue
            wres = wilcoxon_paired(diffs)
            out.append({"baseline_a": a, "baseline_b": b, **wres})

    out = _apply_multitest_correction(out)
    return out


def _apply_multitest_correction(pair_results: list[dict],
                                  alpha: float = 0.05) -> list[dict]:
    """Apply Bonferroni + Benjamini-Hochberg (BH) correction to the Wilcoxon paired test results."""
    indexed = [(i, r) for i, r in enumerate(pair_results)
               if isinstance(r.get("p_value"), (int, float))]
    m = len(indexed)
    if m == 0:
        return pair_results

    for _, r in indexed:
        p = float(r["p_value"])
        p_bonf = min(1.0, p * m)
        r["p_value_bonferroni"] = round(p_bonf, 6)
        r["significant_bonferroni"] = bool(p_bonf < alpha)

    p_values = [float(r["p_value"]) for _, r in indexed]
    p_adj_bh = _bh_adjust(p_values)
    for (idx, r), p_adj in zip(indexed, p_adj_bh):
        r["p_value_bh"] = round(p_adj, 6)
        r["significant_bh"] = bool(p_adj < alpha)

    for _, r in indexed:
        r["multitest_m"] = m
        r["multitest_alpha"] = alpha
    return pair_results


def _bh_adjust(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjusted p-values (Benjamini & Hochberg 1995)."""
    np, stats = _import_np_scipy()
    if stats is not None and hasattr(stats, "false_discovery_control"):
        try:
            arr = np.asarray(p_values, dtype=float)
            adjusted = stats.false_discovery_control(arr, method="bh")
            return [float(x) for x in adjusted]
        except Exception as e:
            log.warning("scipy false_discovery_control failed: %s; falling back to inline implementation", e)

    arr = np.asarray(p_values, dtype=float)
    m = len(arr)
    if m == 0:
        return []
    order = np.argsort(arr)
    sorted_p = arr[order]
    adj_sorted = np.empty(m, dtype=float)
    prev = 1.0
    for k in range(m - 1, -1, -1):
        val = sorted_p[k] * m / (k + 1)
        if val < prev:
            prev = val
        adj_sorted[k] = min(1.0, prev)
    adj = np.empty(m, dtype=float)
    adj[order] = adj_sorted
    return [float(x) for x in adj]


def aggregate_recovery_by_fault(rows: list[dict], task_to_fault: dict[str, str],
                                 baselines: list[str], n_bootstrap: int,
                                 ) -> list[dict]:
    """Per (baseline × fault_type): recovery_matched proportion + 95% CI."""
    bucket: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        b = r.get("baseline", "")
        if b not in baselines:
            continue
        tid = r.get("task_id", "")
        ft = task_to_fault.get(tid, "")
        if not ft:
            continue
        matched_str = (r.get("recovery_matched", "") or "").lower()
        v = 1.0 if matched_str in ("true", "1") else 0.0
        bucket[(b, ft)].append(v)

    out = []
    for (b, ft), vals in sorted(bucket.items()):
        ci = bootstrap_ci(vals, n_resample=n_bootstrap)
        out.append({"baseline": b, "fault_type": ft, **ci,
                    "success_rate": round(ci["mean"], 3)})
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        log.warning("rows empty; wrote 0-byte %s", path)
        return
    keys: list[str] = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    log.info("wrote %s (%d rows, %d cols)", path, len(rows), len(keys))


def main() -> int:
    p = argparse.ArgumentParser(
        description="Bootstrap CI + Wilcoxon paired test"
    )
    p.add_argument("--scores-csv", required=True, type=Path)
    p.add_argument("--tasks-dir", type=Path,
                   default=Path(__file__).resolve().parents[2] / "scoring/tasks")
    p.add_argument("--output-prefix", required=True, type=Path)
    p.add_argument("--baselines", default="hpc-main,hpc-noW,naive,claude-code,hard-dispatcher",
                   help="comma-separated baselines to include")
    p.add_argument("--n-bootstrap", type=int, default=1000)
    args = p.parse_args()

    baselines = [s.strip() for s in args.baselines.split(",") if s.strip()]

    if not args.scores_csv.exists():
        log.error("scores.csv does not exist: %s", args.scores_csv)
        return 1

    task_to_pat = load_task_to_pattern(args.tasks_dir)
    task_to_fault = load_task_to_fault(args.tasks_dir)
    rows = load_scores(args.scores_csv)
    log.info("loaded %d run rows from %s", len(rows), args.scores_csv)
    log.info("baselines: %s", baselines)

    bp_ci = aggregate_baseline_pattern_ci(rows, task_to_pat, baselines, args.n_bootstrap)
    write_csv(bp_ci, args.output_prefix.with_name(args.output_prefix.name + "_baseline_pattern_ci.csv"))

    wpairs = aggregate_wilcoxon_pairs(rows, baselines)
    write_csv(wpairs, args.output_prefix.with_name(args.output_prefix.name + "_wilcoxon_baseline_pairs.csv"))

    rcv = aggregate_recovery_by_fault(rows, task_to_fault, baselines, args.n_bootstrap)
    write_csv(rcv, args.output_prefix.with_name(args.output_prefix.name + "_signal_d_recovery_by_fault.csv"))

    summary = {
        "scores_csv": str(args.scores_csv),
        "tasks_dir": str(args.tasks_dir),
        "n_runs": len(rows),
        "baselines": baselines,
        "n_bootstrap": args.n_bootstrap,
        "ci_level": 0.95,
        "method_bootstrap": "percentile bootstrap (numpy, fixed seed)",
        "method_wilcoxon": "scipy.stats.wilcoxon paired (zero_method='wilcox', two-sided)",
        "outputs": {
            "ci": str(args.output_prefix.with_name(args.output_prefix.name + "_baseline_pattern_ci.csv")),
            "wilcoxon": str(args.output_prefix.with_name(args.output_prefix.name + "_wilcoxon_baseline_pairs.csv")),
            "recovery": str(args.output_prefix.with_name(args.output_prefix.name + "_signal_d_recovery_by_fault.csv")),
        },
        "diss_proof_notes": [
            "bootstrap seed fixed (20260522) for reproducibility",
            "Wilcoxon paired skip if n_nonzero<5 to avoid spurious p-value",
            "small-sample CI (n<5) labeled 'note: small sample n=...; CI may be wide'",
            "Bonferroni + Benjamini-Hochberg adjusted p-values added per pair "
            "columns: p_value_bonferroni, "
            "p_value_bh, significant_bonferroni, significant_bh. "
            "Use scipy.stats.false_discovery_control (BH) when available, "
            "fallback to inline BH implementation. m = # tests with valid p_value.",
        ],
    }
    summary_path = args.output_prefix.with_name(args.output_prefix.name + "_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("wrote summary %s", summary_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
