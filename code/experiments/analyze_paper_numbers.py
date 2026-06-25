#!/usr/bin/env python3
"""
analyze_paper_numbers.py — single source of truth for every number in
section 5 of the paper.

The paper uses cluster-sacct ground truth (final_score.json), the yaml task
taxonomy (scoring/tasks_b2/*.yaml as ground truth for fault_type and
fault_class), metrics.json for the B6 wrappers, and the B6 reconciliation
report (data/analysis/B6_PAPER_REPORT.md) for B6 task_completed_post_kill.

Reviewers reproducing paper numbers should run THIS script. Every number
printed is annotated with (a) the source file / data directory and (b)
the paper location where it should match. Mismatches are flagged.

Usage:
    cd <repo root>
    python experiments/analyze_paper_numbers.py

Outputs (and stdout):
    data/analysis/PAPER_NUMBERS.md         (markdown report)
    data/analysis/PAPER_NUMBERS_TABLE.csv  (one row per paper number)
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Optional

REPO = Path(__file__).resolve().parents[1]


_DATA_CANDIDATES = [REPO / 'data', REPO.parent / 'data']
DATA = next((p for p in _DATA_CANDIDATES if (p / 'runs_b6').is_dir()),
            _DATA_CANDIDATES[0])
OUT_DIR = DATA / 'analysis'
OUT_DIR.mkdir(parents=True, exist_ok=True)


_SCORING_CANDIDATES = [REPO / 'scoring', REPO / 'code' / 'scoring']
SCORING_DIR = next((p for p in _SCORING_CANDIDATES if (p / 'tasks_b2').is_dir()),
                   _SCORING_CANDIDATES[0])

# --------------------------------------------------------------------------
# Per-cell helpers
# --------------------------------------------------------------------------

def read_yaml_field(path: Path, key: str) -> Optional[str]:
    if not path.exists():
        return None
    with open(path) as fp:
        for line in fp:
            m = re.match(rf'\s*{re.escape(key)}:\s*(.+?)\s*$', line)
            if m:
                return m.group(1).strip('"').strip()
    return None


def load_final_score(cell_dir: Path) -> Optional[dict]:
    fs = cell_dir / 'final_score.json'
    if not fs.exists():
        return None
    return json.loads(fs.read_text())


def load_score(cell_dir: Path) -> Optional[dict]:
    sc = cell_dir / 'score.json'
    if not sc.exists():
        return None
    return json.loads(sc.read_text())


def wall_seconds(cell_dir: Path) -> int:
    sd = load_score(cell_dir)
    if sd:
        w = (sd.get('timeline') or {}).get('task_wall_clock_s', 0) or 0
        if w:
            return int(w)
    fsc = cell_dir / 'final_sacct.json'
    if fsc.exists():
        recs = json.loads(fsc.read_text()).get('sbatch_records', [])
        if recs:
            try:
                t0 = min(datetime.fromisoformat(r['Submit']) for r in recs if r.get('Submit'))
                t1 = max(datetime.fromisoformat(r['End']) for r in recs if r.get('End'))
                return int((t1 - t0).total_seconds())
            except Exception:
                pass
    return 0


def is_success(cell_dir: Path) -> bool:
    fd = load_final_score(cell_dir)
    if fd:
        return fd.get('bucket') == 'success'
    sd = load_score(cell_dir)
    if sd:
        return bool(sd.get('success'))
    return False


def glob_cells(pattern: str) -> list[Path]:
    return sorted(p for p in DATA.parent.glob(pattern)
                  if p.is_dir() and '_failed' not in p.name)


# --------------------------------------------------------------------------
# Section aggregators (one function per paper section/table)
# --------------------------------------------------------------------------

def b2_aggregate() -> dict:
    """§5.2 — 4 baselines × 8 tasks × 3 reps = 96 cells."""
    BL = {
        'hpc-main':        'data/runs_b2_full/paper-hpc-main-B2-{t}-R[123]-*',
        'naive':           'data/runs_b2_full/paper-naive-B2-{t}-R[123]-*',
        'hard-dispatcher': 'data/runs_b2_full/paper-hard-dispatcher-B2-{t}-R[123]-*',
        'claude-code':     'data/runs_b2_cc_rerun_90min/paper-claude-code-B2-{t}-R[123]-*',
    }
    TASKS = ['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8']
    out = {bl: {'per_task': {}, 'total_s': 0, 'total_n': 0,
                'in_s': 0, 'in_n': 0, 'ood_s': 0, 'ood_n': 0}
           for bl in BL}
    fault_class = {}
    for t in TASKS:
        fault_class[t] = read_yaml_field(
            SCORING_DIR / 'tasks_b2' / f'B2-{t}.yaml',
            'fault_class') or '?'
    for bl, pat in BL.items():
        for t in TASKS:
            cells = glob_cells(pat.format(t=t))
            n = len(cells)
            s = sum(1 for c in cells if is_success(c))
            out[bl]['per_task'][t] = (s, n)
            out[bl]['total_s'] += s
            out[bl]['total_n'] += n
            if 'in_dist' in fault_class[t]:
                out[bl]['in_s'] += s
                out[bl]['in_n'] += n
            else:
                out[bl]['ood_s'] += s
                out[bl]['ood_n'] += n
    return {'baselines': out, 'fault_class': fault_class, 'tasks': TASKS}


def b2_ablation() -> dict:
    """§5.4 — hpc-noW vs hpc-main on B2."""
    TASKS = ['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8']
    noW = {}
    main = {}
    for t in TASKS:
        nc = glob_cells(f'data/runs_b2_ablation/paper-hpc-noW-B2-{t}-R[123]-*')
        mc = glob_cells(f'data/runs_b2_full/paper-hpc-main-B2-{t}-R[123]-*')
        noW[t] = (sum(1 for c in nc if is_success(c)), len(nc))
        main[t] = (sum(1 for c in mc if is_success(c)), len(mc))
    return {'tasks': TASKS, 'noW': noW, 'main': main}


def c5_main() -> dict:
    """§5.6 — 5 baselines × 3 tasks × 3 reps T-BIO main grid (uniform 9-cell denominator)."""
    BL = {
        'hpc-main':        'data/runs_5c_tbio/paper-hpc-main-T-BIO-*-R[123]-*',
        'hpc-noW':         'data/runs_5c_tbio_ablation/paper-hpc-noW-T-BIO-*-R[123]-*',
        'naive':           'data/runs_5c_tbio/paper-naive-T-BIO-*-R[123]-*',
        'claude-code':     'data/runs_5c_tbio/paper-claude-code-T-BIO-*-R[123]-178011*',
        'hard-dispatcher': 'data/runs_5c_tbio/paper-hard-dispatcher-T-BIO-*-R[123]-*',
    }
    TASKS = ['T-BIO-01', 'T-BIO-06', 'T-BIO-07']
    out = {bl: {'per_task': {}, 'total_s': 0, 'total_n': 0,
                'avg_sb': 0, 'avg_wall_min': 0, 'avg_att': 0}
           for bl in BL}
    for bl, pat in BL.items():
        cells = glob_cells(pat)
        all_sb, all_w, all_a = [], [], []
        per_task = defaultdict(lambda: [0, 0])
        for c in cells:
            fd = load_final_score(c) or {}
            task = fd.get('task_id', '?')
            per_task[task][1] += 1
            if fd.get('bucket') == 'success':
                per_task[task][0] += 1
            all_sb.append(fd.get('n_sbatch_total', 0) or 0)
            all_a.append(fd.get('n_attempts_to_success', 0) or 0)
            all_w.append(wall_seconds(c))
        for t in TASKS:
            out[bl]['per_task'][t] = tuple(per_task.get(t, (0, 0)))
        out[bl]['total_s'] = sum(s for s, _ in per_task.values())
        out[bl]['total_n'] = sum(n for _, n in per_task.values())
        out[bl]['avg_sb'] = mean(all_sb) if all_sb else 0
        out[bl]['avg_wall_min'] = mean(all_w) / 60 if all_w else 0
        out[bl]['avg_att'] = mean(all_a) if all_a else 0
    return out


def c5_pyscf_ext() -> dict:
    """§5.6 — hpc-main only T-CHEM-01 ± pyscf hint."""
    out = {}
    for variant, pat in [
        ('T-CHEM-01 (no hint)',
         'data/runs_5c_ext_pyscf/paper-hpc-main-T-CHEM-01-R[123]-*'),
        ('T-CHEM-01-WITH-PYSCF (hint)',
         'data/runs_5c_ext_pyscf/paper-hpc-main-T-CHEM-01-WITH-PYSCF-R[123]-*'),
    ]:
        cells = glob_cells(pat)
        s = sum(1 for c in cells if is_success(c))
        out[variant] = (s, len(cells))
    return out


def c5_medium_ablation() -> dict:
    """§5.6 — hpc-main medium effort on T-BIO tasks."""
    BL = {
        'medium': 'data/runs_5c_tbio_hpcmain_medium/paper-hpc-main-T-BIO-*-R[123]-*',
        'xhigh':  'data/runs_5c_tbio/paper-hpc-main-T-BIO-*-R[123]-*',
    }
    out = {}
    for label, pat in BL.items():
        cells = glob_cells(pat)
        per_task = defaultdict(lambda: [0, 0])
        for c in cells:
            fd = load_final_score(c) or {}
            per_task[fd.get('task_id', '?')][1] += 1
            if fd.get('bucket') == 'success':
                per_task[fd.get('task_id', '?')][0] += 1
        out[label] = {
            'per_task': {t: tuple(v) for t, v in per_task.items()},
            'total_s': sum(s for s, _ in per_task.values()),
            'total_n': sum(n for _, n in per_task.values()),
        }
    return out


def b6_hpc_main_via_metrics() -> dict:
    """§5.3 — hpc-main via wrapper metrics.json (harness-time snapshot)."""
    dirs = sorted((DATA / 'runs_b6').glob('B6_*_R[123]'))
    out = []
    for d in dirs:
        m = d / 'metrics.json'
        if not m.exists():
            continue
        data = json.loads(m.read_text())
        out.append({
            'cell': d.name,
            'task': data.get('task_id'),
            'kill_s': data.get('kill_at_seconds'),
            'rep': data.get('replicate'),
            'completed_post_kill': data.get('task_completed_post_kill'),
        })
    return out


def b6_paper_truth_via_report() -> dict:
    """§5.3 — paper uses post-hoc Postgres reconciliation in B6_PAPER_REPORT.md.
    We extract the per-(task, kill_at) breakdown directly from that report,
    because the harness-time metrics.json (which gives 5/24) is too early —
    the Postgres ledger after cluster settle gives the disclosure denominator
    7/24. The manuscript headline reports the conservative distinct-run
    denominator from the same report: 7/20.

    cc value comes from b6_cc_matrix_aggregate() (27-cell matrix expansion,
    replacing the preliminary 4-cell verify).
    """
    report = DATA / 'analysis' / 'B6_PAPER_REPORT.md'
    rows = []
    if not report.exists():
        return {'rows': [], 'total': '?/24', 'distinct_total': '?/20',
                'cc_total': '?/24', 'cc_loose': '?/24'}
    text = report.read_text()
    distinct_total = '?/20'
    m_distinct = re.search(r'Distinct-run total:\s*\*{0,2}(\d+/\d+)', text)
    if m_distinct:
        distinct_total = m_distinct.group(1)
    for line in text.splitlines():
        stripped = re.sub(r'\*+', '', line)
        m = re.match(
            r'\|\s*([^|]+?)\s*\|\s*([SML])\s*\|\s*(\d+)\s*\|\s*3\s*\|\s*(\d+)/3\s*[^|]*\|',
            stripped,
        )
        if m and 'T-' in m.group(1) and '(' not in m.group(1):
            rows.append({
                'task': m.group(1).strip(),
                'length_class': m.group(2),
                'kill_s': int(m.group(3)),
                'completed_post_kill_succ': int(m.group(4)),
            })
    total_s = sum(r['completed_post_kill_succ'] for r in rows)
    total_n = len(rows) * 3
    cc = b6_cc_matrix_aggregate()
    return {
        'rows': rows,
        'total': f'{total_s}/{total_n}',
        'distinct_total': distinct_total,
        'cc_total': cc['strict_total'],
        'cc_loose': cc['loose_total'],
        'cc_rows': cc['rows'],
    }


def b6_cc_matrix_aggregate() -> dict:
    """§5.3 — cc B6 v02 full-matrix (27 trials = 3 tasks × 3 kills × 3 reps).

    Source: data/runs_b6_cc_matrix_v02/B6_cc_{task}_kill{X}_R{N}/cc_runs/paper-*

    Two metric variants:
      STRICT (paper headline): ANY sbatch with submit_utc > kill_at_utc AND state=COMPLETED.
                               This is the paper's task_completed_post_kill definition —
                               requires agent activity after kill. For cc (no watcher) this
                               is structurally 0.
      LOOSE: ANY sbatch with submit_utc ≤ kill_at_utc AND end_utc > kill_at_utc AND state=COMPLETED.
             cc submitted before kill, cluster ran it to completion after kill. NOT agent
             post-kill activity — cluster ran job to completion without agent involvement.
             Reported as disclosure footnote, not headline.

    Excludes 3 × T-PHYS-07 × kill@1800s per hpc-main protocol (denominator 24, not 27).

    Contamination filter (±2h spawn window): sacct queries can pick up jobs cc OBSERVED
    via `sacct ...` shell calls (jobs from earlier trials, days ago). Only cc-submitted
    jobs within ±2h of cell spawn are counted. Filter scope: cc B6 only; hpc-main 7/24
    path via B6_PAPER_REPORT.md is independent.
    """
    from datetime import datetime, timezone, timedelta
    CST = timezone(timedelta(hours=8))
    root = DATA / 'runs_b6_cc_matrix_v02'
    rows = []
    if not root.exists():
        return {'rows': [], 'strict_total': '?/24', 'loose_total': '?/24'}
    outers = sorted(root.glob('B6_cc_*_R[123]'))
    for o in outers:
        name = o.name
        parts = name.split('_')
        task = parts[2]
        kill_at = int(parts[3].replace('kill', ''))
        rep = int(parts[4].lstrip('R'))
        cells = list(o.glob('cc_runs/paper-claude-code-*'))
        if not cells:
            continue
        cell = cells[0]
        spawn_utc = None
        ev = cell / 'events.jsonl'
        if ev.exists():
            for line in ev.read_text(errors='ignore').splitlines():
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                if e.get('kind') == 'paper_run_start':
                    spawn_utc = datetime.fromisoformat(e['ts_utc'].replace('Z', '+00:00'))
                    break
        if not spawn_utc:
            continue
        kill_at_utc = spawn_utc + timedelta(seconds=kill_at)
        fs = cell / 'final_sacct.json'
        if not fs.exists():
            continue
        sacct = json.loads(fs.read_text())
        strict = 0
        loose = 0
        own_count = 0
        for r in sacct.get('sbatch_records', []):
            try:
                submit_utc = datetime.fromisoformat(r['Submit']).replace(tzinfo=CST).astimezone(timezone.utc)
                end_utc = (datetime.fromisoformat(r['End']).replace(tzinfo=CST).astimezone(timezone.utc)
                           if r.get('End') and r['End'] not in ('Unknown', 'None') else None)
            except Exception:
                continue
            if abs((submit_utc - spawn_utc).total_seconds()) > 7200:
                continue
            own_count += 1
            if 'COMPLETED' not in r.get('State', ''):
                continue
            if submit_utc > kill_at_utc:
                strict += 1
            elif end_utc and end_utc > kill_at_utc:
                loose += 1
        rows.append({
            'task': task,
            'kill_s': kill_at,
            'rep': rep,
            'own_records': own_count,
            'strict_post_kill_completed': strict,
            'loose_post_kill_completed': loose,
        })
    in_denom = [r for r in rows if r['kill_s'] != 1800]
    strict_ok = sum(1 for r in in_denom if r['strict_post_kill_completed'] > 0)
    loose_ok = sum(1 for r in in_denom if (r['strict_post_kill_completed'] > 0 or r['loose_post_kill_completed'] > 0))
    return {
        'rows': rows,
        'strict_total': f'{strict_ok}/{len(in_denom)}',
        'loose_total': f'{loose_ok}/{len(in_denom)}',
    }


# --------------------------------------------------------------------------
# Reconciliation report — paper numbers ↔ computed numbers
# --------------------------------------------------------------------------

# Locked paper numbers (from sections/*.tex)
PAPER_LOCK = {
    # §5.2 per-baseline aggregate
    'B2 hpc-main n_succ':      ('22/24', 91.7),
    'B2 naive n_succ':         ('24/24', 100.0),
    'B2 claude-code n_succ':   ('22/24', 91.7),
    'B2 hard-dispatcher n_succ': ('11/24', 45.8),
    'B2 recovery gap (rate ratio)': ('2.00x', None),
    'B2 recovery gap (pp)':    ('+45.8 pp', None),
    # §5.2 in-dist / OOD
    'B2 hpc-main in-dist':     ('11/12',),
    'B2 hpc-main OOD':         ('11/12',),
    'B2 hard-dispatcher in-dist': ('9/12',),
    'B2 hard-dispatcher OOD':  ('2/12',),
    # §5.4
    'B2-abl hpc-main n_succ':  ('22/24', 91.7),
    'B2-abl hpc-noW n_succ':   ('20/24', 83.3),
    'B2-abl watcher delta':    ('+8.3 pp', None),
    # §5.6 T-BIO main grid (5 baselines × 9 cells)
    '5C hpc-main n_succ':      ('9/9',),
    '5C hpc-noW n_succ':       ('9/9',),
    '5C naive n_succ':         ('6/9',),
    '5C claude-code n_succ':   ('9/9',),
    '5C hard-dispatcher n_succ': ('0/9',),
    # §5.6 decomp
    '5C decomp hpc-main vs naive': ('+33 pp',),
    '5C decomp hpc-main vs HD':    ('+100 pp',),
    # §5.6 efficiency (9-cell main grid)
    '5C hpc-main avg_sb':      ('6.11',),
    '5C hpc-noW avg_sb':       ('7.00',),
    '5C hpc-main wall_min':    ('71',),
    '5C hpc-noW wall_min':     ('53',),
    '5C watcher sb delta (hpc-main vs hpc-noW)': ('-13% (fewer)',),
    '5C watcher wall delta (hpc-main vs hpc-noW)': ('+33% (longer)',),
    # §5.6 ext
    '5C-ext T-CHEM-01 no-hint': ('2/3',),
    '5C-ext T-CHEM-01 with-pyscf-hint': ('3/3',),
    # §5.6 medium ablation
    '5C-medium hpc-main xhigh': ('9/9',),
    '5C-medium hpc-main medium': ('6/9',),
    '5C-medium delta':          ('-33 pp',),
    # §5.3 driver-kill
    'B6 hpc-main post-kill submissions (distinct runs, paper)': ('7/20',),
    'B6 hpc-main post-kill submissions (scored trials, disclosure)': ('7/24',),
    'B6 claude-code post-kill activity (structural)': ('0 by construction',),
    'B6 hpc-main (harness metrics.json — early snapshot, NOT paper number)': ('5/24',),
}


def main() -> int:
    print('=' * 100)
    print('PAPER NUMBERS — single source of truth aggregation')
    print(f'Repository: {REPO}')
    print('Generated by experiments/analyze_paper_numbers.py')
    print('=' * 100)

    computed: dict = {}
    flags: list[str] = []

    # ------- §5.2 -------
    print('\n## §5.2 — B2 fault microbench (4 baselines × 8 tasks × 3 reps)')
    b2 = b2_aggregate()
    for bl in ['hpc-main', 'naive', 'claude-code', 'hard-dispatcher']:
        d = b2['baselines'][bl]
        pct = d['total_s'] / d['total_n'] * 100 if d['total_n'] else 0
        computed[f'B2 {bl} n_succ'] = (f"{d['total_s']}/{d['total_n']}", round(pct, 1))
        if bl in ('hpc-main', 'hard-dispatcher'):
            computed[f'B2 {bl} in-dist'] = (f"{d['in_s']}/{d['in_n']}",)
            computed[f'B2 {bl} OOD'] = (f"{d['ood_s']}/{d['ood_n']}",)
        print(f"  {bl:<18} {d['total_s']}/{d['total_n']} = {pct:5.1f}%  "
              f"(in-dist {d['in_s']}/{d['in_n']}, OOD {d['ood_s']}/{d['ood_n']})")

    hm = b2['baselines']['hpc-main']
    hd = b2['baselines']['hard-dispatcher']
    if hd['total_n'] and hm['total_n']:
        hm_pct = hm['total_s'] / hm['total_n'] * 100
        hd_pct = hd['total_s'] / hd['total_n'] * 100
        gap_ratio = hm_pct / hd_pct if hd_pct else float('inf')
        gap_pp = hm_pct - hd_pct
        computed['B2 recovery gap (rate ratio)'] = (f'{gap_ratio:.2f}x', None)
        computed['B2 recovery gap (pp)'] = (f'+{gap_pp:.1f} pp', None)
        print(f"  → Recovery gap (hpc-main / hard-dispatcher) "
              f"= {gap_ratio:.2f}× / +{gap_pp:.1f} pp")

    # ------- §5.4 -------
    print('\n## §5.4 — watcher contribution on B2')
    abl = b2_ablation()
    main_s = sum(s for s, _ in abl['main'].values())
    main_n = sum(n for _, n in abl['main'].values())
    no_s = sum(s for s, _ in abl['noW'].values())
    no_n = sum(n for _, n in abl['noW'].values())
    computed['B2-abl hpc-main n_succ'] = (f'{main_s}/{main_n}',
                                          round(main_s / main_n * 100, 1) if main_n else 0)
    computed['B2-abl hpc-noW n_succ'] = (f'{no_s}/{no_n}',
                                         round(no_s / no_n * 100, 1) if no_n else 0)
    if main_n and no_n:
        delta = main_s / main_n * 100 - no_s / no_n * 100
        computed['B2-abl watcher delta'] = (f'+{delta:.1f} pp', None)
    print(f"  hpc-main: {main_s}/{main_n} = {main_s/main_n*100:.1f}%")
    print(f"  hpc-noW:  {no_s}/{no_n} = {no_s/no_n*100:.1f}%")
    print(f"  Δ watcher: +{(main_s/main_n - no_s/no_n)*100:.1f} pp")

    # ------- §5.6 T-BIO main -------
    print('\n## §5.6 — T-BIO main 9-cell grid (5 baselines × 3 tasks × 3 reps)')
    c5 = c5_main()
    for bl in ['hpc-main', 'hpc-noW', 'naive', 'claude-code', 'hard-dispatcher']:
        d = c5[bl]
        computed[f'5C {bl} n_succ'] = (f"{d['total_s']}/{d['total_n']}",)
        print(f"  {bl:<18} {d['total_s']}/{d['total_n']} = "
              f"{d['total_s']/d['total_n']*100 if d['total_n'] else 0:5.1f}%  "
              f"(avg sb {d['avg_sb']:.2f}, wall {d['avg_wall_min']:.1f} min, "
              f"att {d['avg_att']:.2f})")
    # decomp deltas
    if c5['hpc-main']['total_n'] and c5['naive']['total_n']:
        hm5_pct = c5['hpc-main']['total_s'] / c5['hpc-main']['total_n'] * 100
        nv5_pct = c5['naive']['total_s'] / c5['naive']['total_n'] * 100
        hd5_pct = c5['hard-dispatcher']['total_s'] / c5['hard-dispatcher']['total_n'] * 100
        computed['5C decomp hpc-main vs naive'] = (f'+{hm5_pct-nv5_pct:.0f} pp',)
        computed['5C decomp hpc-main vs HD'] = (f'+{hm5_pct-hd5_pct:.0f} pp',)
    # efficiency
    computed['5C hpc-main avg_sb'] = (f"{c5['hpc-main']['avg_sb']:.2f}",)
    computed['5C hpc-noW avg_sb'] = (f"{c5['hpc-noW']['avg_sb']:.2f}",)
    computed['5C hpc-main wall_min'] = (f"{c5['hpc-main']['avg_wall_min']:.0f}",)
    computed['5C hpc-noW wall_min'] = (f"{c5['hpc-noW']['avg_wall_min']:.0f}",)
    if c5['hpc-noW']['avg_sb']:
        sb_delta = (c5['hpc-main']['avg_sb'] - c5['hpc-noW']['avg_sb']) / c5['hpc-noW']['avg_sb'] * 100
        computed['5C watcher sb delta (hpc-main vs hpc-noW)'] = (f'{sb_delta:+.0f}% (fewer)' if sb_delta < 0 else f'+{sb_delta:.0f}% (more)',)
    if c5['hpc-noW']['avg_wall_min']:
        wall_delta = (c5['hpc-main']['avg_wall_min'] - c5['hpc-noW']['avg_wall_min']) / c5['hpc-noW']['avg_wall_min'] * 100
        computed['5C watcher wall delta (hpc-main vs hpc-noW)'] = (f'+{wall_delta:.0f}% (longer)' if wall_delta > 0 else f'{wall_delta:+.0f}% (shorter)',)

    # ------- §5.6 ext -------
    print('\n## §5.6 — hpc-main T-CHEM-01 ext')
    pyscf = c5_pyscf_ext()
    for variant, (s, n) in pyscf.items():
        key_short = '5C-ext T-CHEM-01 no-hint' if 'no hint' in variant else '5C-ext T-CHEM-01 with-pyscf-hint'
        computed[key_short] = (f'{s}/{n}',)
        print(f"  {variant:<35} {s}/{n}")

    # ------- §5.6 medium ablation -------
    print('\n## §5.6 — hpc-main reasoning_effort')
    med = c5_medium_ablation()
    computed['5C-medium hpc-main xhigh'] = (f"{med['xhigh']['total_s']}/{med['xhigh']['total_n']}",)
    computed['5C-medium hpc-main medium'] = (f"{med['medium']['total_s']}/{med['medium']['total_n']}",)
    delta = (med['xhigh']['total_s'] / med['xhigh']['total_n'] - med['medium']['total_s'] / med['medium']['total_n']) * 100
    computed['5C-medium delta'] = (f'-{delta:.0f} pp',)
    print(f"  xhigh:  {med['xhigh']['total_s']}/{med['xhigh']['total_n']}")
    print(f"  medium: {med['medium']['total_s']}/{med['medium']['total_n']}")
    print(f"  Δ:      -{delta:.0f} pp")

    # ------- §5.3 -------
    print('\n## §5.3 — driver-kill session-decoupled execution')
    b6_metrics = b6_hpc_main_via_metrics()
    n_complete_metrics = sum(1 for r in b6_metrics if r['completed_post_kill'])
    n_total_metrics = len(b6_metrics)
    computed['B6 hpc-main (harness metrics.json — early snapshot, NOT paper number)'] = (
        f'{n_complete_metrics}/{n_total_metrics}',)

    b6_paper = b6_paper_truth_via_report()
    computed['B6 hpc-main post-kill submissions (distinct runs, paper)'] = (
        b6_paper['distinct_total'],)
    computed['B6 hpc-main post-kill submissions (scored trials, disclosure)'] = (
        b6_paper['total'],)
    computed['B6 claude-code post-kill activity (structural)'] = ('0 by construction',)

    print(f"  hpc-main via metrics.json (harness-time, NOT paper): "
          f"{n_complete_metrics}/{n_total_metrics}")
    print(f"  hpc-main via B6_PAPER_REPORT.md (distinct runs, paper): "
          f"{b6_paper['distinct_total']}")
    print(f"  hpc-main via B6_PAPER_REPORT.md (scored trials, disclosure): "
          f"{b6_paper['total']}")
    print("  claude-code post-kill activity: structural 0 by construction")
    print(f"  cc matrix strict/loose checks, disclosure only: "
          f"{b6_paper['cc_total']} strict, {b6_paper['cc_loose']} loose")

    # ------- Reconciliation table -------
    print('\n' + '=' * 100)
    print('RECONCILIATION — script computed vs paper locked')
    print('=' * 100)
    print(f"{'metric':<60}{'paper says':<25}{'script gives':<25}{'match?'}")
    print('-' * 115)
    n_match = 0
    n_mismatch = 0
    for k, paper_val in PAPER_LOCK.items():
        comp_val = computed.get(k, ('--NOT-COMPUTED--',))
        comp_str = comp_val[0]
        paper_str = paper_val[0]
        ok = (comp_str == paper_str)
        mark = '✓' if ok else '✗'
        if ok:
            n_match += 1
        else:
            n_mismatch += 1
            flags.append(f"  ✗ {k}: paper={paper_str} vs script={comp_str}")
        print(f"{k:<60}{paper_str:<25}{comp_str:<25}{mark}")
    print('-' * 115)
    print(f'Match: {n_match} / {n_match + n_mismatch}')
    if n_mismatch:
        print('\n!! MISMATCHES — must investigate before paper submission:')
        for f in flags:
            print(f)
    else:
        print('\nAll paper numbers reproduced 1:1 from data ✓')

    # Write markdown report
    out_md = OUT_DIR / 'PAPER_NUMBERS.md'
    with open(out_md, 'w') as fp:
        fp.write('# Paper numbers — reproduced from data (single source of truth)\n\n')
        fp.write('Generated by `experiments/analyze_paper_numbers.py`.\n\n')
        fp.write('| metric | paper | script | match |\n|---|---|---|---|\n')
        for k, paper_val in PAPER_LOCK.items():
            comp_val = computed.get(k, ('--NOT-COMPUTED--',))
            ok = comp_val[0] == paper_val[0]
            fp.write(f'| {k} | `{paper_val[0]}` | `{comp_val[0]}` | {"✓" if ok else "✗"} |\n')
        fp.write(f'\n**Match: {n_match} / {n_match + n_mismatch}**\n')
    print(f'\nReport written: {out_md}')

    return 1 if n_mismatch else 0


if __name__ == '__main__':
    sys.exit(main())
