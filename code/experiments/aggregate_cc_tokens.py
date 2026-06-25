"""Walk every paper-claude-code-*/events.jsonl and write the"""
import json, sys
from pathlib import Path
from collections import defaultdict


def aggregate_one(run_dir: Path) -> dict | None:
    """Sum all paper_claude_cli_usage events under one run_dir. Returns"""
    ev_path = run_dir / 'events.jsonl'
    if not ev_path.exists():
        return None
    totals = defaultdict(float)
    n_calls = 0
    for line in ev_path.read_text(encoding='utf-8', errors='replace').splitlines():
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get('kind') != 'paper_claude_cli_usage':
            continue
        n_calls += 1
        totals['input_tokens'] += float(e.get('input_tokens', 0) or 0)
        totals['cache_read'] += float(e.get('cache_read_input_tokens', 0) or 0)
        totals['cache_creation'] += float(e.get('cache_creation_input_tokens', 0) or 0)
        totals['output_tokens'] += float(e.get('output_tokens', 0) or 0)
        totals['cost'] += float(e.get('total_cost_usd', 0) or 0)
    if n_calls == 0:
        return None
    tokens_in = int(totals['input_tokens'] + totals['cache_read'] + totals['cache_creation'])
    tokens_out = int(totals['output_tokens'])
    return {
        'tokens_in_total': tokens_in,
        'tokens_out_total': tokens_out,
        'tokens_total': tokens_in + tokens_out,
        'cache_creation_tokens': int(totals['cache_creation']),
        'cache_read_tokens': int(totals['cache_read']),
        'cache_hit_ratio': (totals['cache_read'] / tokens_in) if tokens_in else 0.0,
        'llm_calls_count': n_calls,
        'pricing_table_id': 'claude-cli-native-usage',
    }


def main():
    roots = [Path(p) for p in sys.argv[1:]] or [
        Path('/home/agent/paper_repo/data/runs_b2_cc_rerun_90min'),
        Path('/home/agent/paper_repo/data/runs_5c_tbio'),
        Path('/home/agent/paper_repo/data/runs_b6_cc_matrix_v02'),
    ]

    total_updated = 0
    total_seen = 0
    grand_tok = 0
    for root in roots:
        if not root.exists():
            continue
        for sp in root.glob('paper-claude-code-*/score.json'):
            total_seen += 1
            try:
                s = json.loads(sp.read_text(encoding='utf-8'))
            except Exception:
                continue
            agg = aggregate_one(sp.parent)
            if not agg:
                continue
            s['llm_economics'] = {**s.get('llm_economics', {}), **agg}
            sp.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding='utf-8')
            total_updated += 1
            grand_tok += agg['tokens_total']
            

    print(f"scanned: {total_seen}  updated: {total_updated}")
    print(f"total claude-code tokens (all roots): {grand_tok:,}")


if __name__ == '__main__':
    main()
