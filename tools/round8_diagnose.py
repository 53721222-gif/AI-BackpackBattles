"""Round 8 diagnostics.

`ceiling` re-evaluates every shortlisted candidate of an existing evaluation
report on fresh 128-fight independent confirmations, so we can measure the
selection headroom (oracle among the shortlist versus the candidate the
pipeline actually picked) without re-running the search.
"""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_DB = _CHARS = None


def _init(experiment):
    global _DB, _CHARS
    from engine.data import load_characters, load_items
    _DB = load_items()
    _CHARS = load_characters()


def _job(job):
    from backpack_ai.budget import confirm
    layout, pool, seed, fights = job
    return confirm(layout, pool, _DB, _CHARS, seed=seed, fights=fights)


def _summary(rows):
    out = {'states': len(rows)}
    for key in ('human', 'reported_ai', 'reproduced_chosen', 'oracle', 'geo_top', 'mean_all'):
        vals = [r[key] for r in rows if r.get(key) is not None]
        out[key] = statistics.mean(vals) if vals else None
    diffs = [r['oracle'] - r['reproduced_chosen'] for r in rows]
    out['selection_headroom'] = statistics.mean(diffs)
    out['selection_headroom_median'] = statistics.median(diffs)
    out['states_positive'] = sum(1 for d in diffs if d > 0)
    out['oracle_minus_human'] = out['oracle'] - out['human']
    out['chosen_minus_human'] = out['reproduced_chosen'] - out['human']
    out['geo_top_minus_human'] = out['geo_top'] - out['human']
    out['reported_reproduction_max_abs_error'] = max(
        abs(r['reported_ai'] - r['reproduced_chosen']) for r in rows)
    return out


def ceiling(args):
    from backpack_ai.provenance import digest
    from backpack_ai.stage4 import sources
    report = json.loads(Path(args.baseline).read_text())
    rows = report['rows'][:args.limit]
    base_seed = report['config']['seed']
    _, pool = sources(args.experiment)
    dev = [o for o in pool if o['split'] == 'development']
    by_round = {}
    for snapshot in dev:
        by_round.setdefault(snapshot['round'], []).append(snapshot)
    jobs, meta = [], []
    for ri, row in enumerate(rows):
        selection = row['search']['selection']
        layouts = [c['layout'] for c in selection['results']]
        seed = base_seed + int(digest(row['name'])[:7], 16) + 4000007
        round_pool = by_round[row['round']]
        for ci, layout in enumerate(layouts):
            jobs.append((layout, round_pool, seed, args.fights))
            meta.append((ri, ci))
    started = time.monotonic()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('fork'),
                             initializer=_init, initargs=(args.experiment,)) as pool:
        results = list(pool.map(_job, jobs, chunksize=1))
    elapsed = time.monotonic() - started
    per_state = {}
    for (ri, ci), result in zip(meta, results):
        per_state.setdefault(ri, {})[ci] = result
    out_rows = []
    for ri, row in enumerate(rows):
        candidates = per_state.get(ri, {})
        selection = row['search']['selection']
        chosen = selection['selected_index']
        rates = {ci: r['win_rate'] for ci, r in candidates.items()}
        margins = {ci: r.get('mean_margin') for ci, r in candidates.items()}
        human = next((r['win_rate'] for r in row['results']
                      if r['layout'].get('method') == 'human_reference'), None)
        reported = next((r['win_rate'] for r in row['results']
                         if r['layout'].get('method') == 'ai_search'), None)
        oracle_index = max(rates, key=lambda ci: rates[ci])
        out_rows.append({
            'name': row['name'], 'round': row['round'], 'character': row['character'],
            'candidates': len(candidates), 'chosen_index': chosen,
            'reproduced_chosen': rates.get(chosen), 'reported_ai': reported,
            'oracle': rates[oracle_index], 'oracle_index': oracle_index,
            'geo_top': rates.get(0), 'mean_all': statistics.mean(rates.values()),
            'human': human, 'rates': rates, 'margins': margins,
        })
    summary = _summary(out_rows)
    payload = {'schema': 1, 'kind': 'shortlist-ceiling', 'baseline': str(args.baseline),
               'fights': args.fights, 'workers': args.workers, 'limit': args.limit,
               'elapsed_seconds': elapsed, 'summary': summary, 'rows': out_rows}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'elapsed {elapsed:.1f}s, {len(jobs)} confirmations')
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action', required=True)
    c = sub.add_parser('ceiling')
    c.add_argument('--baseline', default='output/backpack_ai/round7/development-baseline-128.json')
    c.add_argument('--experiment', default='output/backpack_ai/round5/experiment')
    c.add_argument('--output', default='output/backpack_ai/round8/ceiling-28.json')
    c.add_argument('--limit', type=int, default=28)
    c.add_argument('--fights', type=int, default=128)
    c.add_argument('--workers', type=int, default=16)
    c.set_defaults(func=ceiling)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    main()
