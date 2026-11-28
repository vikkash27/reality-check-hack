"""Summarise the frozen development audit and prospective reset comparisons."""
import json
from pathlib import Path

from .suite import CANON, PANELS, ROOT


def summarize(rows):
    return dict(n=len(rows), completions=sum(r['success'] for r in rows),
                mean_score=sum(r['score'] for r in rows)/len(rows),
                stops=sum(bool(r['protective_stop']) for r in rows),
                scores=[r['score'] for r in rows])


def run():
    evidence = ROOT/'evidence'
    report = dict(development={}, fresh={}, integrity={})
    for arm in ('shadow', 'zero', 'flux'):
        rows = [json.loads((CANON/f'development-300/{seed}-{arm}.json').read_text())
                for seed in PANELS['development']]
        report['development'][arm+'-original'] = summarize(rows)
    report['development']['integrated-origin-main'] = summarize([
        json.loads((evidence/f'{seed}-integrated.json').read_text()) for seed in PANELS['development']])
    for arm in ('zero', 'flux'):
        rows = [json.loads((evidence/f'{seed}-{arm}-reconciled.json').read_text()) for seed in PANELS['development']]
        report['development'][arm+'-reconciled'] = summarize(rows)
    all_fresh = [json.loads(p.read_text()) for p in (evidence/'fresh').glob('*.json') if p.name != 'freeze.json']
    for arm, repair in [('shadow', False), ('zero', False), ('zero', True), ('flux', False), ('flux', True)]:
        rows = sorted((r for r in all_fresh if r['mix'] == arm and r['reconcile'] == repair),key=lambda r:r['case']['seed'])
        if len(rows) != 4:
            raise ValueError('Incomplete prospective panel')
        report['fresh'][arm+('-reconciled' if repair else '-original')] = summarize(rows)
    replay = [json.loads(p.read_text()) for p in (evidence/'development').glob('*flux-original.json')]
    frozen = [json.loads((evidence/f'{s}-frozen.json').read_text()) for s in PANELS['development']]
    report['integrity']['all_four_shadow_frozen_replays_equal'] = all(all(r['frozen_replay_equal'].values()) for r in frozen)
    report['integrity']['all_four_flux_original_replays_equal'] = len(replay) == 4 and all(all(r['frozen_replay_equal'].values()) for r in replay)
    target_rows = all_fresh + [json.loads(p.read_text()) for p in evidence.glob('*reconciled.json')]
    report['integrity']['max_nonterminal_target_error_rad'] = max(r['max_tracked_target_error_rad'] for r in target_rows)
    report['integrity']['fresh_initial_and_reset_camera_pairs_equal'] = all(
        len({r['initial_hash'] for r in all_fresh if r['case']['seed']==seed})==1 and
        len({json.dumps(r['reset_camera_sha256'],sort_keys=True) for r in all_fresh if r['case']['seed']==seed})==1
        for seed in PANELS['fresh'])
    if not all(report['integrity'][k] for k in report['integrity'] if k != 'max_nonterminal_target_error_rad'):
        raise ValueError('Reproduction or parity gate failed')
    if report['integrity']['max_nonterminal_target_error_rad'] > 1e-9:
        raise ValueError('Command target tracking diverged')
    (evidence/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    run()
