"""Summarise matched control evidence without conflating initiation and completion."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path


def summarize(rows):
    return dict(episodes=len(rows),initiated=sum(r['initiated'] for r in rows),
        pickup=sum(r['pickup'] for r in rows),placed=sum(r['success'] for r in rows),
        stops=sum(bool(r['stop']) for r in rows),mean_score=sum(r['score'] for r in rows)/len(rows),
        max_native_act_s=max(r['native_act_s'] for r in rows),
        max_force_n=max(r['safety']['tcp_force_n'] for r in rows),
        success_seeds=[r['seed'] for r in rows if r['success']],
        stop_details=[dict(seed=r['seed'],stop=r['stop']) for r in rows if r['stop']])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    result=dict(decision='retain adaptive release; learned checkpoint is an experimental no-go',banks={})
    for bank in ('dev','final','novel','public'):
        folder=args.root/f'eval-{bank}-v1'
        rows=[json.loads(path.read_text()) for path in folder.glob('*/*.json')]
        arms=defaultdict(list)
        for row in rows:arms[row['mode']].append(row)
        by_arm={name:summarize(rs) for name,rs in arms.items()}
        baseline={r['seed']:r for r in arms['adaptive']}
        paired=[]
        for row in arms['learned']:
            reference=baseline[row['seed']]
            assert row['initial']==reference['initial'] and row['first']==reference['first']
            paired.append(dict(seed=row['seed'],job=row['case']['job'],
                recovered=row['success'] and not reference['success'],lost=reference['success'] and not row['success'],
                learned_action_sha256=row['action_sha256'],adaptive_action_sha256=reference['action_sha256'],
                learned=row,adaptive=reference))
        if bank=='final':
            paraphrases={r['seed']:r for r in arms['paraphrase']}
            for row in arms['learned']:
                assert row['action_sha256']==paraphrases[row['seed']]['action_sha256']
        result['banks'][bank]=dict(arms=by_arm,pairs=paired)
    result['fit']=json.loads((args.root/'weights-v1/fit.json').read_text())
    result['teacher_replay']=json.loads((args.root/'teacher-replay.json').read_text())
    result['offline_runtime']=json.loads((args.root/'offline-v13-v1/runtime.json').read_text())
    result['full_http_trial']=json.loads((args.root/'http-v1.json').read_text())
    result['native_and_http_commands_identical']=result['full_http_trial']['actions_sha256']==next(
        r['learned_action_sha256'] for r in result['banks']['final']['pairs'] if r['seed']==7793102)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({bank:body['arms'] for bank,body in result['banks'].items()})


if __name__=='__main__':main()
