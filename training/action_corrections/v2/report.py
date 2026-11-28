"""Count paired original300 and expanded320 outcomes and their immutable data provenance."""
from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
from ..report import summarize


def main():
    p=argparse.ArgumentParser()
    for key in ('root','v1','audit','output'):p.add_argument(key,type=Path)
    a=p.parse_args();result=dict(decision='reject both v2 fits for promotion',banks={})
    for bank in ('dev','final','public','combination'):
        original=[json.loads(f.read_text()) for f in (a.root/'eval-original'/bank/'learned').glob('*.json')]
        expanded=[json.loads(f.read_text()) for f in (a.root/'eval-plus20'/bank/'learned').glob('*.json')]
        comparison_folder=(a.root/'comparison'/'combination'/'adaptive') if bank=='combination' else (a.v1/f'eval-{bank}-v1'/'adaptive')
        comparison=[json.loads(f.read_text()) for f in comparison_folder.glob('*.json')]
        maps=[{r['seed']:r for r in items} for items in (original,expanded,comparison)]
        if not (set(maps[0])==set(maps[1])==set(maps[2])):raise ValueError('Incomplete paired screen')
        for seed in maps[0]:
            if not (maps[0][seed]['initial']==maps[1][seed]['initial']==maps[2][seed]['initial']):raise ValueError('Paired physical reset changed')
            if not (maps[0][seed]['first']==maps[1][seed]['first']==maps[2][seed]['first']):raise ValueError('Paired observation differs')
        result['banks'][bank]=dict(original300=summarize(original),plus20=summarize(expanded),adaptive=summarize(comparison),
            original_stop_limits=dict(Counter(r['stop']['limit'] for r in original if r['stop'])),
            expanded_stop_limits=dict(Counter(r['stop']['limit'] for r in expanded if r['stop'])),
            cases=[dict(seed=s,original300=maps[0][s],plus20=maps[1][s],adaptive=maps[2][s]) for s in sorted(maps[0])])
    result['fits']={}
    for name,folder in [('original300','original-300'),('plus20','original-plus20')]:
        fit=json.loads((a.root/folder/'fit.json').read_text())
        counts={family:dict(parents=sum(r['family']==family for r in fit['parent_receipts']),
                           windows=sum(r['windows'] for r in fit['parent_receipts'] if r['family']==family),
                           action_rows=sum(r['action_rows'] for r in fit['parent_receipts'] if r['family']==family)) for family in sorted(set(r['family'] for r in fit['parent_receipts']))}
        result['fits'][name]=dict(checkpoint=fit['checkpoint_sha256'],counts=counts,
            parameter_count=fit['parameter_count'],windows=fit['windows'],action_rows=fit['action_rows'],
            cpu_fit_seconds=fit['elapsed_s'],config=fit['config'])
    result['independent_audit']=json.loads(a.audit.read_text())
    result['independent_audit_sha256']=sha256(a.audit.read_bytes()).hexdigest()
    result['offline_runtime']=json.loads((a.root/'offline-v13'/'runtime.json').read_text())
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
