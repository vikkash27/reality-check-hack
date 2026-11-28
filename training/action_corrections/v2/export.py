"""Export the independently fitted v2 original300 and plus20 checkpoints."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess


def build(root,frozen,output):
    source=output/'source'
    weights=output/'weights'
    source.mkdir(parents=True,exist_ok=False)
    weights.mkdir()
    package=source/'learned_feedback'
    package.mkdir()
    (package/'__init__.py').write_text('')
    own=Path(__file__).parent
    for name in ('model.py','participant.py'):shutil.copy2(own/name,package/name)
    original=(own/'data.py').read_text()
    tree=ast.parse(original)
    definitions=[]
    for item in tree.body:
        if isinstance(item,ast.FunctionDef) and item.name in ('context','features'):
            definitions.append('\n'.join(original.splitlines()[item.lineno-1:item.end_lineno]))
    from .data import CONTEXTS
    (package/'data.py').write_text('"""Runtime RGB/state/text features, no training data dependency."""\nimport numpy as np\nCONTEXTS='+repr(CONTEXTS)+'\n\n'+'\n\n'.join(definitions)+'\n')
    (source/'manifest.json').write_text(json.dumps(dict(schema_version=3,contract='v0',entry_point='learned_feedback.participant:LearnedFeedbackPolicy'),indent=2)+'\n')
    shutil.copytree(frozen/'scripts',source/'scripts',ignore=shutil.ignore_patterns('__pycache__'))
    pin=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    for kind,folder in [('original300',root/'original-300'),('plus20',root/'original-plus20')]:
        dest=weights if kind=='original300' else weights/'plus20'
        dest.mkdir(exist_ok=True)
        shutil.copy2(folder/'action_model.npz',dest/'action_model.npz')
        config=json.loads((folder/'config.json').read_text())
        config.update(variant=kind,source_revision=pin,weights_sha256=sha256((dest/'action_model.npz').read_bytes()).hexdigest())
        (dest/'config.json').write_text(json.dumps(config,indent=2)+'\n')
        report=json.loads((folder/'fit.json').read_text())
        (dest/'training_provenance.json').write_text(json.dumps(report,indent=2)+'\n')
    shutil.copytree(package,weights/'runtime'/'learned_feedback')
    for name in ('LICENSE','ATTRIBUTION.md'):
        shutil.copy2(own.parent/name,weights/name)
    if (own/'MODEL_CARD.md').exists():shutil.copy2(own/'MODEL_CARD.md',weights/'README.md')
    script='''"""One step-zero observation through an explicit standalone v2 checkpoint."""
import argparse
import json
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'runtime'))
from learned_feedback.model import FeedbackPolicy
p=argparse.ArgumentParser()
p.add_argument('observation',type=Path)
p.add_argument('--variant',choices=('original300','plus20'),default='original300')
a=p.parse_args()
model=root if a.variant=='original300' else root/'plus20'
print(json.dumps(FeedbackPolicy(model).act(json.loads(a.observation.read_text()))))
'''
    (weights/'run_inference.py').write_text(script)
    inventory={str(path.relative_to(output)):sha256(path.read_bytes()).hexdigest() for path in output.rglob('*') if path.is_file()}
    (output/'export.json').write_text(json.dumps(inventory,indent=2)+'\n')
    print(output.resolve())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('root','frozen','output'):p.add_argument(arg,type=Path)
    a=p.parse_args()
    build(a.root,a.frozen,a.output)
