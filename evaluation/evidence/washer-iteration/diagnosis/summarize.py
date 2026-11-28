"""Produce the compact tracked receipt from the independent diagnostic artifacts."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from probe import PROJECT,LEARNER,OUTPUT,digest,dump


def main():
    evidence=Path(__file__).parent
    read=lambda file:json.loads((OUTPUT/file).read_text())
    training=read('training-audit.json')
    model=read('model-replay.json')
    teacher=read('teacher-replay.json')
    receipt=dict(task='EVAL-WASH causal diagnostic',input_commit='584f39fa',
        model='PurePolicy scratch-action-v1',replay=read('replay-summary.json'),
        trace_comparison=read('trace-comparison.json'),
        training={k:v for k,v in training.items() if k!='training_source_swaps'},
        cross_scene_training_swaps={},matched_trajectory_image_swaps=read('matched-trajectory-image-swaps.json'),
        reset_target_pixel_measurement=model['pixels'][0],
        model_registration=model['registration'],teacher_registration=teacher['registration'],
        teacher_forced_next_chunk_errors=[{k:v for k,v in row.items() if k not in ('expected_label','raw_prediction','capped_prediction')} for row in teacher['teacher_forced']])
    for kind in ('current','goal','both'):
        rows=[r['capped_joint_max_change_rad'] for r in training['training_source_swaps'] if r['exchanged']==kind]
        receipt['cross_scene_training_swaps'][kind]=dict(pairs=len(rows),min_max_joint_change_rad=min(rows),
            median_max_joint_change_rad=float(np.median(rows)),max_max_joint_change_rad=max(rows),
            source_target_seeds=[(r['source_seed'],r['target_seed']) for r in training['training_source_swaps'] if r['exchanged']==kind])
    sources=[p for p in evidence.glob('*') if p.suffix in ('.py','.sh')]
    input_paths=[PROJECT/'.local/release-2310/reproduced-v1/weights/policy.npz',
        PROJECT/'evaluation/evidence/release-2310/pure_policy.py',
        PROJECT/'evaluation/evidence/release-2310/fit_pure.py',
        LEARNER/'.local/action-corrections/v3/first-dev-failure.json',
        LEARNER/'.local/action-corrections/pure-data-v1/original300.npz',
        LEARNER/'.local/action-corrections/pure-data-v1/original300-rows.json']
    receipt['source_hashes']={str(p.relative_to(PROJECT)):digest(p) for p in sources}
    receipt['input_hashes']={str(p):digest(p) for p in input_paths}
    receipt['artifact_hashes']={str(p.relative_to(PROJECT)):digest(p) for p in OUTPUT.glob('*.json')}
    archived=json.loads((PROJECT/'.local/release-2310/reproduced-v1/development/washer/trace.json').read_text())['trace']
    replay=model['trace']
    receipt['model_archive_reproduction']=dict(rows=len(replay),
        maximum_ee_difference_m=max(float(np.max(np.abs(np.array(a['ee_xyz'])-b['ee_world_m']))) for a,b in zip(archived,replay)),
        maximum_part_difference_m=max(float(np.max(np.abs(np.array(a['target_xyz'])-b['part_world_m']))) for a,b in zip(archived,replay)))
    dump(evidence/'receipt.json',receipt)
    # Figure displays the identical starting image, then the two actual step-48 observations.
    panels=[]
    for path,title in [('model-0000-target-pixels.png','Same starting scene'),
                       ('model-0048-target-pixels.png','Learned motor at step 48'),
                       ('teacher-0048-target-pixels.png','Correct teacher at step 48')]:
        image=Image.open(OUTPUT/path).convert('RGB')
        tile=Image.new('RGB',(960,520),'white')
        tile.paste(image,(0,20))
        ImageDraw.Draw(tile).text((6,3),title,fill='black')
        panels.append(tile)
    figure=Image.new('RGB',(960,1560),'white')
    for i,panel in enumerate(panels):
        figure.paste(panel,(0,i*520))
    figure.save(evidence/'target-pixels-and-trajectories.png')
    print(json.dumps(receipt['model_archive_reproduction']),flush=True)


if __name__=='__main__':
    main()
