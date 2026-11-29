"""Admit teammate-supplied texture restyles only with immutable geometry evidence.

This module never calls an image service. The external reviewer must independently
check the restyled image, then provide its instance-mask and landmark evidence.
Pixel/evidence checks here validate that supplied geometry against simulator truth;
they cannot infer that a generated RGB depicts the right geometry by themselves.
"""
from hashlib import sha256
from pathlib import Path
import numpy as np
from PIL import Image
from .capture import WIDTH, HEIGHT


def checksum(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def validate_restyle(source_root, record, frame, image, metadata, *, evidence_root):
    """Return an admission receipt; caller must already verify the source shard."""
    if metadata.get('schema') != 'modular-perception-external-restyle-v1':
        raise ValueError('Missing external restyle schema')
    if metadata.get('origin') != 'teammate' or not metadata.get('producer'):
        raise ValueError('Only teammate-supplied restyles are accepted')
    provider, model = metadata.get('provider'), metadata.get('model', '')
    if provider not in ('cosmos_transfer', 'flux') or not model or 'action' in model.lower():
        raise ValueError('External Cosmos Transfer/FLUX appearance restyles only; no FLUX Action')
    if record['split'] != 'train' or frame['split'] != 'train':
        raise ValueError('Restyles cannot change untouched validation or test data')
    if metadata.get('parent_id') != record['parent_id'] or metadata.get('split') != record['split']:
        raise ValueError('Restyle parent/split lineage mismatch')
    source_root, evidence_root, image = Path(source_root), Path(evidence_root), Path(image)
    if metadata.get('source_manifest_sha256') != checksum(source_root / 'manifest.json'):
        raise ValueError('Wrong source shard revision')
    if metadata.get('source_image_sha256') != checksum(source_root / frame['image']):
        raise ValueError('Wrong source camera image')
    with Image.open(image) as rgb:
        dimensions = rgb.size
    if metadata.get('image_sha256') != checksum(image) or dimensions != (WIDTH, HEIGHT):
        raise ValueError('Restyled RGB checksum or camera dimensions mismatch')
    review = metadata.get('geometry_review', {})
    if review.get('status') != 'PASS' or not review.get('reviewer') or review['reviewer'] == metadata['producer']:
        raise ValueError('Independent geometry reviewer required')
    if review.get('image_sha256') != metadata['image_sha256']:
        raise ValueError('Geometry review is for another image')
    candidate_mask = (evidence_root / review.get('instance_mask', '')).resolve()
    if not candidate_mask.is_relative_to(evidence_root.resolve()):
        raise ValueError('Geometry evidence path escape')
    if review.get('instance_mask_sha256') != checksum(candidate_mask):
        raise ValueError('Reviewed instance mask checksum mismatch')
    with Image.open(source_root / frame['instance_mask']) as source_mask:
        expected = np.array(source_mask)
    with Image.open(candidate_mask) as reviewed_mask:
        actual = np.array(reviewed_mask)
    if expected.shape != actual.shape or not np.array_equal(expected, actual):
        raise ValueError('Restyle geometry moved an instance boundary')
    xy = np.asarray(review.get('keypoints_xy', []), dtype=float)
    truth = np.asarray(frame['keypoints']['xy'])
    if xy.shape != (14, 2) or not np.isfinite(xy).all() or np.max(np.abs(xy - truth)) > 2:
        raise ValueError('Reviewed landmarks differ from simulator truth by >2px')
    return dict(schema='modular-perception-restyle-receipt-v1', parent_id=record['parent_id'],
                split='train', role=frame['role'], view=frame['view'],
                source_image_sha256=metadata['source_image_sha256'], image_sha256=metadata['image_sha256'],
                provider=provider, model=model, producer=metadata['producer'], reviewer=review['reviewer'],
                geometry_basis='Independent teammate review plus exact instance-mask and <=2px landmark comparison')
