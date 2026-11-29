"""Lossless temporal RGB storage for replay-verified recorder frames."""
from pathlib import Path
import hashlib
import json
import shutil


def compact_episode(root):
    import av
    import numpy as np
    from PIL import Image
    root = Path(root)
    episode = json.loads((root / 'episode.json').read_text())
    if not episode['accepted'] or not episode['replay_verified']:
        raise ValueError('Only replay-verified success may be compacted')
    hashes = {}
    for role in ('wrist', 'left', 'right'):
        path = root / 'lossless' / (role + '.mkv')
        path.parent.mkdir(exist_ok=True)
        expected = []
        with av.open(str(path), 'w') as container:
            stream = container.add_stream('libx264rgb', rate=20)
            stream.width, stream.height, stream.pix_fmt = 640, 360, 'rgb24'
            stream.options = {'crf': '0', 'preset': 'fast', 'g': '20', 'threads': '1'}
            for row in episode['frames']:
                pixels = np.asarray(Image.open(root / row['images'][role]))
                expected.append(hashlib.sha256(pixels.tobytes()).hexdigest())
                frame = av.VideoFrame.from_ndarray(pixels, format='rgb24')
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        with av.open(str(path)) as container:
            observed = [hashlib.sha256(frame.to_ndarray(format='rgb24').tobytes()).hexdigest() for frame in container.decode(video=0)]
        if observed != expected:
            raise ValueError('Lossless RGB readback differs for ' + role)
        hashes[role] = expected
    certificate = dict(schema='rc-lossless-replay-video-v1', fps=20, frame_count=len(episode['frames']), codec='libx264rgb_crf0_gop20', rgb_sha256=hashes)
    (root / 'lossless/certificate.json').write_text(json.dumps(certificate) + '\n')
    shutil.rmtree(root / 'images')
    return certificate


def materialize_episode(root):
    import av
    from PIL import Image
    root = Path(root)
    cert = json.loads((root / 'lossless/certificate.json').read_text())
    for role, expected in cert['rgb_sha256'].items():
        destination = root / 'images' / role
        destination.mkdir(parents=True, exist_ok=False)
        with av.open(str(root / 'lossless' / (role + '.mkv'))) as container:
            observed = []
            for index, frame in enumerate(container.decode(video=0)):
                pixels = frame.to_ndarray(format='rgb24')
                observed.append(hashlib.sha256(pixels.tobytes()).hexdigest())
                Image.fromarray(pixels).save(destination / f'{index:06d}.png')
        if observed != expected:
            raise ValueError('Materialized RGB differs for ' + role)
    return cert
