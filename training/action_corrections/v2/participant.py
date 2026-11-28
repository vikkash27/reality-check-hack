"""Actual offline SDK entry point for independently selectable v2 checkpoints."""
from hashlib import sha256
import json
import os
from pathlib import Path
from rc_sdk.policy import Policy
from .model import FeedbackPolicy


class LearnedFeedbackPolicy(Policy):
    def load(self):
        root=Path(os.environ.get('RC_WEIGHTS_DIR','/weights'))
        variant=os.environ.get('RC_FEEDBACK_VARIANT','original300')
        if variant not in ('original300','plus20'):raise ValueError('Unknown v2 checkpoint variant')
        if variant=='plus20':root=root/'plus20'
        config=json.loads((root/'config.json').read_text())
        if config['format']!='reality-check-feedback-action-v2':raise ValueError('Unknown checkpoint format')
        if sha256((root/'action_model.npz').read_bytes()).hexdigest()!=config['weights_sha256']:
            raise ValueError('Learned motion checksum mismatch')
        self.policy=FeedbackPolicy(root)

    def act(self,obs):return self.policy.act(obs)
    def diagnostics(self):return self.policy.diagnostics()
