"""Immutable local SmolVLA checkpoint entry point."""


def load_policy(weights_root, device="cpu", adaptation=None):
    from .model import load_policy as load
    return load(weights_root, device, adaptation)
