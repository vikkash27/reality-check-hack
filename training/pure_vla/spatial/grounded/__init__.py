"""Participant and evaluator loading entry point for the requested-part policy."""


def load_policy(path, device="cpu"):
    from .model import load_policy as load
    return load(path, device)
