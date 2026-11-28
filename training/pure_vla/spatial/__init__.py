"""Offline prediction entry point, also importable by the thin Modal client."""


def load_policy(path, device="cpu"):
    from .model import load_policy as load
    return load(path, device)
