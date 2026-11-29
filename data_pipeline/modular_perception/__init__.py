"""Exact organiser-engine perception supervision (privileged, training only)."""


def render_shard(*args, **kwargs):
    from .capture import render_shard as capture
    return capture(*args, **kwargs)


__all__ = ['render_shard']
