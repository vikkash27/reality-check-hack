"""Team-defined native MuJoCo transfer benchmark."""

from .catalog import Case, cases

__all__ = ["Case", "TransferWorld", "cases"]


def __getattr__(name):
    if name == "TransferWorld":
        from .world import TransferWorld

        return TransferWorld
    raise AttributeError(name)
