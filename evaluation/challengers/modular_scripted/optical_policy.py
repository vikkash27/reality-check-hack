"""Explicit optical entrant using the common observation-only controller."""

from .generic_policy import TrainedGenericPolicy
from .optical_perception import OpticalPerception


class OpticalGenericPolicy(TrainedGenericPolicy):
    """Compose the shared manipulation loop with only the optical provider."""

    def _load_perception(self, weights):
        return OpticalPerception(weights)
