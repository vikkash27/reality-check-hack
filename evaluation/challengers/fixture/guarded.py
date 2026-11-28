"""Candidate combining visual part identity and clearance around earlier placements."""
from .bolt_identity import IdentityBoltSkill
from .clearance import ClearanceBoltSkill
from .policy import FixturePolicy


class GuardedFixturePolicy(FixturePolicy):
    def _bolt_skill(self):
        # When an earlier skill released a nut, protect the occupied seat during lay-down.
        if any(s["skill"] == "nut_to_pocket" and s["done"] for s in self.finished):
            return ClearanceBoltSkill()
        return IdentityBoltSkill()
