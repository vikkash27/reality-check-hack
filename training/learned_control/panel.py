"""Prospective paired native evaluation. Fixed before fitting. No final families."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Trial:
    parent: str
    branch: int | None = None

    @property
    def name(self):
        return self.parent if self.branch is None else f"{self.parent}-item{self.branch}"


# Adjacent entries exchange only the goal photographs in the negative control.
PANEL = (
    Trial("bin_drop-60016"), Trial("bin_drop-60017"),
    Trial("platform_place-60116"), Trial("platform_place-60117"),
    Trial("color_sort-60316", 0), Trial("color_sort-60316", 1),
    Trial("color_sort-60317", 0), Trial("color_sort-60317", 1),
    Trial("sphere_capture-60816"), Trial("sphere_capture-60817"),
    Trial("peg_socket-60916"), Trial("peg_socket-60917"),
)
HORIZON = 360
