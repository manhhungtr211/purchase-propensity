"""Time parameters shared by point-in-time feature and label modules.

Values are working defaults (DEC-006 is not yet locked); change them here only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


class TimeConfigError(ValueError):
    """Raised when time parameters are inconsistent."""


@dataclass(frozen=True, slots=True)
class TimeConfig:
    """Prediction window and cutoff grid.

    A cutoff ``t0`` is the first day of its prediction window. Features use data
    from the household's first purchase day up to ``t0 - 1``; the label window is
    ``[t0, t0 + prediction_window_days - 1]``.
    """

    prediction_window_days: int = 7
    first_cutoff_day: int = 140
    last_cutoff_day: int = 700
    cutoff_step_days: int = 7

    def __post_init__(self) -> None:
        values = (
            self.prediction_window_days,
            self.first_cutoff_day,
            self.last_cutoff_day,
            self.cutoff_step_days,
        )
        if any(v <= 0 for v in values):
            raise TimeConfigError("Các tham số thời gian phải lớn hơn 0")
        if self.last_cutoff_day < self.first_cutoff_day:
            raise TimeConfigError("Cutoff cuối phải từ cutoff đầu tiên trở đi")
        if (self.last_cutoff_day - self.first_cutoff_day) % self.cutoff_step_days:
            raise TimeConfigError("Cutoff cuối không nằm trên lưới cutoff")

    @property
    def cutoffs(self) -> tuple[int, ...]:
        """Inclusive, evenly spaced cutoff grid."""
        return tuple(
            range(
                self.first_cutoff_day,
                self.last_cutoff_day + 1,
                self.cutoff_step_days,
            )
        )


time_config: Final = TimeConfig()
