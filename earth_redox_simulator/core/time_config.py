"""Time configuration for Earth history simulation."""

import numpy as np


class TimeConfig:
    """Manages geological time axis from Hadean to present.

    All times are in Ga (billions of years ago).
    Convention: t=4.0 is 4.0 Ga ago (Hadean), t=0.0 is present.
    """

    def __init__(self, t_start: float = 4.0, t_end: float = 0.0,
                 n_points: int = 4000):
        self.t_start = t_start
        self.t_end = t_end
        self.n_points = n_points
        self.time_array = np.linspace(t_start, t_end, n_points)
        self.dt = abs(t_start - t_end) / n_points

    @property
    def time_forward(self) -> np.ndarray:
        """Time array in forward direction (for ODE integration).
        Returns array from t_start to t_end (4.0 -> 0.0 Ga)."""
        return self.time_array

    def ga_to_index(self, t_ga: float) -> int:
        """Convert time in Ga to nearest array index."""
        return int(np.argmin(np.abs(self.time_array - t_ga)))

    # Key geological events for reference
    EVENTS = {
        "earth_formation": 4.54,
        "late_heavy_bombardment_end": 3.85,
        "oldest_bif": 3.80,
        "earliest_photosynthesis": 3.50,
        "whiff_of_oxygen": 2.50,
        "GOE_start": 2.45,
        "GOE_end": 2.32,
        "lomagundi_excursion_start": 2.22,
        "lomagundi_excursion_end": 2.06,
        "boring_billion_start": 1.85,
        "boring_billion_end": 0.85,
        "NOE_start": 0.80,
        "NOE_end": 0.54,
        "cambrian_explosion": 0.54,
    }
