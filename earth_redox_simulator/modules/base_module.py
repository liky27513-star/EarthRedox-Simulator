"""Base class for all hypothesis modules.

To add a new hypothesis, create a new file in the modules/ directory,
inherit from BaseModule, and implement compute_flux().
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class Parameter:
    """A tunable module parameter with metadata for UI rendering."""
    value: float
    min_val: float
    max_val: float
    description: str
    unit: str = ""
    log_scale: bool = False  # Use logarithmic slider in UI


class BaseModule(ABC):
    """Abstract base class for hypothesis modules.

    Each module represents a specific geological/biogeochemical process
    that contributes fluxes to the Earth system reservoirs.
    """

    def __init__(self):
        self.enabled: bool = True
        self._parameters: Dict[str, Parameter] = {}
        self._init_parameters()

    @property
    @abstractmethod
    def name(self) -> str:
        """Short module identifier (e.g., 'volcanic_degassing')."""
        ...

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable name for UI display."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Brief scientific description of the hypothesis."""
        ...

    @property
    def color(self) -> str:
        """Color for plotting this module's contribution."""
        return "#888888"

    @abstractmethod
    def _init_parameters(self):
        """Initialize module-specific tunable parameters."""
        ...

    @abstractmethod
    def compute_flux(self, state, t_ga: float) -> Dict[str, float]:
        """Compute this module's flux contributions at time t.

        Args:
            state: EarthSystemState at current time
            t_ga: Time in Ga (4.0 = Hadean, 0.0 = present)

        Returns:
            Dict mapping state variable names to flux rates (d/dt).
            Only include variables this module affects.
            Positive = increasing, negative = decreasing.
            Note: time runs from 4.0 → 0.0 Ga, so fluxes represent
            change per Ga in the forward (decreasing t) direction.
        """
        ...

    @property
    def parameters(self) -> Dict[str, Parameter]:
        return self._parameters

    def set_parameter(self, name: str, value: float):
        if name not in self._parameters:
            raise KeyError(f"Parameter '{name}' not found in {self.name}")
        p = self._parameters[name]
        self._parameters[name] = Parameter(
            value=value, min_val=p.min_val, max_val=p.max_val,
            description=p.description, unit=p.unit, log_scale=p.log_scale,
        )

    def get_parameter(self, name: str) -> float:
        return self._parameters[name].value

    def reset_parameters(self):
        """Reset all parameters to defaults."""
        self._parameters.clear()
        self._init_parameters()
