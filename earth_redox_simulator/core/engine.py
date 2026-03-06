"""Simulation engine — ODE integration with modular flux coupling."""

from typing import List, Optional
import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass

from .earth_system import EarthSystemState
from .time_config import TimeConfig


@dataclass
class SimulationResult:
    """Container for simulation output."""
    time: np.ndarray                 # Time array (Ga)
    states: np.ndarray               # State matrix (n_times x n_vars)
    var_names: List[str]             # Variable names
    module_names: List[str]          # Active module names
    flux_history: Optional[dict] = None  # Per-module flux records

    def get_variable(self, name: str) -> np.ndarray:
        """Get time series for a single variable."""
        idx = self.var_names.index(name)
        return self.states[:, idx]

    def get_state_at(self, t_ga: float) -> EarthSystemState:
        """Get system state at a specific time."""
        idx = np.argmin(np.abs(self.time - t_ga))
        return EarthSystemState.from_vector(self.states[idx])


class SimulationEngine:
    """Core simulation engine that couples hypothesis modules via ODE integration.

    Usage:
        engine = SimulationEngine()
        engine.add_module(VolcanicDegassing())
        engine.add_module(Photosynthesis())
        result = engine.run()
    """

    def __init__(self, time_config: Optional[TimeConfig] = None):
        self.time_config = time_config or TimeConfig()
        self.modules = []
        self.initial_state = EarthSystemState.archean_default()

    def add_module(self, module):
        """Register a hypothesis module."""
        self.modules.append(module)

    def remove_module(self, name: str):
        """Remove a module by name."""
        self.modules = [m for m in self.modules if m.name != name]

    def set_module_enabled(self, name: str, enabled: bool):
        """Toggle a module on/off."""
        for m in self.modules:
            if m.name == name:
                m.enabled = enabled
                return
        raise ValueError(f"Module '{name}' not found")

    def get_enabled_modules(self):
        """Return list of currently enabled modules."""
        return [m for m in self.modules if m.enabled]

    def _ode_system(self, t_ga: float, y: np.ndarray) -> np.ndarray:
        """Right-hand side of the ODE system.

        Collects flux contributions from all enabled modules and sums them.
        t_ga: time in Ga (decreasing from 4.0 to 0.0)
        y: state vector

        Note: solve_ivp integrates from t_start to t_end.
        When t_start > t_end (going backwards in time), dt < 0.
        So we need to NEGATE the fluxes to get the correct direction.
        """
        # Protect state vector from unphysical values
        y_protected = y.copy()
        for i, var in enumerate(EarthSystemState.STATE_VARS):
            if var in ("pO2", "pCO2", "pH2", "pCH4"):
                y_protected[i] = max(y[i], 1e-12)
            elif var in ("Fe2_ocean", "Fe3_ocean", "SO4_ocean", "H2S_ocean", "V_ocean"):
                y_protected[i] = max(y[i], 1e-20)
            elif var == "continental_area":
                y_protected[i] = max(min(y[i], 0.5), 0.01)
            elif var == "fO2_mantle":
                y_protected[i] = max(min(y[i], 5.0), -5.0)
            else:
                y_protected[i] = max(y[i], 0.0)

        state = EarthSystemState.from_vector(y_protected)
        dydt = np.zeros(EarthSystemState.n_vars())

        for module in self.get_enabled_modules():
            fluxes = module.compute_flux(state, t_ga)
            for var_name, flux_value in fluxes.items():
                if var_name in EarthSystemState.STATE_VARS:
                    idx = EarthSystemState.STATE_VARS.index(var_name)
                    # NEGATE the flux because we're integrating backwards in time
                    dydt[idx] += -flux_value

        # Prevent state variables from going below minimum
        for i, var in enumerate(EarthSystemState.STATE_VARS):
            if var in ("pO2", "pCO2", "pH2", "pCH4"):
                if y_protected[i] <= 1.1e-12 and dydt[i] < 0:
                    dydt[i] = 0.0
            elif var in ("Fe2_ocean", "Fe3_ocean", "SO4_ocean", "H2S_ocean", "V_ocean"):
                if y_protected[i] <= 1.1e-20 and dydt[i] < 0:
                    dydt[i] = 0.0

        return dydt

    def run(self, method: str = "RK45",
            max_step: float = 0.001,
            record_fluxes: bool = False) -> SimulationResult:
        """Run the simulation.

        Args:
            method: ODE solver method ('RK45', 'BDF', 'Radau', etc.)
            max_step: Maximum time step in Ga
            record_fluxes: Whether to record per-module fluxes (slower)
        """
        y0 = self.initial_state.to_vector()
        t_span = (self.time_config.t_start, self.time_config.t_end)
        t_eval = self.time_config.time_forward

        sol = solve_ivp(
            fun=self._ode_system,
            t_span=t_span,
            y0=y0,
            method=method,
            t_eval=t_eval,
            max_step=max_step,
            rtol=1e-8,
            atol=1e-10,
        )

        if not sol.success:
            raise RuntimeError(f"ODE integration failed: {sol.message}")

        # Record flux history if requested
        flux_history = None
        if record_fluxes:
            flux_history = self._record_fluxes(sol.t, sol.y.T)

        return SimulationResult(
            time=sol.t,
            states=sol.y.T,  # Transpose to (n_times, n_vars)
            var_names=EarthSystemState.STATE_VARS.copy(),
            module_names=[m.name for m in self.get_enabled_modules()],
            flux_history=flux_history,
        )

    def _record_fluxes(self, times, states):
        """Record individual module fluxes at each time step."""
        history = {m.name: {var: [] for var in EarthSystemState.STATE_VARS}
                   for m in self.get_enabled_modules()}

        for i, t in enumerate(times):
            state = EarthSystemState.from_vector(states[i])
            for module in self.get_enabled_modules():
                fluxes = module.compute_flux(state, t)
                for var in EarthSystemState.STATE_VARS:
                    history[module.name][var].append(fluxes.get(var, 0.0))

        # Convert to numpy arrays
        for mname in history:
            for var in history[mname]:
                history[mname][var] = np.array(history[mname][var])

        return history
