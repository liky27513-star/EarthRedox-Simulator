"""Earth system state — reservoir definitions and initial conditions."""

import numpy as np
from dataclasses import dataclass, field


@dataclass
class EarthSystemState:
    """Represents the state of the Earth system at a given time.

    All reservoirs are tracked as state variables for the ODE system.
    Units are chosen to be internally consistent.
    """

    # --- Atmosphere ---
    pO2: float = 1e-7       # Atmospheric O2 partial pressure (PAL, present=1.0)
    pCO2: float = 0.1       # Atmospheric CO2 (bar)
    pH2: float = 1e-3       # Atmospheric H2 (bar)
    pCH4: float = 1e-4      # Atmospheric CH4 (bar)

    # --- Ocean chemistry ---
    Fe2_ocean: float = 1e-3  # Dissolved Fe²⁺ (mol/kg) — high in Archean
    Fe3_ocean: float = 1e-9  # Dissolved Fe³⁺ (mol/kg) — negligible in anoxic ocean
    SO4_ocean: float = 1e-5  # Sulfate (mol/kg) — very low pre-GOE
    H2S_ocean: float = 1e-5  # Dissolved sulfide (mol/kg)
    V_ocean: float = 1e-8    # Dissolved vanadium (mol/kg)

    # --- Mantle / Crust ---
    fO2_mantle: float = -3.5  # Mantle oxygen fugacity (ΔFMQ units)
    continental_area: float = 0.05  # Continental area fraction (0-1, present ~0.4)

    # --- Carbon cycle ---
    organic_C_burial: float = 2e12  # Organic carbon burial rate (mol/yr)
    carbonate_C: float = 5e12       # Carbonate weathering flux (mol/yr)

    # --- Tracking (not state variables, derived) ---
    # These are computed from state but useful for output
    ocean_redox: float = 0.0     # Bulk ocean redox indicator
    MIF_S_signal: float = 1.0    # MIF-S signal (>0 means present, 0 = gone)

    # State variable names and indices for ODE vector
    STATE_VARS = [
        "pO2", "pCO2", "pH2", "pCH4",
        "Fe2_ocean", "Fe3_ocean", "SO4_ocean", "H2S_ocean", "V_ocean",
        "fO2_mantle", "continental_area",
        "organic_C_burial", "carbonate_C",
    ]

    def to_vector(self) -> np.ndarray:
        """Convert state to numpy array for ODE solver."""
        return np.array([getattr(self, var) for var in self.STATE_VARS])

    @classmethod
    def from_vector(cls, y: np.ndarray) -> "EarthSystemState":
        """Create state from ODE solver output vector with physical bounds."""
        state = cls()
        for i, var in enumerate(cls.STATE_VARS):
            raw_val = y[i]
            # Apply physical bounds
            if var in ("pO2", "pCO2", "pH2", "pCH4"):
                val = max(raw_val, 1e-12)  # minimum partial pressure
            elif var in ("Fe2_ocean", "Fe3_ocean", "SO4_ocean", "H2S_ocean", "V_ocean"):
                val = max(raw_val, 1e-20)  # minimum concentration
            elif var == "fO2_mantle":
                val = max(min(raw_val, 5.0), -5.0)  # physical range
            elif var == "continental_area":
                val = max(min(raw_val, 0.5), 0.01)  # physical range
            else:
                val = max(raw_val, 0.0)
            setattr(state, var, val)
        # Derived quantities
        state.ocean_redox = np.log10(max(state.pO2, 1e-20)) + state.fO2_mantle
        state.MIF_S_signal = 1.0 if state.pO2 < 1e-5 else 0.0
        return state

    @classmethod
    def archean_default(cls) -> "EarthSystemState":
        """Default initial conditions for early Archean (~4.0 Ga)."""
        return cls(
            pO2=1e-7,
            pCO2=0.1,
            pH2=1e-3,
            pCH4=1e-4,
            Fe2_ocean=1e-3,
            Fe3_ocean=1e-9,
            SO4_ocean=1e-5,
            H2S_ocean=1e-5,
            V_ocean=1e-8,
            fO2_mantle=-3.5,
            continental_area=0.05,
            organic_C_burial=2e12,
            carbonate_C=5e12,
        )

    @classmethod
    def n_vars(cls) -> int:
        return len(cls.STATE_VARS)
