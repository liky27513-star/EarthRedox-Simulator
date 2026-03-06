"""M5: Continental Growth Module.

Continental crust growth affects:
- Weathering fluxes (nutrient supply for photosynthesis)
- Sedimentary basins (organic carbon burial sites)
- Volcanic arc emissions
- Subduction recycling of surface oxidized materials

Key references:
- Dhuime et al. (2012) A change in the geodynamics of continental growth 3 Ga
- Hawkesworth et al. (2010) The generation and evolution of the continental crust
- Campbell & Allen (2008) Formation of supercontinents linked to increases in atmospheric oxygen
"""

import numpy as np
from typing import Dict
from .base_module import BaseModule, Parameter


class ContinentalGrowth(BaseModule):

    @property
    def name(self) -> str:
        return "continental_growth"

    @property
    def display_name(self) -> str:
        return "Continental Growth"

    @property
    def description(self) -> str:
        return ("Growth of continental crust controls weathering fluxes, "
                "nutrient delivery, and sedimentary basin formation.")

    @property
    def color(self) -> str:
        return "#95A5A6"

    def _init_parameters(self):
        self._parameters = {
            "growth_model": Parameter(
                value=1.0, min_val=0.0, max_val=2.0,
                description="Growth curve type: 0=linear, 1=Dhuime, 2=Armstrong",
                unit="",
            ),
            "modern_area": Parameter(
                value=0.40, min_val=0.30, max_val=0.50,
                description="Present-day continental area fraction",
                unit="",
            ),
            "weathering_sensitivity": Parameter(
                value=1.0, min_val=0.1, max_val=3.0,
                description="Sensitivity of chemical weathering to continental area",
                unit="",
            ),
        }

    def _dhuime_curve(self, t_ga: float) -> float:
        """Dhuime et al. (2012) two-stage growth curve.
        Rapid growth before 3 Ga, slower after."""
        if t_ga > 3.0:
            return 0.65 * (1.0 - (t_ga - 3.0) / 1.5)  # 4.5→3.0 Ga: 0→65%
        else:
            return 0.65 + 0.35 * (1.0 - t_ga / 3.0)    # 3.0→0 Ga: 65→100%

    def _armstrong_curve(self, t_ga: float) -> float:
        """Armstrong (1991) early rapid growth, near-constant since ~3 Ga."""
        return 1.0 - 0.3 * np.exp(-((4.0 - t_ga) / 0.5) ** 2)

    def compute_flux(self, state, t_ga: float) -> Dict[str, float]:
        p = self._parameters
        model = p["growth_model"].value

        # Compute target continental area
        if model < 0.5:
            fraction = 1.0 - t_ga / 4.5
        elif model < 1.5:
            fraction = self._dhuime_curve(t_ga)
        else:
            fraction = self._armstrong_curve(t_ga)

        target_area = p["modern_area"].value * max(0.0, min(1.0, fraction))

        # Relaxation toward target
        d_area = -(state.continental_area - target_area) * 2.0

        # Weathering feedback on CO₂ and nutrients
        weathering = (
            p["weathering_sensitivity"].value
            * state.continental_area / 0.4
            * (state.pCO2 / 0.0004) ** 0.3  # CO₂-weathering feedback
        )
        d_pCO2 = -weathering * 0.0001  # silicate weathering draws down CO₂

        return {
            "continental_area": d_area,
            "pCO2": d_pCO2,
        }
