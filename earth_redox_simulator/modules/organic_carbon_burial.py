"""M3: Organic Carbon Burial Module.

Burial of organic carbon represents net O₂ gain for the atmosphere.
When photosynthesis produces CH₂O + O₂, the O₂ is only permanently gained
if the organic carbon is buried rather than re-oxidized.

Key references:
- Des Marais et al. (1992) Carbon isotope evidence for the stepwise oxidation
- Berner (2006) GEOCARBSULF
"""

import numpy as np
from typing import Dict
from .base_module import BaseModule, Parameter


class OrganicCarbonBurial(BaseModule):

    @property
    def name(self) -> str:
        return "organic_carbon_burial"

    @property
    def display_name(self) -> str:
        return "Organic Carbon Burial"

    @property
    def description(self) -> str:
        return ("Burial of organic carbon in sediments represents permanent "
                "O₂ gain. Higher burial efficiency = faster oxygenation.")

    @property
    def color(self) -> str:
        return "#8B4513"

    def _init_parameters(self):
        self._parameters = {
            "burial_fraction": Parameter(
                value=0.2, min_val=0.01, max_val=0.5,
                description="Fraction of total primary production buried as organic C",
                unit="",
            ),
            "continental_shelf_factor": Parameter(
                value=1.5, min_val=0.5, max_val=3.0,
                description="Enhancement of burial on continental shelves",
                unit="x",
            ),
            "anoxia_enhancement": Parameter(
                value=2.0, min_val=1.0, max_val=5.0,
                description="Burial enhancement under anoxic bottom waters",
                unit="x",
            ),
        }

    def compute_flux(self, state, t_ga: float) -> Dict[str, float]:
        p = self._parameters

        # Base burial rate scales with organic C production
        base_burial = state.organic_C_burial * p["burial_fraction"].value

        # Continental shelf area enhances burial
        shelf_factor = 1.0 + (p["continental_shelf_factor"].value - 1.0) * (
            state.continental_area / 0.4
        )

        # Anoxic oceans enhance organic C preservation
        # When pO₂ is very low → more anoxic bottom water → better preservation
        anoxia_factor = 1.0 + (p["anoxia_enhancement"].value - 1.0) * np.exp(
            -state.pO2 * 10.0
        )

        net_burial = base_burial * shelf_factor * anoxia_factor

        # Each mol of buried organic C = 1 mol O₂ permanently in atmosphere
        O2_atm = 3.7e19
        pO2_change = net_burial * 1e9 / O2_atm * 1e-3  # scale for stability

        return {
            "pO2": pO2_change,
            "organic_C_burial": net_burial * 0.01,  # slow self-feedback
        }
