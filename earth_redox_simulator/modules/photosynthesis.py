"""M2: Oxygenic Photosynthesis Module.

Cyanobacteria produce O₂ via oxygenic photosynthesis.
The timing of the origin and proliferation of cyanobacteria is debated.
Gross O₂ production is partially offset by respiration and oxidation reactions.

Key references:
- Krissansen-Totton et al. (2018) A statistical analysis of the carbon isotope record
- Lyons et al. (2014) The rise of oxygen in Earth's early ocean and atmosphere
"""

import numpy as np
from typing import Dict
from .base_module import BaseModule, Parameter


class Photosynthesis(BaseModule):

    @property
    def name(self) -> str:
        return "photosynthesis"

    @property
    def display_name(self) -> str:
        return "Oxygenic Photosynthesis"

    @property
    def description(self) -> str:
        return ("Cyanobacterial oxygenic photosynthesis produces O₂. "
                "CO₂ + H₂O → CH₂O + O₂. Net O₂ accumulation depends on "
                "organic carbon burial fraction.")

    @property
    def color(self) -> str:
        return "#27AE60"

    def _init_parameters(self):
        self._parameters = {
            "origin_time": Parameter(
                value=3.0, min_val=3.5, max_val=2.5,
                description="Time of origin of oxygenic photosynthesis",
                unit="Ga",
            ),
            "ramp_duration": Parameter(
                value=0.5, min_val=0.1, max_val=1.5,
                description="Time for photosynthesis to ramp up to full capacity",
                unit="Ga",
            ),
            "max_gross_O2": Parameter(
                value=3e13, min_val=1e12, max_val=1e14,
                description="Maximum gross O₂ production rate",
                unit="mol/yr", log_scale=True,
            ),
            "nutrient_limitation": Parameter(
                value=0.3, min_val=0.1, max_val=1.0,
                description="Nutrient availability factor (P, Fe limitation)",
                unit="",
            ),
        }

    def compute_flux(self, state, t_ga: float) -> Dict[str, float]:
        p = self._parameters
        origin = p["origin_time"].value
        ramp = p["ramp_duration"].value
        max_O2 = p["max_gross_O2"].value

        # Sigmoid ramp-up of photosynthesis after origin
        # t_ga decreases from 4.0 to 0.0, so photosynthesis starts when t_ga < origin
        if t_ga > origin:
            activity = 0.0
        else:
            x = (origin - t_ga) / ramp
            activity = x / (1.0 + x)  # Hyperbolic saturation

        # Nutrient limitation scales with continental area (P from weathering)
        nutrient_factor = (
            p["nutrient_limitation"].value
            + (1.0 - p["nutrient_limitation"].value) * state.continental_area / 0.4
        )

        # Gross O₂ production (mol/yr)
        gross_O2 = max_O2 * activity * nutrient_factor

        # Convert to PAL/Ga rate
        # 1 PAL = 3.7e19 mol O₂ in atmosphere
        # Flux (mol/yr) * (1e9 yr/Ga) / (mol/PAL) = PAL/Ga
        # But we need to account for the fact that ODE integrates over Ga
        # So the rate should be reasonable for Ga-scale integration
        O2_atm = 3.7e19
        pO2_change = gross_O2 * 1e9 / O2_atm * 1e-3  # scale factor for stability

        # CO₂ consumption (CO₂ + H₂O → CH₂O + O₂)
        pCO2_change = -gross_O2 * 1e9 * 4.4e-5 / 1e20 * 1e-3

        return {
            "pO2": pO2_change,
            "pCO2": pCO2_change,
            "organic_C_burial": gross_O2 * 0.2,  # ~20% of gross production buried
        }
