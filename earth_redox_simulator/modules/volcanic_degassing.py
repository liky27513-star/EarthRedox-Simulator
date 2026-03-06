"""M1: Volcanic Degassing Module.

Volcanic gases (H₂, SO₂, H₂S, CO) consume atmospheric O₂.
Early Earth had more reducing volcanic emissions due to a more reduced mantle.
As the mantle oxidized over time, volcanic gases became less reducing.

Key references:
- Kasting (1993) Earth's early atmosphere, Science
- Holland (2002) Volcanic gases, black smokers and the GOE
- Gaillard et al. (2011) Atmospheric oxygenation caused by a change in volcanic degassing
"""

import numpy as np
from typing import Dict
from .base_module import BaseModule, Parameter


class VolcanicDegassing(BaseModule):

    @property
    def name(self) -> str:
        return "volcanic_degassing"

    @property
    def display_name(self) -> str:
        return "Volcanic Degassing"

    @property
    def description(self) -> str:
        return ("Reducing volcanic gases (H₂, SO₂, H₂S) act as an O₂ sink. "
                "Flux depends on mantle redox state and volcanic activity rate.")

    @property
    def color(self) -> str:
        return "#E74C3C"

    def _init_parameters(self):
        self._parameters = {
            "base_H2_flux": Parameter(
                value=2e12, min_val=1e11, max_val=1e13,
                description="Present-day H₂ volcanic flux",
                unit="mol/yr", log_scale=True,
            ),
            "base_SO2_flux": Parameter(
                value=5e11, min_val=1e10, max_val=5e12,
                description="Present-day SO₂ volcanic flux",
                unit="mol/yr", log_scale=True,
            ),
            "archean_enhancement": Parameter(
                value=2.5, min_val=1.0, max_val=5.0,
                description="Enhancement factor for Archean volcanic rate vs present",
                unit="x",
            ),
            "mantle_coupling": Parameter(
                value=0.5, min_val=0.0, max_val=1.5,
                description="Sensitivity of gas redox to mantle fO₂",
                unit="",
            ),
        }

    def compute_flux(self, state, t_ga: float) -> Dict[str, float]:
        p = self._parameters

        # Volcanic activity decays roughly as heat production (radioactive decay)
        # ~2.5x higher at 4 Ga, ~1x at present
        archean_enh = p["archean_enhancement"].value
        volcanic_rate = 1.0 + (archean_enh - 1.0) * (t_ga / 4.0)

        # Reducing power of volcanic gases depends on mantle fO₂
        # More reduced mantle → more H₂ relative to H₂O in volcanic gas
        mantle_redox_factor = np.exp(
            -p["mantle_coupling"].value * (state.fO2_mantle + 2.0)
        )

        # H₂ flux consumes O₂: H₂ + 0.5 O₂ → H₂O
        H2_flux = p["base_H2_flux"].value * volcanic_rate * mantle_redox_factor

        # SO₂ itself is an intermediate, but reduced S species consume O₂
        SO2_flux = p["base_SO2_flux"].value * volcanic_rate * mantle_redox_factor * 0.5

        # Total O₂ consumption (mol O₂/yr)
        total_O2_sink = (0.5 * H2_flux + SO2_flux)

        # Convert to PAL/Ga rate with scaling factor
        O2_atm = 3.7e19
        pO2_change_per_ga = -total_O2_sink * 1e9 / O2_atm * 1e-3  # scale for stability

        return {
            "pO2": pO2_change_per_ga,
            "pH2": H2_flux * 1e9 * 0.01 / O2_atm * 1e-3,  # small feedback
        }
