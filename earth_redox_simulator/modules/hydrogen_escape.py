"""M6: Hydrogen Escape Module.

Hydrogen escape to space is a net oxidation mechanism for the Earth.
When H₂ escapes, the oxygen that was bonded to H is left behind,
representing an irreversible oxidation of the planet.

Key references:
- Catling et al. (2001) Biogenic methane, hydrogen escape, and the irreversible
  oxidation of early Earth
- Zahnle et al. (2013) The rise of oxygen and the hydrogen hourglass
"""

import numpy as np
from typing import Dict
from .base_module import BaseModule, Parameter


class HydrogenEscape(BaseModule):

    @property
    def name(self) -> str:
        return "hydrogen_escape"

    @property
    def display_name(self) -> str:
        return "Hydrogen Escape"

    @property
    def description(self) -> str:
        return ("H₂ escape to space is an irreversible oxidation mechanism. "
                "Each escaped H₂ leaves behind one O atom, "
                "net oxidizing the planet.")

    @property
    def color(self) -> str:
        return "#3498DB"

    def _init_parameters(self):
        self._parameters = {
            "escape_efficiency": Parameter(
                value=1.0, min_val=0.1, max_val=5.0,
                description="H escape efficiency factor",
                unit="x",
            ),
            "diffusion_limited_flux": Parameter(
                value=2.5e12, min_val=1e11, max_val=1e13,
                description="Diffusion-limited H escape flux",
                unit="mol/yr", log_scale=True,
            ),
            "CH4_photolysis_factor": Parameter(
                value=1.0, min_val=0.0, max_val=3.0,
                description="CH₄ photolysis contribution to H escape",
                unit="x",
            ),
        }

    def compute_flux(self, state, t_ga: float) -> Dict[str, float]:
        p = self._parameters

        # H escape is diffusion-limited at the homopause
        # Scales with total H mixing ratio (H₂ + 2×CH₄ in stratosphere)
        total_H = min(
            state.pH2 + 2.0 * state.pCH4 * p["CH4_photolysis_factor"].value,
            0.1,  # cap at reasonable atmospheric mixing ratio
        )

        # Diffusion-limited escape (Hunten, 1973)
        escape_flux = (
            p["diffusion_limited_flux"].value
            * p["escape_efficiency"].value
            * max(total_H, 0.0) / 1e-3  # normalize to reference mixing ratio
        )

        # Cap escape flux to prevent numerical overflow
        escape_flux = min(escape_flux, 1e14)

        # UV flux was higher on early Earth (younger Sun, more EUV)
        uv_enhancement = 1.0 + 2.0 * (t_ga / 4.0)  # ~3x at 4 Ga
        escape_flux *= uv_enhancement

        # Net oxidation: each H₂ that escapes = 0.5 O₂ equivalent
        O2_atm = 3.7e19
        pO2_change = 0.5 * escape_flux * 1e9 / O2_atm * 1e-3  # scale for stability

        # H₂ and CH₄ loss (proportional to their contribution)
        h2_fraction = state.pH2 / max(total_H, 1e-20)
        h2_fraction = min(max(h2_fraction, 0.0), 1.0)
        pH2_change = -escape_flux * 1e9 * h2_fraction / O2_atm * 1e-3
        pCH4_change = -escape_flux * 1e9 * (1.0 - h2_fraction) * 0.5 / O2_atm * 1e-3

        return {
            "pO2": pO2_change,
            "pH2": pH2_change,
            "pCH4": pCH4_change,
        }
