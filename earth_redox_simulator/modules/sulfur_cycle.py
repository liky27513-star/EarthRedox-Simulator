"""M7: Sulfur Cycle Module.

The sulfur cycle is a major redox buffer in the Earth system.
S²⁻ ↔ SO₄²⁻ transitions are linked to atmospheric O₂ levels.
Mass-independent fractionation of sulfur isotopes (MIF-S) is a key
proxy for the GOE — MIF-S disappears when pO₂ > ~10⁻⁵ PAL.

Key references:
- Claire et al. (2006) Biogeochemical modelling of the rise in atmospheric oxygen
- Johnston (2011) Multiple sulfur isotopes and the evolution of Earth's surface sulfur cycle
- Farquhar et al. (2000) Atmospheric influence of Earth's earliest sulfur cycle
"""

import numpy as np
from typing import Dict
from .base_module import BaseModule, Parameter


class SulfurCycle(BaseModule):

    @property
    def name(self) -> str:
        return "sulfur_cycle"

    @property
    def display_name(self) -> str:
        return "Sulfur Cycle"

    @property
    def description(self) -> str:
        return ("Sulfate-sulfide cycling buffers ocean/atmosphere redox. "
                "Pyrite burial is an O₂ source; pyrite weathering is a sink. "
                "MIF-S disappears at pO₂ > 10⁻⁵ PAL.")

    @property
    def color(self) -> str:
        return "#F39C12"

    def _init_parameters(self):
        self._parameters = {
            "volcanic_S_flux": Parameter(
                value=1e12, min_val=1e10, max_val=1e13,
                description="Volcanic sulfur input to ocean",
                unit="mol/yr", log_scale=True,
            ),
            "pyrite_burial_rate": Parameter(
                value=5e11, min_val=1e10, max_val=5e12,
                description="Base pyrite burial rate",
                unit="mol/yr", log_scale=True,
            ),
            "sulfate_reduction_rate": Parameter(
                value=1.0, min_val=0.1, max_val=5.0,
                description="Microbial sulfate reduction efficiency",
                unit="x",
            ),
            "MIF_S_threshold": Parameter(
                value=1e-5, min_val=1e-7, max_val=1e-3,
                description="pO₂ threshold for MIF-S disappearance",
                unit="PAL", log_scale=True,
            ),
        }

    def compute_flux(self, state, t_ga: float) -> Dict[str, float]:
        p = self._parameters

        # Volcanic S input (reduced: H₂S)
        volcanic_enhancement = 1.0 + 2.0 * (t_ga / 4.0)
        S_input = p["volcanic_S_flux"].value * volcanic_enhancement

        # Pyrite burial: FeS₂ burial = net O₂ source
        # 2Fe₂O₃ + 8SO₄²⁻ + 16H⁺ → 4FeS₂ + 15O₂ + 8H₂O (simplified)
        # Enhanced under anoxic conditions
        anoxia_factor = 1.0 + 2.0 * np.exp(-state.pO2 * 100.0)
        pyrite_burial = p["pyrite_burial_rate"].value * anoxia_factor

        # Pyrite weathering on land: O₂ sink
        # 4FeS₂ + 15O₂ + 8H₂O → 2Fe₂O₃ + 8SO₄²⁻ + 16H⁺
        pyrite_weathering = (
            pyrite_burial * 0.5
            * state.continental_area / 0.4
            * min(state.pO2, 1.0)  # needs O₂ for oxidative weathering
        )

        # Net sulfur cycle O₂ budget
        O2_atm = 3.7e19
        # Pyrite burial is a net O₂ source, weathering is a sink
        net_O2 = (pyrite_burial * 3.75 - pyrite_weathering * 3.75) * 1e9 / O2_atm * 1e-3  # scale for stability

        # Sulfate ocean budget
        d_SO4 = (pyrite_weathering - pyrite_burial * p["sulfate_reduction_rate"].value
                 + S_input * 0.1) * 1e9 * 1e-20

        d_H2S = (S_input - pyrite_burial) * 1e9 * 1e-20

        return {
            "pO2": net_O2,
            "SO4_ocean": d_SO4,
            "H2S_ocean": d_H2S,
        }
