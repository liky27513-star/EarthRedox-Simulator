"""M4: Mantle Oxidation Module.

The mantle's oxygen fugacity has evolved over Earth history.
Evidence from V/Sc in basalts and Ce anomalies in zircon suggest
the mantle has oxidized by ~1-2 log units since the Archean.

Key references:
- Trail et al. (2011) The oxidation state of Hadean magmas
- Aulbach & Stagno (2016) Evidence for a reducing Archean ambient mantle
- Nicklas et al. (2019) Secular mantle oxidation across the Archean-Proterozoic boundary
"""

import numpy as np
from typing import Dict
from .base_module import BaseModule, Parameter


class MantleOxidation(BaseModule):

    @property
    def name(self) -> str:
        return "mantle_oxidation"

    @property
    def display_name(self) -> str:
        return "Mantle Oxidation"

    @property
    def description(self) -> str:
        return ("Progressive oxidation of the upper mantle over Earth history. "
                "Driven by loss of reduced species to the core and subduction "
                "of oxidized surface materials.")

    @property
    def color(self) -> str:
        return "#E67E22"

    def _init_parameters(self):
        self._parameters = {
            "archean_fO2": Parameter(
                value=-3.5, min_val=-5.0, max_val=-2.0,
                description="Initial Archean upper mantle fO₂",
                unit="ΔFMQ",
            ),
            "modern_fO2": Parameter(
                value=-0.5, min_val=-2.0, max_val=1.0,
                description="Present-day upper mantle fO₂",
                unit="ΔFMQ",
            ),
            "oxidation_onset": Parameter(
                value=3.0, min_val=4.0, max_val=2.0,
                description="Time when mantle oxidation accelerates",
                unit="Ga",
            ),
            "subduction_recycling": Parameter(
                value=0.5, min_val=0.0, max_val=1.0,
                description="Efficiency of oxidized material recycling into mantle",
                unit="",
            ),
        }

    def compute_flux(self, state, t_ga: float) -> Dict[str, float]:
        p = self._parameters

        archean = p["archean_fO2"].value
        modern = p["modern_fO2"].value
        onset = p["oxidation_onset"].value

        # Baseline secular trend: logistic curve
        if t_ga > onset:
            target_fO2 = archean
        else:
            progress = (onset - t_ga) / onset
            target_fO2 = archean + (modern - archean) * progress**1.5

        # Relaxation toward target (not instantaneous)
        relaxation_rate = 0.5  # per Ga
        dfO2_dt = -(state.fO2_mantle - target_fO2) * relaxation_rate

        # Subduction of oxidized surface material accelerates oxidation
        subduction_boost = (
            p["subduction_recycling"].value
            * state.pO2 * 0.1  # More surface O₂ → more oxidized subducted material
            * state.continental_area / 0.4  # More continents → more subduction zones
        )
        dfO2_dt += subduction_boost

        return {
            "fO2_mantle": dfO2_dt,
        }
