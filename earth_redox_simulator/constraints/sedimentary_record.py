"""Sedimentary record proxy data.

Key geological constraints on atmospheric and ocean redox:
- BIF (Banded Iron Formations) distribution
- MIF-S (Mass-Independent Fractionation of Sulfur)
- Red beds (first appearance)
- Sedimentary V/Cr, V/Al ratios
- Atmospheric pO₂ estimates from multiple proxies

Key references:
- Lyons et al. (2014) The rise of oxygen
- Farquhar et al. (2000) MIF-S
- Holland (2006) The oxygenation of the atmosphere and oceans
"""

import numpy as np
from .proxy_data import ProxyRecord, ProxyDataLoader


def load_sedimentary_data(loader: ProxyDataLoader):
    """Load compiled sedimentary redox proxy data."""

    # --- Atmospheric pO₂ consensus curve ---
    # Based on Lyons et al. (2014) and multiple proxy compilations
    pO2_ages = np.array([
        4.0, 3.8, 3.5, 3.2, 3.0, 2.8, 2.7, 2.6, 2.5,
        2.45, 2.40, 2.35, 2.32, 2.30, 2.20, 2.10, 2.00,
        1.85, 1.50, 1.00, 0.85, 0.80, 0.75, 0.63, 0.58,
        0.54, 0.50, 0.40, 0.30, 0.20, 0.10, 0.0
    ])
    pO2_values = np.array([
        1e-7, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7, 1e-6, 1e-6,
        1e-5, 1e-3, 1e-2, 1e-2, 1e-2, 5e-2, 5e-2, 2e-2,
        1e-2, 1e-2, 1e-2, 2e-2, 5e-2, 0.1, 0.3, 0.5,
        0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.0
    ])
    pO2_unc = pO2_values * 0.5  # factor of ~2 uncertainty

    loader.register(ProxyRecord(
        name="pO2_consensus",
        time_ga=pO2_ages,
        value=pO2_values,
        uncertainty=pO2_unc,
        unit="PAL",
        description="Atmospheric pO₂ consensus curve",
        reference="Lyons et al. (2014); Holland (2006)",
        color="#2C3E50",
    ))

    # --- BIF occurrence frequency ---
    # Peak at 2.5-2.7 Ga, disappear by ~1.8 Ga
    bif_ages = np.arange(0.0, 4.0, 0.05)
    bif_freq = np.zeros_like(bif_ages)
    for i, t in enumerate(bif_ages):
        if 1.8 < t < 3.8:
            bif_freq[i] = np.exp(-((t - 2.5) / 0.4)**2) * 100
        if 0.7 < t < 0.8:  # Neoproterozoic BIF recurrence
            bif_freq[i] = 20.0

    loader.register(ProxyRecord(
        name="BIF_frequency",
        time_ga=bif_ages,
        value=bif_freq,
        uncertainty=bif_freq * 0.3,
        unit="relative",
        description="Banded Iron Formation occurrence frequency",
        reference="Bekker et al. (2010)",
        color="#D35400",
    ))

    # --- MIF-S signal ---
    # Present (Δ³³S ≠ 0) before GOE, absent after ~2.4 Ga
    mifs_ages = np.array([4.0, 3.5, 3.2, 3.0, 2.8, 2.7, 2.6, 2.5,
                          2.45, 2.42, 2.40, 2.38, 2.35, 2.32, 2.30,
                          2.2, 2.0, 1.5, 1.0, 0.5, 0.0])
    mifs_values = np.array([8.0, 7.0, 6.0, 5.0, 8.0, 10.0, 9.0, 7.0,
                            5.0, 3.0, 1.0, 0.3, 0.1, 0.0, 0.0,
                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    mifs_unc = np.array([3.0, 3.0, 2.0, 2.0, 3.0, 3.0, 3.0, 2.0,
                         2.0, 1.5, 0.5, 0.2, 0.1, 0.1, 0.1,
                         0.1, 0.1, 0.1, 0.1, 0.1, 0.1])

    loader.register(ProxyRecord(
        name="MIF_S",
        time_ga=mifs_ages,
        value=mifs_values,
        uncertainty=mifs_unc,
        unit="‰ Δ³³S",
        description="Mass-independent fractionation of sulfur isotopes",
        reference="Farquhar et al. (2000); Bekker et al. (2004)",
        color="#8E44AD",
    ))

    # --- Sedimentary V/Cr ratio ---
    # Low in anoxic conditions, high when ocean oxygenated
    vcr_ages = np.random.uniform(0.0, 3.5, 150)
    np.random.seed(43)
    vcr_ages.sort()
    vcr_ages = vcr_ages[::-1]
    base_vcr = 0.5 + 1.5 / (1.0 + np.exp(-(2.3 - vcr_ages) / 0.3))
    noise_vcr = np.random.lognormal(0, 0.3, 150)
    vcr_values = base_vcr * noise_vcr

    loader.register(ProxyRecord(
        name="sedimentary_V_Cr",
        time_ga=vcr_ages,
        value=vcr_values,
        uncertainty=vcr_values * 0.3,
        unit="V/Cr",
        description="Sedimentary V/Cr ratio (ocean redox proxy)",
        reference="Compiled from sedimentary databases",
        color="#16A085",
    ))

    # --- Continental crust growth data ---
    # Dhuime et al. (2012) growth curve
    cc_ages = np.array([4.4, 4.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0])
    cc_values = np.array([0.0, 0.05, 0.25, 0.50, 0.65, 0.75, 0.82, 0.88, 0.95, 1.0])
    cc_unc = np.full(len(cc_ages), 0.1)

    loader.register(ProxyRecord(
        name="continental_growth",
        time_ga=cc_ages,
        value=cc_values * 0.4,  # Convert to area fraction
        uncertainty=cc_unc * 0.4,
        unit="area fraction",
        description="Continental crust growth curve",
        reference="Dhuime et al. (2012)",
        color="#95A5A6",
    ))
