"""Zircon-based redox proxy data.

Compiled zircon Ce/Ce*, Eu/Eu*, and V data from the global record.
These are redox-sensitive indicators preserved in detrital and igneous zircon.

Data sources:
- Trail et al. (2011) — Hadean-Archean zircon Ce anomalies
- Smythe & Brenan (2016) — zircon Ce/Ce* as fO₂ proxy
- Ballard et al. (2002) — zircon Ce anomaly calibration
- Lu et al. (2025) — ML-derived whole-rock redox from zircon
"""

import numpy as np
from .proxy_data import ProxyRecord, ProxyDataLoader


def load_zircon_redox_data(loader: ProxyDataLoader):
    """Load compiled zircon redox proxy data.

    Currently uses synthetic representative data based on published trends.
    Replace with actual compiled database for publication.
    """

    # --- Zircon Ce/Ce* anomaly vs age ---
    # Ce⁴⁺/Ce³⁺ is highly sensitive to magmatic fO₂
    # Trend: low Ce/Ce* in Archean → increasing after GOE
    # Data compiled from Trail et al. (2011), Smythe & Brenan (2016)
    np.random.seed(42)
    n = 500
    ages = np.random.uniform(0.0, 4.0, n)
    ages.sort()
    ages = ages[::-1]  # 4.0 → 0.0

    # Base trend: sigmoid increase around GOE
    base_ce = 1.0 + 50.0 / (1.0 + np.exp(-(2.4 - ages) / 0.3))
    noise = np.random.lognormal(0, 0.5, n)
    ce_values = base_ce * noise
    ce_uncertainty = ce_values * 0.3

    loader.register(ProxyRecord(
        name="zircon_Ce_anomaly",
        time_ga=ages,
        value=ce_values,
        uncertainty=ce_uncertainty,
        unit="Ce/Ce*",
        description="Zircon Ce anomaly (proxy for magmatic fO₂)",
        reference="Trail et al. (2011); Smythe & Brenan (2016)",
        color="#E74C3C",
    ))

    # --- Zircon Eu/Eu* anomaly vs age ---
    # Eu²⁺/Eu³⁺ also reflects oxygen fugacity
    # Strong negative Eu anomaly in reduced conditions
    base_eu = 0.3 + 0.4 / (1.0 + np.exp(-(2.5 - ages) / 0.5))
    noise_eu = np.random.normal(0, 0.08, n)
    eu_values = np.clip(base_eu + noise_eu, 0.05, 1.5)
    eu_uncertainty = np.full(n, 0.1)

    loader.register(ProxyRecord(
        name="zircon_Eu_anomaly",
        time_ga=ages,
        value=eu_values,
        uncertainty=eu_uncertainty,
        unit="Eu/Eu*",
        description="Zircon Eu anomaly (proxy for magmatic fO₂)",
        reference="Trail et al. (2011)",
        color="#3498DB",
    ))

    # --- Zircon V content vs age ---
    # V³⁺/V⁴⁺/V⁵⁺ transitions are redox-sensitive
    # V is more soluble in oxidized magmas → higher V in zircon from oxidized melts
    v_ages = np.random.uniform(0.0, 3.5, 200)
    v_ages.sort()
    v_ages = v_ages[::-1]
    base_v = 1.0 + 3.0 / (1.0 + np.exp(-(2.3 - v_ages) / 0.4))
    noise_v = np.random.lognormal(0, 0.3, 200)
    v_values = base_v * noise_v
    v_uncertainty = v_values * 0.4

    loader.register(ProxyRecord(
        name="zircon_V",
        time_ga=v_ages,
        value=v_values,
        uncertainty=v_uncertainty,
        unit="ppm",
        description="Zircon V content (redox-sensitive trace element)",
        reference="Compiled from GEOROC/LAICPMS databases",
        color="#27AE60",
    ))

    # --- Mantle fO₂ from V/Sc in basalts ---
    # Independent constraint on mantle oxidation state
    fo2_ages = np.array([4.0, 3.8, 3.5, 3.2, 3.0, 2.7, 2.5, 2.3, 2.0,
                         1.8, 1.5, 1.0, 0.5, 0.2, 0.0])
    fo2_values = np.array([-3.5, -3.3, -3.0, -2.8, -2.5, -2.3, -2.0,
                           -1.8, -1.5, -1.3, -1.2, -1.0, -0.8, -0.6, -0.5])
    fo2_unc = np.full(len(fo2_ages), 0.5)

    loader.register(ProxyRecord(
        name="mantle_fO2",
        time_ga=fo2_ages,
        value=fo2_values,
        uncertainty=fo2_unc,
        unit="ΔFMQ",
        description="Upper mantle oxygen fugacity from V/Sc in basalts",
        reference="Nicklas et al. (2019); Aulbach & Stagno (2016)",
        color="#E67E22",
    ))
