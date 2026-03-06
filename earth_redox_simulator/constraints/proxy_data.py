"""Proxy data loader — unified interface for all geological constraint data."""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


@dataclass
class ProxyRecord:
    """A single proxy time series with uncertainties."""
    name: str
    time_ga: np.ndarray        # Age in Ga
    value: np.ndarray          # Proxy value
    uncertainty: np.ndarray    # 1-sigma uncertainty
    unit: str = ""
    description: str = ""
    reference: str = ""
    color: str = "#333333"

    def in_range(self, t_min: float, t_max: float) -> "ProxyRecord":
        """Filter to time range."""
        mask = (self.time_ga >= t_min) & (self.time_ga <= t_max)
        return ProxyRecord(
            name=self.name,
            time_ga=self.time_ga[mask],
            value=self.value[mask],
            uncertainty=self.uncertainty[mask],
            unit=self.unit,
            description=self.description,
            reference=self.reference,
            color=self.color,
        )

    def bin_average(self, bin_width_ga: float = 0.1) -> "ProxyRecord":
        """Bin-average the data."""
        bins = np.arange(0, 4.5, bin_width_ga)
        indices = np.digitize(self.time_ga, bins)
        t_avg, v_avg, u_avg = [], [], []
        for i in range(1, len(bins)):
            mask = indices == i
            if np.sum(mask) > 0:
                t_avg.append(np.mean(self.time_ga[mask]))
                v_avg.append(np.mean(self.value[mask]))
                u_avg.append(np.std(self.value[mask]) / np.sqrt(np.sum(mask)))
        return ProxyRecord(
            name=self.name,
            time_ga=np.array(t_avg),
            value=np.array(v_avg),
            uncertainty=np.array(u_avg),
            unit=self.unit, description=self.description,
            reference=self.reference, color=self.color,
        )


class ProxyDataLoader:
    """Central loader for all geological proxy data."""

    def __init__(self, data_dir: Optional[str] = None):
        if data_dir is None:
            self.data_dir = Path(__file__).parent.parent / "data"
        else:
            self.data_dir = Path(data_dir)
        self._records: dict = {}

    def register(self, record: ProxyRecord):
        """Register a proxy record."""
        self._records[record.name] = record

    def get(self, name: str) -> ProxyRecord:
        return self._records[name]

    def list_proxies(self) -> List[str]:
        return list(self._records.keys())

    def compute_misfit(self, name: str, model_time: np.ndarray,
                       model_values: np.ndarray) -> float:
        """Compute chi-squared misfit between model and proxy data."""
        record = self._records[name]
        # Interpolate model to proxy data times
        model_interp = np.interp(record.time_ga, model_time[::-1],
                                  model_values[::-1])
        residuals = (record.value - model_interp) / np.maximum(
            record.uncertainty, 1e-10
        )
        return float(np.mean(residuals**2))
