"""Publication-quality figure export for Nature submission."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path


class PublicationPlots:
    """Generate Nature-quality figures with matplotlib."""

    # Nature figure widths: single column = 89mm, double = 183mm
    SINGLE_COL = 89 / 25.4  # inches
    DOUBLE_COL = 183 / 25.4  # inches

    @staticmethod
    def setup_style():
        """Set Nature-compatible matplotlib style."""
        matplotlib.rcParams.update({
            "font.family": "Arial",
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "lines.linewidth": 1.0,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "figure.dpi": 150,
        })

    @staticmethod
    def main_figure(result, proxy_loader=None, save_path=None):
        """Generate the main 6-panel figure for the paper.

        Returns (fig, axes) tuple.
        """
        PublicationPlots.setup_style()

        fig, axes = plt.subplots(3, 2, figsize=(PublicationPlots.DOUBLE_COL, 8))

        time = result.time

        # Color scheme
        c_model = "#2C3E50"
        c_data = "#E74C3C"
        c_goe = "#FADBD8"

        # Panel a: pO₂
        ax = axes[0, 0]
        pO2 = np.clip(result.get_variable("pO2"), 1e-10, 1e2)
        ax.semilogy(time, pO2, color=c_model, linewidth=1.5, zorder=3)
        ax.axvspan(2.45, 2.32, color=c_goe, alpha=0.5, label="GOE")
        ax.axvspan(0.80, 0.54, color="#D5F5E3", alpha=0.5, label="NOE")
        if proxy_loader and "pO2_consensus" in proxy_loader.list_proxies():
            p = proxy_loader.get("pO2_consensus")
            ax.errorbar(p.time_ga, p.value, yerr=p.uncertainty,
                        fmt="o", color=c_data, markersize=3, linewidth=0.5,
                        capsize=2, zorder=2, alpha=0.7)
        ax.set_ylabel("pO₂ (PAL)")
        ax.set_ylim(1e-8, 2)
        ax.set_title("a", loc="left", fontweight="bold")
        ax.legend(fontsize=5, loc="lower left")

        # Panel b: Mantle fO₂
        ax = axes[0, 1]
        fO2 = result.get_variable("fO2_mantle")
        ax.plot(time, fO2, color="#E67E22", linewidth=1.5)
        if proxy_loader and "mantle_fO2" in proxy_loader.list_proxies():
            p = proxy_loader.get("mantle_fO2")
            ax.errorbar(p.time_ga, p.value, yerr=p.uncertainty,
                        fmt="D", color="#E67E22", markersize=3,
                        linewidth=0.5, capsize=2, alpha=0.7)
        ax.set_ylabel("fO₂ (ΔFMQ)")
        ax.set_title("b", loc="left", fontweight="bold")
        ax.axhline(-2, color="gray", linewidth=0.3, linestyle="--")

        # Panel c: Ocean Fe
        ax = axes[1, 0]
        Fe2 = np.clip(result.get_variable("Fe2_ocean"), 1e-15, 1)
        Fe3 = np.clip(result.get_variable("Fe3_ocean"), 1e-15, 1)
        ax.semilogy(time, Fe2, color="#3498DB", linewidth=1.2, label="Fe²⁺")
        ax.semilogy(time, Fe3, color="#E74C3C", linewidth=1.2,
                     linestyle="--", label="Fe³⁺")
        ax.axvspan(2.45, 2.32, color=c_goe, alpha=0.3)
        ax.set_ylabel("Concentration (mol/kg)")
        ax.set_title("c", loc="left", fontweight="bold")
        ax.legend(fontsize=5)

        # Panel d: Sulfur
        ax = axes[1, 1]
        SO4 = np.clip(result.get_variable("SO4_ocean"), 1e-15, 1)
        H2S = np.clip(result.get_variable("H2S_ocean"), 1e-15, 1)
        ax.semilogy(time, SO4, color="#F39C12", linewidth=1.2, label="SO₄²⁻")
        ax.semilogy(time, H2S, color="#8E44AD", linewidth=1.2,
                     linestyle="--", label="H₂S")
        ax.set_ylabel("Concentration (mol/kg)")
        ax.set_title("d", loc="left", fontweight="bold")
        ax.legend(fontsize=5)

        # Panel e: Continental area
        ax = axes[2, 0]
        cont = result.get_variable("continental_area")
        ax.fill_between(time, 0, cont, color="#BDC3C7", alpha=0.5)
        ax.plot(time, cont, color="#7F8C8D", linewidth=1.5)
        if proxy_loader and "continental_growth" in proxy_loader.list_proxies():
            p = proxy_loader.get("continental_growth")
            ax.errorbar(p.time_ga, p.value, yerr=p.uncertainty,
                        fmt="s", color="#2C3E50", markersize=3, capsize=2)
        ax.set_ylabel("Area fraction")
        ax.set_ylim(0, 0.5)
        ax.set_title("e", loc="left", fontweight="bold")

        # Panel f: V / redox proxies
        ax = axes[2, 1]
        V = np.clip(result.get_variable("V_ocean"), 1e-15, 1)
        ax.semilogy(time, V, color="#27AE60", linewidth=1.5, label="V (seawater)")
        ax.set_ylabel("V concentration")
        ax.set_title("f", loc="left", fontweight="bold")

        # Common formatting
        for ax in axes.flat:
            ax.invert_xaxis()
            ax.set_xlabel("Age (Ga)")
            ax.tick_params(direction="in")

        plt.tight_layout()

        if save_path:
            for fmt in ["svg", "pdf"]:
                fig.savefig(f"{save_path}.{fmt}", format=fmt, dpi=300)

        return fig, axes
