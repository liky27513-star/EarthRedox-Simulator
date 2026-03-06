"""Timeline animator — Plotly-based animated time series for Streamlit."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class TimelineAnimator:
    """Creates animated Plotly figures for geological time series."""

    # Nature-quality color palette
    COLORS = {
        "pO2": "#2C3E50",
        "fO2_mantle": "#E67E22",
        "Fe2_ocean": "#3498DB",
        "SO4_ocean": "#F39C12",
        "continental_area": "#95A5A6",
        "V_ocean": "#27AE60",
    }

    @staticmethod
    def create_main_dashboard(result, proxy_loader=None,
                               current_time_ga=None):
        """Create the main multi-panel dashboard figure.

        Args:
            result: SimulationResult
            proxy_loader: ProxyDataLoader with constraint data
            current_time_ga: Optional time cursor position
        """
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                "Atmospheric pO₂ (PAL)",
                "Mantle fO₂ (ΔFMQ)",
                "Ocean Chemistry",
                "Sulfur Cycle",
                "Continental Growth",
                "Vanadium & Redox Proxies",
            ),
            vertical_spacing=0.08,
            horizontal_spacing=0.10,
        )

        time = result.time

        # --- Panel 1: Atmospheric pO₂ ---
        pO2 = result.get_variable("pO2")
        fig.add_trace(go.Scatter(
            x=time, y=np.clip(pO2, 1e-10, 1e2),
            mode="lines", name="pO₂ (model)",
            line=dict(color="#2C3E50", width=3),
        ), row=1, col=1)

        # GOE marker
        fig.add_vrect(x0=2.45, x1=2.32, row=1, col=1,
                       fillcolor="rgba(231,76,60,0.15)", line_width=0,
                       annotation_text="GOE", annotation_position="top left")

        # Proxy data overlay
        if proxy_loader and "pO2_consensus" in proxy_loader.list_proxies():
            proxy = proxy_loader.get("pO2_consensus")
            fig.add_trace(go.Scatter(
                x=proxy.time_ga, y=proxy.value,
                mode="markers", name="pO₂ (data)",
                marker=dict(color="#E74C3C", size=6, opacity=0.6),
                error_y=dict(type="data", array=proxy.uncertainty, visible=True),
            ), row=1, col=1)

        fig.update_yaxes(type="log", row=1, col=1,
                          range=[-8, 0.5], title_text="PAL")

        # --- Panel 2: Mantle fO₂ ---
        fO2 = result.get_variable("fO2_mantle")
        fig.add_trace(go.Scatter(
            x=time, y=fO2,
            mode="lines", name="Mantle fO₂",
            line=dict(color="#E67E22", width=3),
        ), row=1, col=2)

        if proxy_loader and "mantle_fO2" in proxy_loader.list_proxies():
            proxy = proxy_loader.get("mantle_fO2")
            fig.add_trace(go.Scatter(
                x=proxy.time_ga, y=proxy.value,
                mode="markers", name="fO₂ (data)",
                marker=dict(color="#E67E22", size=8, symbol="diamond", opacity=0.7),
                error_y=dict(type="data", array=proxy.uncertainty, visible=True),
            ), row=1, col=2)

        fig.update_yaxes(title_text="ΔFMQ", row=1, col=2)

        # --- Panel 3: Ocean Chemistry ---
        Fe2 = result.get_variable("Fe2_ocean")
        Fe3 = result.get_variable("Fe3_ocean")
        fig.add_trace(go.Scatter(
            x=time, y=np.clip(Fe2, 1e-15, 1),
            mode="lines", name="Fe²⁺",
            line=dict(color="#3498DB", width=2),
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=time, y=np.clip(Fe3, 1e-15, 1),
            mode="lines", name="Fe³⁺",
            line=dict(color="#E74C3C", width=2, dash="dash"),
        ), row=2, col=1)
        fig.update_yaxes(type="log", title_text="mol/kg", row=2, col=1)

        # BIF overlay
        if proxy_loader and "BIF_frequency" in proxy_loader.list_proxies():
            bif = proxy_loader.get("BIF_frequency")
            fig.add_trace(go.Bar(
                x=bif.time_ga, y=bif.value / 100.0 * Fe2.max(),
                name="BIF occurrence",
                marker_color="rgba(211,84,0,0.3)",
                width=0.05,
            ), row=2, col=1)

        # --- Panel 4: Sulfur Cycle ---
        SO4 = result.get_variable("SO4_ocean")
        H2S = result.get_variable("H2S_ocean")
        fig.add_trace(go.Scatter(
            x=time, y=np.clip(SO4, 1e-15, 1),
            mode="lines", name="SO₄²⁻",
            line=dict(color="#F39C12", width=2),
        ), row=2, col=2)
        fig.add_trace(go.Scatter(
            x=time, y=np.clip(H2S, 1e-15, 1),
            mode="lines", name="H₂S",
            line=dict(color="#8E44AD", width=2, dash="dash"),
        ), row=2, col=2)

        # MIF-S overlay
        if proxy_loader and "MIF_S" in proxy_loader.list_proxies():
            mifs = proxy_loader.get("MIF_S")
            fig.add_trace(go.Scatter(
                x=mifs.time_ga, y=mifs.value / mifs.value.max() * SO4.max(),
                mode="markers+lines", name="MIF-S",
                line=dict(color="#8E44AD", width=1, dash="dot"),
                marker=dict(size=5),
            ), row=2, col=2)

        fig.update_yaxes(type="log", title_text="mol/kg", row=2, col=2)

        # --- Panel 5: Continental Growth ---
        cont = result.get_variable("continental_area")
        fig.add_trace(go.Scatter(
            x=time, y=cont,
            mode="lines", name="Continental area",
            line=dict(color="#95A5A6", width=3),
            fill="tozeroy", fillcolor="rgba(149,165,166,0.2)",
        ), row=3, col=1)

        if proxy_loader and "continental_growth" in proxy_loader.list_proxies():
            cc = proxy_loader.get("continental_growth")
            fig.add_trace(go.Scatter(
                x=cc.time_ga, y=cc.value,
                mode="markers", name="Cont. growth (data)",
                marker=dict(color="#7F8C8D", size=8, symbol="square"),
                error_y=dict(type="data", array=cc.uncertainty, visible=True),
            ), row=3, col=1)

        fig.update_yaxes(title_text="Area fraction", range=[0, 0.5], row=3, col=1)

        # --- Panel 6: Vanadium / Redox Proxies ---
        V = result.get_variable("V_ocean")
        fig.add_trace(go.Scatter(
            x=time, y=np.clip(V, 1e-15, 1),
            mode="lines", name="V (seawater)",
            line=dict(color="#27AE60", width=2),
        ), row=3, col=2)

        if proxy_loader and "zircon_Ce_anomaly" in proxy_loader.list_proxies():
            ce = proxy_loader.get("zircon_Ce_anomaly").bin_average(0.2)
            # Normalize Ce/Ce* to V scale for overlay
            fig.add_trace(go.Scatter(
                x=ce.time_ga,
                y=ce.value / ce.value.max() * V.max(),
                mode="markers", name="Zircon Ce/Ce* (binned)",
                marker=dict(color="#E74C3C", size=6, opacity=0.5),
            ), row=3, col=2)

        fig.update_yaxes(type="log", title_text="mol/kg", row=3, col=2)

        # --- Time cursor ---
        if current_time_ga is not None:
            for r in range(1, 4):
                for c in range(1, 3):
                    fig.add_vline(
                        x=current_time_ga, row=r, col=c,
                        line=dict(color="red", width=2, dash="dash"),
                    )

        # --- Global layout ---
        fig.update_xaxes(autorange="reversed", title_text="Age (Ga)")
        fig.update_layout(
            height=900,
            showlegend=True,
            legend=dict(
                orientation="h", yanchor="bottom", y=-0.08,
                xanchor="center", x=0.5, font_size=10,
            ),
            template="plotly_white",
            font=dict(family="Arial", size=12),
            margin=dict(l=60, r=20, t=40, b=60),
        )

        return fig

    @staticmethod
    def create_animation_frames(result, proxy_loader=None, n_frames=100):
        """Create animation frames for time-lapse playback.

        Returns a Plotly figure with animation frames.
        """
        time = result.time
        frame_indices = np.linspace(0, len(time) - 1, n_frames, dtype=int)

        pO2 = result.get_variable("pO2")

        # Base figure
        fig = go.Figure()

        # Full trace (background)
        fig.add_trace(go.Scatter(
            x=time, y=np.clip(pO2, 1e-10, 1e2),
            mode="lines", name="pO₂",
            line=dict(color="rgba(44,62,80,0.2)", width=1),
        ))

        # Animated trace
        fig.add_trace(go.Scatter(
            x=time[:frame_indices[0]+1],
            y=np.clip(pO2[:frame_indices[0]+1], 1e-10, 1e2),
            mode="lines", name="pO₂ (evolving)",
            line=dict(color="#2C3E50", width=3),
        ))

        # Proxy data
        if proxy_loader and "pO2_consensus" in proxy_loader.list_proxies():
            proxy = proxy_loader.get("pO2_consensus")
            fig.add_trace(go.Scatter(
                x=proxy.time_ga, y=proxy.value,
                mode="markers", name="Proxy data",
                marker=dict(color="#E74C3C", size=8, opacity=0.6),
            ))

        # Frames
        frames = []
        for idx in frame_indices:
            frame = go.Frame(
                data=[
                    go.Scatter(
                        x=time, y=np.clip(pO2, 1e-10, 1e2),
                        line=dict(color="rgba(44,62,80,0.2)", width=1),
                    ),
                    go.Scatter(
                        x=time[:idx+1],
                        y=np.clip(pO2[:idx+1], 1e-10, 1e2),
                        line=dict(color="#2C3E50", width=3),
                    ),
                ],
                name=f"{time[idx]:.2f} Ga",
            )
            frames.append(frame)

        fig.frames = frames

        # Animation controls
        fig.update_layout(
            updatemenus=[dict(
                type="buttons",
                showactive=False,
                y=1.15, x=0.5, xanchor="center",
                buttons=[
                    dict(label="▶ Play",
                         method="animate",
                         args=[None, {"frame": {"duration": 50, "redraw": True},
                                      "fromcurrent": True}]),
                    dict(label="⏸ Pause",
                         method="animate",
                         args=[[None], {"frame": {"duration": 0, "redraw": False},
                                        "mode": "immediate"}]),
                ],
            )],
            sliders=[dict(
                active=0,
                steps=[dict(args=[[f.name], {"frame": {"duration": 0, "redraw": True},
                                              "mode": "immediate"}],
                            method="animate", label=f.name)
                       for f in frames],
                x=0.05, len=0.9,
                xanchor="left", y=-0.05,
                currentvalue=dict(prefix="Time: ", visible=True),
                transition=dict(duration=0),
            )],
            yaxis_type="log",
            yaxis_range=[-8, 0.5],
            xaxis_autorange="reversed",
            xaxis_title="Age (Ga)",
            yaxis_title="pO₂ (PAL)",
            template="plotly_white",
            height=500,
            font=dict(family="Arial", size=13),
        )

        return fig
