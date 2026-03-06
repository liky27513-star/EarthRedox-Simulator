"""
EarthRedox Simulator — Interactive Early Earth Redox Evolution Modeler

A modular simulation framework for studying atmospheric oxygen evolution
through Earth history. Toggle hypothesis modules on/off, adjust parameters,
and compare model predictions with geological proxy data in real time.

Run with: streamlit run app.py
"""

import sys
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
import numpy as np

from core.engine import SimulationEngine
from core.time_config import TimeConfig
from core.earth_system import EarthSystemState
from modules import ALL_MODULES
from constraints.proxy_data import ProxyDataLoader
from constraints.zircon_redox import load_zircon_redox_data
from constraints.sedimentary_record import load_sedimentary_data
from visualization.timeline_animator import TimelineAnimator
from visualization.dashboard import Dashboard
from visualization.publication_plots import PublicationPlots

# ── Page config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EarthRedox Simulator",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🌍 EarthRedox Simulator")
st.caption(
    "Modular simulation of early Earth atmospheric oxygen evolution | "
    "Toggle hypotheses, adjust parameters, compare with geological data"
)


# ── Initialize session state ────────────────────────────────────────────
@st.cache_resource
def init_proxy_data():
    """Load all proxy/constraint data (cached)."""
    loader = ProxyDataLoader()
    load_zircon_redox_data(loader)
    load_sedimentary_data(loader)
    return loader


# Use session state for modules to avoid caching issues
if "modules" not in st.session_state:
    st.session_state.modules = [cls() for cls in ALL_MODULES]

modules = st.session_state.modules
proxy_loader = init_proxy_data()


# ── Sidebar: Module Controls ────────────────────────────────────────────
st.sidebar.title("⚙️ Control Panel")

# Quick presets
st.sidebar.subheader("Quick Presets")
preset = st.sidebar.selectbox("Load preset configuration", [
    "Custom",
    "All modules ON",
    "Minimal: Photosynthesis + Degassing only",
    "GOE focus: Photo + C-burial + Degassing + S-cycle",
    "Mantle-driven: Mantle oxidation + Degassing",
])

if preset == "All modules ON":
    for m in modules:
        m.enabled = True
elif preset == "Minimal: Photosynthesis + Degassing only":
    for m in modules:
        m.enabled = m.name in ("photosynthesis", "volcanic_degassing")
elif preset == "GOE focus: Photo + C-burial + Degassing + S-cycle":
    for m in modules:
        m.enabled = m.name in (
            "photosynthesis", "organic_carbon_burial",
            "volcanic_degassing", "sulfur_cycle",
        )
elif preset == "Mantle-driven: Mantle oxidation + Degassing":
    for m in modules:
        m.enabled = m.name in ("mantle_oxidation", "volcanic_degassing")

# Render per-module controls
Dashboard.render_module_controls(modules, st)

# Simulation settings
st.sidebar.markdown("---")
st.sidebar.subheader("Simulation Settings")
n_points = st.sidebar.slider("Time resolution", 500, 8000, 2000, 500)
solver_method = st.sidebar.selectbox("ODE solver", ["RK45", "BDF", "Radau", "DOP853"])

# ── Run Simulation ──────────────────────────────────────────────────────
st.sidebar.markdown("---")
run_button = st.sidebar.button("🚀 Run Simulation", type="primary", use_container_width=True)
reset_button = st.sidebar.button("🔄 Reset All", use_container_width=True)

if reset_button:
    st.session_state.modules = [cls() for cls in ALL_MODULES]
    st.rerun()


def run_simulation_live(modules_list, n_pts, method):
    """Run the simulation without caching for live updates."""
    time_config = TimeConfig(n_points=n_pts)
    engine = SimulationEngine(time_config)

    for m in modules_list:
        engine.add_module(m)

    return engine.run(method=method)


# Run simulation
try:
    with st.spinner("Running simulation..."):
        result = run_simulation_live(modules, n_points, solver_method)
except Exception as e:
    st.error(f"Simulation failed: {e}")
    st.info("Try adjusting parameters or enabling different modules.")
    st.stop()

# ── Main Display ────────────────────────────────────────────────────────

# Tab layout
tab_dashboard, tab_animation, tab_compare, tab_export = st.tabs([
    "📊 Dashboard", "🎬 Animation", "📈 Module Comparison", "📄 Export"
])

# ── Tab 1: Main Dashboard ──────────────────────────────────────────────
with tab_dashboard:
    # Time cursor
    time_cursor = st.slider(
        "Time cursor (Ga)",
        min_value=0.0,
        max_value=4.0,
        value=2.4,
        step=0.01,
        format="%.2f Ga",
    )

    # Main 6-panel figure
    fig = TimelineAnimator.create_main_dashboard(
        result, proxy_loader, current_time_ga=time_cursor
    )
    st.plotly_chart(fig, use_container_width=True)

    # Misfit scores
    Dashboard.render_misfit_scores(proxy_loader, result, st)

    # State at cursor
    st.subheader(f"System State at {time_cursor:.2f} Ga")
    state = result.get_state_at(time_cursor)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("pO₂", f"{state.pO2:.2e} PAL")
        st.metric("pCO₂", f"{state.pCO2:.2e} bar")
    with col2:
        st.metric("Mantle fO₂", f"{state.fO2_mantle:.2f} ΔFMQ")
        st.metric("Continental area", f"{state.continental_area:.3f}")
    with col3:
        st.metric("Fe²⁺ (ocean)", f"{state.Fe2_ocean:.2e} mol/kg")
        st.metric("Fe³⁺ (ocean)", f"{state.Fe3_ocean:.2e} mol/kg")
    with col4:
        st.metric("SO₄²⁻", f"{state.SO4_ocean:.2e} mol/kg")
        st.metric("MIF-S present?", "Yes" if state.MIF_S_signal > 0 else "No")

# ── Tab 2: Animation ───────────────────────────────────────────────────
with tab_animation:
    st.subheader("Time-lapse Animation: pO₂ Evolution")
    st.caption("Click ▶ Play to watch oxygen levels evolve from 4.0 Ga to present")

    n_frames = st.slider("Number of frames", 30, 200, 80, 10)
    anim_fig = TimelineAnimator.create_animation_frames(
        result, proxy_loader, n_frames=n_frames
    )
    st.plotly_chart(anim_fig, use_container_width=True)

    # Key events timeline
    st.subheader("Key Events")
    events = TimeConfig.EVENTS
    for name, age in sorted(events.items(), key=lambda x: -x[1]):
        pO2_at_event = result.get_state_at(min(age, 4.0)).pO2
        st.write(f"**{age:.2f} Ga** — {name.replace('_', ' ').title()}"
                 f" (pO₂ ≈ {pO2_at_event:.2e} PAL)")

# ── Tab 3: Module Comparison ───────────────────────────────────────────
with tab_compare:
    st.subheader("A/B Module Comparison")
    st.caption("Compare different hypothesis combinations side by side")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### Configuration A")
        enabled_a = st.multiselect(
            "Enabled modules (A)",
            [m.display_name for m in modules],
            default=[m.display_name for m in modules if m.enabled],
            key="compare_a",
        )

    with col_b:
        st.markdown("### Configuration B")
        enabled_b = st.multiselect(
            "Enabled modules (B)",
            [m.display_name for m in modules],
            default=[modules[0].display_name, modules[1].display_name],
            key="compare_b",
        )

    if st.button("Run Comparison", type="primary"):
        # Create copies of modules with different enabled states
        modules_a = [cls() for cls in ALL_MODULES]
        modules_b = [cls() for cls in ALL_MODULES]

        for m in modules_a:
            m.enabled = m.display_name in enabled_a
        for m in modules_b:
            m.enabled = m.display_name in enabled_b

        result_a = run_simulation_live(modules_a, n_points, solver_method)
        result_b = run_simulation_live(modules_b, n_points, solver_method)

        import plotly.graph_objects as go

        fig_cmp = go.Figure()
        pO2_a = np.clip(result_a.get_variable("pO2"), 1e-10, 1e2)
        pO2_b = np.clip(result_b.get_variable("pO2"), 1e-10, 1e2)

        fig_cmp.add_trace(go.Scatter(
            x=result_a.time, y=pO2_a,
            name=f"Config A: {', '.join(enabled_a[:3])}...",
            line=dict(color="#2C3E50", width=3),
        ))
        fig_cmp.add_trace(go.Scatter(
            x=result_b.time, y=pO2_b,
            name=f"Config B: {', '.join(enabled_b[:3])}...",
            line=dict(color="#E74C3C", width=3, dash="dash"),
        ))

        if proxy_loader and "pO2_consensus" in proxy_loader.list_proxies():
            p = proxy_loader.get("pO2_consensus")
            fig_cmp.add_trace(go.Scatter(
                x=p.time_ga, y=p.value,
                mode="markers", name="Proxy data",
                marker=dict(color="#27AE60", size=8),
            ))

        fig_cmp.update_layout(
            yaxis_type="log", yaxis_range=[-8, 0.5],
            xaxis_autorange="reversed",
            xaxis_title="Age (Ga)", yaxis_title="pO₂ (PAL)",
            template="plotly_white", height=500,
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

# ── Tab 4: Export ──────────────────────────────────────────────────────
with tab_export:
    st.subheader("Export Publication-Quality Figures")

    if st.button("Generate Nature-format Figure"):
        fig_pub, _ = PublicationPlots.main_figure(result, proxy_loader)
        st.pyplot(fig_pub)

        # Save options
        import io
        buf_svg = io.BytesIO()
        fig_pub.savefig(buf_svg, format="svg", dpi=300, bbox_inches="tight")
        buf_svg.seek(0)

        buf_pdf = io.BytesIO()
        fig_pub.savefig(buf_pdf, format="pdf", dpi=300, bbox_inches="tight")
        buf_pdf.seek(0)

        col1, col2 = st.columns(2)
        with col1:
            st.download_button("📥 Download SVG", buf_svg,
                                file_name="earth_redox_figure.svg",
                                mime="image/svg+xml")
        with col2:
            st.download_button("📥 Download PDF", buf_pdf,
                                file_name="earth_redox_figure.pdf",
                                mime="application/pdf")

    st.markdown("---")
    st.subheader("Export Simulation Data")
    if st.button("Export to CSV"):
        import pandas as pd
        df = pd.DataFrame(result.states, columns=result.var_names)
        df.insert(0, "time_Ga", result.time)
        csv = df.to_csv(index=False)
        st.download_button("📥 Download CSV", csv,
                            file_name="simulation_results.csv",
                            mime="text/csv")

# ── Footer ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#888; font-size:0.8em'>"
    "EarthRedox Simulator v0.1 | "
    "Modular Early Earth Oxygen Evolution Framework | "
    "Active modules: "
    f"{', '.join(m.display_name for m in modules if m.enabled)}"
    "</div>",
    unsafe_allow_html=True,
)
