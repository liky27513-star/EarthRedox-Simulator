"""Dashboard helper — Streamlit sidebar rendering for modules."""


class Dashboard:
    """Helper for rendering Streamlit sidebar controls."""

    @staticmethod
    def render_module_controls(modules, st):
        """Render module toggles and parameter sliders in Streamlit sidebar.

        Args:
            modules: List of BaseModule instances
            st: Streamlit module reference
        """
        st.sidebar.markdown("---")
        st.sidebar.header("Hypothesis Modules")

        for module in modules:
            with st.sidebar.expander(
                f"{'✅' if module.enabled else '⬜'} {module.display_name}",
                expanded=module.enabled,
            ):
                module.enabled = st.checkbox(
                    "Enable",
                    value=module.enabled,
                    key=f"enable_{module.name}",
                )

                if module.enabled:
                    st.caption(module.description)
                    for pname, param in module.parameters.items():
                        if param.log_scale:
                            import math
                            log_val = math.log10(param.value)
                            log_min = math.log10(max(param.min_val, 1e-20))
                            log_max = math.log10(param.max_val)
                            new_log = st.slider(
                                param.description,
                                min_value=log_min,
                                max_value=log_max,
                                value=log_val,
                                step=(log_max - log_min) / 50,
                                key=f"{module.name}_{pname}",
                                help=f"{param.unit} (log scale)",
                            )
                            module.set_parameter(pname, 10**new_log)
                        else:
                            min_v = min(param.min_val, param.max_val)
                            max_v = max(param.min_val, param.max_val)
                            new_val = st.slider(
                                param.description,
                                min_value=float(min_v),
                                max_value=float(max_v),
                                value=float(param.value),
                                step=float((max_v - min_v) / 50),
                                key=f"{module.name}_{pname}",
                                help=param.unit,
                            )
                            module.set_parameter(pname, new_val)

    @staticmethod
    def render_misfit_scores(proxy_loader, result, st):
        """Render model-data misfit scores."""
        st.subheader("Model vs. Data Fit")

        import numpy as np
        cols = st.columns(3)

        proxy_var_map = {
            "pO2_consensus": "pO2",
            "mantle_fO2": "fO2_mantle",
            "continental_growth": "continental_area",
        }

        for i, (proxy_name, var_name) in enumerate(proxy_var_map.items()):
            if proxy_name in proxy_loader.list_proxies():
                try:
                    model_values = result.get_variable(var_name)
                    misfit = proxy_loader.compute_misfit(
                        proxy_name, result.time, model_values
                    )
                    # Convert to 5-star rating (lower misfit = better)
                    stars = max(1, min(5, int(6 - np.log10(max(misfit, 0.1)))))
                    star_str = "★" * stars + "☆" * (5 - stars)

                    proxy = proxy_loader.get(proxy_name)
                    with cols[i % 3]:
                        st.metric(
                            proxy.description[:30],
                            star_str,
                            f"χ² = {misfit:.1f}",
                        )
                except Exception:
                    pass
