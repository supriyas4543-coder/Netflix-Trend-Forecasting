"""Task 5 – Milestone 3: Netflix Trend Forecasting Explorer (Streamlit App)."""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from dashboard_data import (
    NAVIGATION_SECTIONS,
    SNAPSHOT_WARNING_TEXT,
    compute_causal_rolling,
    extract_overview_kpis,
    load_all_dashboard_bundle,
    load_genre_annual_series,
)

NETFLIX_RED = "#E50914"
TEAL = "#14B8A6"
AMBER = "#F59E0B"
SLATE_LIGHT = "#CBD5E1"
PURPLE = "#A78BFA"


def configure_page() -> None:
    """Configure Streamlit page settings and high-contrast dark theme styles."""
    st.set_page_config(
        page_title="Netflix Trend Forecasting Explorer",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0E1117;
            color: #F3F4F6;
        }
        [data-testid="stSidebar"] {
            background-color: #161B22;
            border-right: 1px solid #30363D;
        }
        div[data-testid="stMetric"] {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-left: 4px solid #E50914;
            border-radius: 10px;
            padding: 14px 16px;
        }
        div[data-testid="stMetricLabel"] > div {
            color: #D1D5DB !important;
            font-weight: 600;
        }
        div[data-testid="stMetricValue"] > div {
            color: #FFFFFF !important;
        }
        .disclaimer-box {
            background-color: #2B1A12;
            border: 1px solid #F59E0B;
            border-left: 5px solid #F59E0B;
            color: #FEF3C7;
            padding: 14px 18px;
            border-radius: 8px;
            margin: 10px 0 18px 0;
            font-size: 0.95rem;
            line-height: 1.5;
        }
        .info-card {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 10px;
            padding: 16px 18px;
            color: #E5E7EB;
            margin-bottom: 14px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_dark_chart(chart: alt.Chart, height: int = 380) -> alt.Chart:
    """Apply consistent high-contrast dark-theme styling to Altair charts."""
    return (
        chart.properties(height=height, background="#0E1117")
        .configure_axis(
            labelColor="#E5E7EB",
            titleColor="#F3F4F6",
            gridColor="#262B36",
            domainColor="#4B5563",
            tickColor="#4B5563",
        )
        .configure_legend(
            labelColor="#E5E7EB",
            titleColor="#F3F4F6",
            orient="bottom",
        )
        .configure_title(color="#F9FAFB", fontSize=15, anchor="start")
        .configure_view(stroke="#262B36")
    )


@st.cache_data(show_spinner=False)
def get_dashboard_bundle() -> dict[str, Any]:
    """Cached wrapper loading all Milestone 1 & 2 artifacts read-only."""
    return load_all_dashboard_bundle()


@st.cache_data(show_spinner=False)
def get_genre_series(start_year: int, end_year: int, content_type: str) -> tuple[pd.DataFrame | None, list[str], str | None]:
    """Cached wrapper computing genre annual counts from Dataset.csv."""
    return load_genre_annual_series(start_year=start_year, end_year=end_year, content_type=content_type)


def render_overview(bundle: dict[str, Any]) -> None:
    """Render Section 1: Overview."""
    st.header("1. Overview")
    kpis = extract_overview_kpis(bundle)

    c1, c2, c3 = st.columns(3)
    c1.metric("Historical Observation Period", kpis["observation_period"])
    c2.metric("Annual Observations", f"{kpis['num_observations']}")
    c3.metric("Selected Model", kpis["selected_model"])

    c4, c5, c6 = st.columns(3)
    mae_str = f"{kpis['holdout_mae']:.2f}" if kpis["holdout_mae"] is not None else "N/A"
    rmse_str = f"{kpis['holdout_rmse']:.2f}" if kpis["holdout_rmse"] is not None else "N/A"
    smape_str = f"{kpis['holdout_smape']:.2f}%" if kpis["holdout_smape"] is not None else "N/A"
    c4.metric("Holdout MAE (2018–2021)", mae_str)
    c5.metric("Holdout RMSE (2018–2021)", rmse_str)
    c6.metric("Holdout sMAPE (2018–2021)", smape_str)

    st.markdown(
        """
        <div class="info-card">
        <strong>Forecasting Target Definition:</strong><br/>
        • <strong>Primary Target:</strong> Annual total Netflix catalog title counts aggregated by original <code>release_year</code> over the continuous 1958–2021 observation window (64 annual points, covering 8,767 of 8,790 catalog titles).<br/>
        • <strong>Co-Primary Disaggregated Targets:</strong> Annual <code>Movie</code> and <code>TV Show</code> release counts sharing the identical 1958–2021 index.<br/>
        • <strong>Release Year vs. Date Added:</strong> All forecasts model original content <code>release_year</code> rather than Netflix platform ingestion date (<code>date_added</code>, which spans only 2008–2021).
        </div>
        """,
        unsafe_allow_html=True,
    )

    annual_df = bundle.get("annual_df")
    if annual_df is None or annual_df.empty:
        st.error("Annual series CSV (annual_series_1958_2021.csv) is unavailable.")
        return

    melted = annual_df.melt(
        id_vars=["year"],
        value_vars=["total_titles", "movie_count", "tv_show_count"],
        var_name="Series",
        value_name="Titles",
    )
    label_map = {
        "total_titles": "Total Titles",
        "movie_count": "Movies",
        "tv_show_count": "TV Shows",
    }
    melted["Series"] = melted["Series"].map(label_map)

    chart = (
        alt.Chart(melted)
        .mark_line(point=alt.OverlayMarkDef(size=28))
        .encode(
            x=alt.X("year:Q", title="Release Year", axis=alt.Axis(format="d")),
            y=alt.Y("Titles:Q", title="Catalog Titles Released"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    domain=["Total Titles", "Movies", "TV Shows"],
                    range=[NETFLIX_RED, AMBER, TEAL],
                ),
            ),
            tooltip=[
                alt.Tooltip("year:Q", title="Year", format="d"),
                alt.Tooltip("Series:N"),
                alt.Tooltip("Titles:Q", format=","),
            ],
        )
        .properties(title="Historical Annual Netflix Catalog Releases (1958–2021)")
    )
    st.altair_chart(style_dark_chart(chart, height=400), width="stretch")

    st.markdown(
        f'<div class="disclaimer-box"><strong>Snapshot Note:</strong> {SNAPSHOT_WARNING_TEXT}</div>',
        unsafe_allow_html=True,
    )


def render_historical_trends(bundle: dict[str, Any]) -> None:
    """Render Section 2: Historical Trends."""
    st.header("2. Historical Trends")
    annual_df = bundle.get("annual_df")
    if annual_df is None or annual_df.empty:
        st.error("Historical annual series data is unavailable.")
        return

    min_yr = int(annual_df["year"].min())
    max_yr = int(annual_df["year"].max())

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 1.5, 1.5])
    with col_ctrl1:
        yr_start, yr_end = st.slider(
            "Select Release Year Range",
            min_value=min_yr,
            max_value=max_yr,
            value=(1990, max_yr),
            step=1,
        )
    with col_ctrl2:
        content_mode = st.selectbox(
            "Content Type View",
            options=["All (Total + Split)", "Total Only", "Movies Only", "TV Shows Only", "Movie vs TV Show"],
            index=0,
        )
    with col_ctrl3:
        show_roll_3 = st.checkbox("3-Year Causal Rolling Mean", value=True)
        show_roll_5 = st.checkbox("5-Year Causal Rolling Mean", value=False)

    # Compute causal rolling averages on full 1958-2021 series BEFORE filtering display range
    working = annual_df.sort_values("year").copy()
    target_for_roll = {
        "Movies Only": "movie_count",
        "TV Shows Only": "tv_show_count",
    }.get(content_mode, "total_titles")
    working["roll_3"] = compute_causal_rolling(working[target_for_roll], 3)
    working["roll_5"] = compute_causal_rolling(working[target_for_roll], 5)

    filtered = working[working["year"].between(yr_start, yr_end)].copy()

    # Build series list dynamically from user selection
    series_cols: list[tuple[str, str, str]] = []
    if content_mode == "All (Total + Split)":
        series_cols = [
            ("total_titles", "Total Releases", NETFLIX_RED),
            ("movie_count", "Movies", AMBER),
            ("tv_show_count", "TV Shows", TEAL),
        ]
    elif content_mode == "Total Only":
        series_cols = [("total_titles", "Total Releases", NETFLIX_RED)]
    elif content_mode == "Movies Only":
        series_cols = [("movie_count", "Movies", AMBER)]
    elif content_mode == "TV Shows Only":
        series_cols = [("tv_show_count", "TV Shows", TEAL)]
    else:
        series_cols = [
            ("movie_count", "Movies", AMBER),
            ("tv_show_count", "TV Shows", TEAL),
        ]

    if show_roll_3 and content_mode != "Movie vs TV Show":
        series_cols.append(("roll_3", "3-Yr Causal Rolling Mean", PURPLE))
    if show_roll_5 and content_mode != "Movie vs TV Show":
        series_cols.append(("roll_5", "5-Yr Causal Rolling Mean", SLATE_LIGHT))

    plot_rows = []
    for col, label, _ in series_cols:
        sub = filtered[["year", col]].rename(columns={col: "Count"})
        sub["Series"] = label
        plot_rows.append(sub)
    plot_df = pd.concat(plot_rows, ignore_index=True)

    domain = [label for _, label, _ in series_cols]
    color_range = [color for _, _, color in series_cols]

    main_chart = (
        alt.Chart(plot_df)
        .mark_line(point=alt.OverlayMarkDef(size=30))
        .encode(
            x=alt.X("year:Q", title="Release Year", axis=alt.Axis(format="d")),
            y=alt.Y("Count:Q", title="Annual Releases"),
            color=alt.Color("Series:N", scale=alt.Scale(domain=domain, range=color_range)),
            tooltip=[
                alt.Tooltip("year:Q", title="Year", format="d"),
                alt.Tooltip("Series:N"),
                alt.Tooltip("Count:Q", format=",.1f"),
            ],
        )
        .properties(title=f"Annual Release Trends ({yr_start}–{yr_end})")
    )
    st.altair_chart(style_dark_chart(main_chart, height=390), width="stretch")

    # Movie vs TV Show percentage share comparison
    if content_mode in ("All (Total + Split)", "Movie vs TV Show"):
        share_df = filtered[["year", "movie_share", "tv_show_share"]].copy()
        share_df["Movie Share (%)"] = share_df["movie_share"] * 100.0
        share_df["TV Show Share (%)"] = share_df["tv_show_share"] * 100.0
        share_melt = share_df.melt(
            id_vars=["year"],
            value_vars=["Movie Share (%)", "TV Show Share (%)"],
            var_name="Type",
            value_name="Share (%)",
        )
        share_chart = (
            alt.Chart(share_melt)
            .mark_area(opacity=0.8)
            .encode(
                x=alt.X("year:Q", title="Release Year", axis=alt.Axis(format="d")),
                y=alt.Y("Share (%):Q", stack="normalize", axis=alt.Axis(format="%"), title="Catalog Mix Share"),
                color=alt.Color(
                    "Type:N",
                    scale=alt.Scale(
                        domain=["Movie Share (%)", "TV Show Share (%)"],
                        range=[AMBER, TEAL],
                    ),
                ),
                tooltip=[
                    alt.Tooltip("year:Q", title="Year", format="d"),
                    alt.Tooltip("Type:N"),
                    alt.Tooltip("Share (%):Q", format=".1f"),
                ],
            )
            .properties(title=f"Movie vs. TV Show Composition Share ({yr_start}–{yr_end})")
        )
        st.altair_chart(style_dark_chart(share_chart, height=300), width="stretch")

    # Genre-wise historical trends
    st.subheader("Genre-Wise Historical Release Trends")
    genre_type_filter = (
        "Movie" if content_mode == "Movies Only" else ("TV Show" if content_mode == "TV Shows Only" else "All")
    )
    genre_df, top_genres, genre_err = get_genre_series(yr_start, yr_end, genre_type_filter)
    if genre_err:
        if not bundle.get("dataset_available", False):
            st.info(genre_err)
        else:
            st.warning(genre_err)
    elif genre_df is not None and top_genres:
        default_genres = top_genres[:5]
        selected_genres = st.multiselect(
            "Select Genres (Multi-Label Tags from listed_in)",
            options=top_genres[:20],
            default=default_genres,
        )
        if selected_genres:
            g_melt = genre_df.melt(
                id_vars=["year"],
                value_vars=selected_genres,
                var_name="Genre",
                value_name="Titles",
            )
            g_chart = (
                alt.Chart(g_melt)
                .mark_line(point=alt.OverlayMarkDef(size=24))
                .encode(
                    x=alt.X("year:Q", title="Release Year", axis=alt.Axis(format="d")),
                    y=alt.Y("Titles:Q", title="Genre Tag Mentions"),
                    color=alt.Color("Genre:N"),
                    tooltip=[
                        alt.Tooltip("year:Q", title="Year", format="d"),
                        alt.Tooltip("Genre:N"),
                        alt.Tooltip("Titles:Q", format=","),
                    ],
                )
                .properties(title=f"Genre-Wise Annual Releases ({yr_start}–{yr_end}, Filter: {genre_type_filter})")
            )
            st.altair_chart(style_dark_chart(g_chart, height=360), width="stretch")
        else:
            st.info("Select at least one genre to display genre-level historical trends.")


def render_model_comparison(bundle: dict[str, Any]) -> None:
    """Render Section 3: Model Comparison."""
    st.header("3. Model Comparison")

    holdout_df = bundle.get("holdout_df")
    rolling_cv_df = bundle.get("rolling_cv_df")
    sensitivity_df = bundle.get("sensitivity_df")
    residual_df = bundle.get("residual_df")
    analysis_summary = bundle.get("analysis_summary") or {}

    if holdout_df is None or rolling_cv_df is None or sensitivity_df is None:
        st.error("Evaluation CSV artifacts are missing. Run evaluate_forecasts.py to generate them.")
        return

    phase = st.radio(
        "Select Chronological Validation Stage",
        options=[
            "Primary Holdout (Train 1958–2017, Test 2018–2021)",
            "Training-Era Rolling-Origin CV (2011–2015 Origins, h=2)",
            "Censoring Sensitivity (Train 1958–2016, Test 2017–2019)",
        ],
        horizontal=True,
    )

    if phase.startswith("Primary Holdout"):
        st.caption(
            "Out-of-sample evaluation on the held-out 2018–2021 regime (4 years; never touched during tuning). "
            "Captures the 2018 catalog peak, COVID-19 disruption, and September 2021 cutoff."
        )
        df_view = holdout_df[holdout_df["target"] == "total_titles"].copy()
        metric_cols = ["mae", "rmse", "smape", "mase"]
        display_df = df_view[["model", "train_span", "test_span", "mae", "rmse", "smape", "mase", "mean_bias"]].rename(
            columns={
                "model": "Model",
                "train_span": "Train Window",
                "test_span": "Test Window",
                "mae": "MAE",
                "rmse": "RMSE",
                "smape": "sMAPE (%)",
                "mase": "MASE",
                "mean_bias": "Mean Bias",
            }
        )
    elif phase.startswith("Training-Era"):
        st.caption(
            "Strictly training-era expanding-window CV (origins 2011–2015, horizon 2 years, ending <= 2017). "
            "Reflects uninterrupted 2011–2017 exponential expansion before the 2018 structural inflection."
        )
        df_view = rolling_cv_df[rolling_cv_df["target"] == "total_titles"].copy()
        df_view = df_view.rename(
            columns={
                "cv_mean_mae": "mae",
                "cv_mean_rmse": "rmse",
                "cv_mean_smape": "smape",
                "cv_mean_mase": "mase",
            }
        )
        metric_cols = ["mae", "rmse", "smape", "mase"]
        display_df = df_view[["model", "origins_evaluated", "horizon", "mae", "rmse", "smape", "mase"]].rename(
            columns={
                "model": "Model",
                "origins_evaluated": "Origins",
                "horizon": "Horizon",
                "mae": "MAE",
                "rmse": "RMSE",
                "smape": "sMAPE (%)",
                "mase": "MASE",
            }
        )
    else:
        st.caption(
            "Pre-COVID, uncensored sensitivity split (Train 1958–2016, Test 2017–2019). "
            "Demonstrates that trend-extrapolating models also overshot the 2017–2019 plateau prior to 2020–2021."
        )
        df_view = sensitivity_df[sensitivity_df["target"] == "total_titles"].copy()
        metric_cols = ["mae", "rmse", "smape", "mase"]
        display_df = df_view[["model", "train_span", "test_span", "mae", "rmse", "smape", "mase", "mean_bias"]].rename(
            columns={
                "model": "Model",
                "train_span": "Train Window",
                "test_span": "Test Window",
                "mae": "MAE",
                "rmse": "RMSE",
                "smape": "sMAPE (%)",
                "mase": "MASE",
                "mean_bias": "Mean Bias",
            }
        )

    st.dataframe(
        display_df.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "sMAPE (%)": "{:.2f}", "MASE": "{:.2f}"}),
        width="stretch",
        hide_index=True,
    )

    chosen_metric = st.selectbox(
        "Comparison Chart Metric",
        options=["mae", "rmse", "smape", "mase"],
        format_func=lambda m: {"mae": "MAE", "rmse": "RMSE", "smape": "sMAPE (%)", "mase": "MASE"}[m],
        index=1,
    )
    chart_df = df_view[["model", chosen_metric]].sort_values(chosen_metric, ascending=True)
    chart_df["Highlight"] = chart_df["model"].apply(
        lambda m: "Selected (SES)" if m == "Simple Exponential Smoothing" else "Candidate"
    )
    err_chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(f"{chosen_metric}:Q", title=chosen_metric.upper()),
            y=alt.Y("model:N", sort="-x", title=""),
            color=alt.Color(
                "Highlight:N",
                scale=alt.Scale(domain=["Selected (SES)", "Candidate"], range=[NETFLIX_RED, TEAL]),
            ),
            tooltip=[
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip(f"{chosen_metric}:Q", title=chosen_metric.upper(), format=".2f"),
            ],
        )
        .properties(title=f"All 8 Models — {chosen_metric.upper()} ({phase.split('(')[0].strip()})")
    )
    st.altair_chart(style_dark_chart(err_chart, height=340), width="stretch")

    # Why SES was selected
    rationale = (
        analysis_summary.get("selection", {})
        .get("primary_total_evidence", {})
        .get("rationale", [])
    )
    if rationale:
        st.subheader("Why Simple Exponential Smoothing (SES) Was Selected")
        for bullet in rationale:
            st.markdown(f"- {bullet}")

    if residual_df is not None:
        with st.expander("In-Sample Residual Diagnostics (1958–2021 Refit, Total Titles)"):
            res_total = residual_df[residual_df["target"] == "total_titles"].copy()
            st.dataframe(res_total, width="stretch", hide_index=True)


def render_forecast_explorer(bundle: dict[str, Any]) -> None:
    """Render Section 4: Forecast Explorer."""
    st.header("4. Forecast Explorer")
    st.markdown(
        '<div class="disclaimer-box"><strong>Model-Generated Historical Projections:</strong> '
        "These 2022–2024 figures are generated by the saved Simple Exponential Smoothing model fitted on "
        "historical 1958–2021 catalog counts. They are illustrative projections, not verified Netflix data.</div>",
        unsafe_allow_html=True,
    )

    annual_df = bundle.get("annual_df")
    future_df = bundle.get("future_df")
    ses_model = bundle.get("selected_ses_model")

    if annual_df is None or future_df is None:
        st.error("Forecast artifacts (annual_series_1958_2021.csv / future_forecasts_2022_2024.csv) are missing.")
        return

    if ses_model is not None:
        alpha_val = ses_model.params_.get("alpha")
        st.caption(
            f"Loaded persisted artifact: `models/total_selected_ses.joblib` "
            f"(ETS(A,N,N), fitted on {ses_model.train_years_[0]}–{ses_model.train_years_[-1]}, α={alpha_val})."
        )
    else:
        st.warning("Saved model joblib missing; displaying persisted CSV forecast outputs read-only.")

    c1, c2, c3 = st.columns([1.4, 1.4, 2])
    with c1:
        horizon = st.selectbox("Forecast Horizon", options=[1, 2, 3], index=2, format_func=lambda h: f"{h} Year(s) (2022–{2021 + h})")
    with c2:
        hist_start = st.slider("History Display Start Year", min_value=1958, max_value=2015, value=2000)
    with c3:
        all_total_models = (
            future_df[future_df["target"] == "total_titles"]["model"].unique().tolist()
        )
        benchmark_choices = [m for m in all_total_models if m != "Simple Exponential Smoothing"]
        selected_benchmarks = st.multiselect(
            "Overlay Saved Benchmark Projections (Optional)",
            options=benchmark_choices,
            default=["Moving Average (3-Year)"],
        )

    ses_future = (
        future_df[
            (future_df["target"] == "total_titles")
            & (future_df["model"] == "Simple Exponential Smoothing")
        ]
        .sort_values("year")
        .head(horizon)
        .copy()
    )

    if ses_future.empty:
        st.error("No saved Simple Exponential Smoothing projections found.")
        return

    # KPI cards for each selected horizon year
    cols = st.columns(len(ses_future))
    for col, (_, row) in zip(cols, ses_future.iterrows()):
        col.metric(
            label=f"{int(row['year'])} Projection (Model-Generated)",
            value=f"{row['point_forecast']:.1f} titles",
            delta=f"95% PI: [{row['lower_95']:.1f}, {row['upper_95']:.1f}]",
        )

    hist_sub = annual_df[annual_df["year"] >= hist_start][["year", "total_titles"]].copy()
    hist_sub["Series"] = "Observed Historical (1958–2021)"
    hist_sub = hist_sub.rename(columns={"total_titles": "Value"})

    ses_line = ses_future[["year", "point_forecast"]].rename(columns={"point_forecast": "Value"})
    ses_line["Series"] = "Selected Projection (SES)"

    lines_list = [hist_sub, ses_line]
    for bm in selected_benchmarks:
        bm_df = (
            future_df[(future_df["target"] == "total_titles") & (future_df["model"] == bm)]
            .sort_values("year")
            .head(horizon)[["year", "point_forecast"]]
            .rename(columns={"point_forecast": "Value"})
        )
        bm_df["Series"] = f"Benchmark: {bm}"
        lines_list.append(bm_df)

    lines_df = pd.concat(lines_list, ignore_index=True)

    band_95 = (
        alt.Chart(ses_future)
        .mark_area(color=NETFLIX_RED, opacity=0.16)
        .encode(
            x=alt.X("year:Q", axis=alt.Axis(format="d")),
            y=alt.Y("lower_95:Q", title="Annual Titles"),
            y2="upper_95:Q",
            tooltip=[
                alt.Tooltip("year:Q", title="Year", format="d"),
                alt.Tooltip("lower_95:Q", title="95% Lower", format=".1f"),
                alt.Tooltip("upper_95:Q", title="95% Upper", format=".1f"),
            ],
        )
    )
    band_80 = (
        alt.Chart(ses_future)
        .mark_area(color=NETFLIX_RED, opacity=0.30)
        .encode(
            x=alt.X("year:Q", axis=alt.Axis(format="d")),
            y="lower_80:Q",
            y2="upper_80:Q",
        )
    )
    line_layer = (
        alt.Chart(lines_df)
        .mark_line(point=alt.OverlayMarkDef(size=45))
        .encode(
            x=alt.X("year:Q", title="Release Year", axis=alt.Axis(format="d")),
            y=alt.Y("Value:Q", title="Annual Title Count", scale=alt.Scale(zero=True)),
            color=alt.Color("Series:N"),
            tooltip=[
                alt.Tooltip("year:Q", title="Year", format="d"),
                alt.Tooltip("Series:N"),
                alt.Tooltip("Value:Q", format=".1f"),
            ],
        )
    )
    combined = (band_95 + band_80 + line_layer).properties(
        title=f"Observed Releases ({hist_start}–2021) & Illustrative Projections (2022–{2021 + horizon})"
    )
    st.altair_chart(style_dark_chart(combined, height=410), width="stretch")

    st.subheader("Selected SES Forecast Table (Non-Negative Clipped)")
    display_fc = ses_future[
        ["year", "point_forecast", "lower_80", "upper_80", "lower_95", "upper_95", "interval_method"]
    ].rename(
        columns={
            "year": "Year",
            "point_forecast": "Projected Count",
            "lower_80": "80% Lower",
            "upper_80": "80% Upper",
            "lower_95": "95% Lower",
            "upper_95": "95% Upper",
            "interval_method": "Interval Method",
        }
    )
    st.dataframe(
        display_fc.style.format(
            {
                "Projected Count": "{:.1f}",
                "80% Lower": "{:.1f}",
                "80% Upper": "{:.1f}",
                "95% Lower": "{:.1f}",
                "95% Upper": "{:.1f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )


def render_movie_vs_tv_forecasts(bundle: dict[str, Any]) -> None:
    """Render Section 5: Movie vs TV Show Forecasts."""
    st.header("5. Movie vs TV Show Forecasts")

    annual_df = bundle.get("annual_df")
    future_df = bundle.get("future_df")
    reconciliation_df = bundle.get("reconciliation_df")
    analysis_summary = bundle.get("analysis_summary") or {}

    if annual_df is None or future_df is None or reconciliation_df is None:
        st.error("Movie vs TV Show forecast artifacts are missing.")
        return

    st.markdown(
        '<div class="disclaimer-box"><strong>Disaggregation & Reconciliation Note:</strong> '
        "Consistent Simple Exponential Smoothing (SES) Movie and TV Show projections reconcile to 0.00 discrepancy "
        "with Direct Total SES. Separate best-per-type holdout models (Moving Average 3-Yr for Movies, Holt Linear for TV Shows) "
        "are shown verbatim alongside their exact discrepancies without altering predictions.</div>",
        unsafe_allow_html=True,
    )

    # Historical + Reconciled SES projections chart
    hist_recent = annual_df[annual_df["year"] >= 2000][["year", "movie_count", "tv_show_count"]].copy()
    hist_melt = hist_recent.melt(id_vars=["year"], var_name="Series", value_name="Count")
    hist_melt["Series"] = hist_melt["Series"].map(
        {"movie_count": "Observed Movies", "tv_show_count": "Observed TV Shows"}
    )

    m_ses = future_df[(future_df["target"] == "movie_count") & (future_df["model"] == "Simple Exponential Smoothing")][
        ["year", "point_forecast"]
    ].rename(columns={"point_forecast": "Count"})
    m_ses["Series"] = "SES Movie Projection"

    t_ses = future_df[(future_df["target"] == "tv_show_count") & (future_df["model"] == "Simple Exponential Smoothing")][
        ["year", "point_forecast"]
    ].rename(columns={"point_forecast": "Count"})
    t_ses["Series"] = "SES TV Show Projection"

    m_best = future_df[(future_df["target"] == "movie_count") & (future_df["model"] != "Simple Exponential Smoothing")][
        ["year", "point_forecast", "model"]
    ]
    t_best = future_df[(future_df["target"] == "tv_show_count") & (future_df["model"] != "Simple Exponential Smoothing")][
        ["year", "point_forecast", "model"]
    ]

    chart_data = [hist_melt, m_ses, t_ses]
    if not m_best.empty:
        mb_line = m_best[["year", "point_forecast"]].rename(columns={"point_forecast": "Count"})
        mb_line["Series"] = f"Best-Holdout Movie ({m_best['model'].iloc[0]})"
        chart_data.append(mb_line)
    if not t_best.empty:
        tb_line = t_best[["year", "point_forecast"]].rename(columns={"point_forecast": "Count"})
        tb_line["Series"] = f"Best-Holdout TV ({t_best['model'].iloc[0]})"
        chart_data.append(tb_line)

    full_type_df = pd.concat(chart_data, ignore_index=True)
    type_chart = (
        alt.Chart(full_type_df)
        .mark_line(point=alt.OverlayMarkDef(size=35))
        .encode(
            x=alt.X("year:Q", title="Release Year", axis=alt.Axis(format="d")),
            y=alt.Y("Count:Q", title="Annual Releases", scale=alt.Scale(zero=True)),
            color=alt.Color("Series:N"),
            tooltip=[
                alt.Tooltip("year:Q", title="Year", format="d"),
                alt.Tooltip("Series:N"),
                alt.Tooltip("Count:Q", format=".1f"),
            ],
        )
        .properties(title="Movie vs. TV Show Historical Counts (2000–2021) & 2022–2024 Projections")
    )
    st.altair_chart(style_dark_chart(type_chart, height=400), width="stretch")

    # 2022-2024 Reconciliation Table
    rec_2022 = analysis_summary.get("reconciliation_2022_2024", {})
    if rec_2022:
        st.subheader("2022–2024 Forecast Reconciliation Comparison")
        rec_rows = []
        best_types = rec_2022.get("best_per_type_models", {})
        for idx, yr in enumerate(rec_2022.get("years", [])):
            rec_rows.append(
                {
                    "Year": yr,
                    "Direct Total (SES)": rec_2022["direct_ses_total"][idx],
                    "SES Movie + SES TV": rec_2022["ses_movie_plus_tv"][idx],
                    "SES Discrepancy": rec_2022["ses_movie_plus_tv"][idx] - rec_2022["direct_ses_total"][idx],
                    f"Best-Per-Type Sum ({best_types.get('movie', 'Movie')} + {best_types.get('tv_show', 'TV')})": rec_2022[
                        "best_per_type_movie_plus_tv"
                    ][idx],
                    "Best-Per-Type vs Total Discrepancy": rec_2022["best_per_type_vs_direct_ses_discrepancy"][idx],
                }
            )
        st.dataframe(pd.DataFrame(rec_rows), width="stretch", hide_index=True)

    st.subheader("2018–2021 Holdout Additive Reconciliation Across All 8 Models")
    st.dataframe(
        reconciliation_df[
            ["model", "max_abs_discrepancy", "mean_signed_discrepancy", "reconciles_within_1_title"]
        ].rename(
            columns={
                "model": "Model",
                "max_abs_discrepancy": "Max |Movie+TV − Total|",
                "mean_signed_discrepancy": "Mean Signed Discrepancy",
                "reconciles_within_1_title": "Reconciles (<= 1 title)",
            }
        ),
        width="stretch",
        hide_index=True,
    )


def render_methodology_and_limitations(bundle: dict[str, Any]) -> None:
    """Render Section 6: Methodology & Limitations."""
    st.header("6. Methodology & Limitations")

    st.warning(SNAPSHOT_WARNING_TEXT, icon="⚠️")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            ### Modeling & Validation Methodology
            1. **Annual Aggregation:** Individual title rows from `Dataset.csv` (`8,790` titles) are aggregated by original `release_year` (`Total = Movie + TV Show`) with strict chronological ordering and explicit separation from platform ingestion date (`date_added`).
            2. **Historical Observation Window (`1958–2021`):** Selected `64` continuous annual observations (`0` missing calendar years, covering `99.74%` of the catalog) after excluding the sparse pre-1958 era (`23` zero-count years).
            3. **Chronological Validation:** No random splitting. Evaluated via primary holdout (`1958–2017` train $\\rightarrow$ `2018–2021` test), leak-free training-era rolling CV (`2011–2015` origins, $h=2$), and uncensored pre-COVID sensitivity (`1958–2016` $\\rightarrow$ `2017–2019`).
            4. **Benchmarks:** Naive Persistence, 3-Year Causal Moving Average, and 5-Year Causal Moving Average establish strict non-parametric baselines.
            5. **Statistical & ML Models:** Compared non-seasonal Simple Exponential Smoothing (`ETS(A,N,N)`), Holt Linear, Holt Damped, restrained non-seasonal ARIMA `(p,d,q)` (no SARIMA/Holt-Winters due to annual frequency), and Ridge Regression on strictly causal lags (`center=False`).
            """
        )
    with col2:
        st.markdown(
            """
            ### Selection Rationale & Key Limitations
            6. **Model Selection Rationale:** Simple Exponential Smoothing (`ETS(A,N,N)`) ranked #1 on the 2018–2021 holdout (`MAE 157.75`, `RMSE 229.79`, `sMAPE 18.11%`), tied #1 on the 2017–2019 sensitivity split, avoided negative trend-reversal extrapolations in 2023–2024, and reconciled to `0.00` discrepancy across Total, Movie, and TV Show projections.
            7. **Prediction Intervals:** 80% and 95% intervals come from the ETS state-space formulation (`lower >= 0`), reflecting analytical horizon variance growth.
            8. **Dataset Right-Censoring:** Because the snapshot ends **September 25, 2021** and titles enter Netflix with a median 1-year lag (mean 4.69 years), 2019–2021 release counts—especially 2021 (`592`)—are structurally undercounted.
            9. **Residual Autocorrelation & Heteroskedasticity:** SES 1-step in-sample residuals show positive autocorrelation (`Ljung-Box p < 0.001`) and non-normal variance scaling (`Shapiro p < 0.001`) between pre-2000 and post-2014 volumes, making nominal prediction intervals approximate.
            10. **Small Holdout & Sample Size:** Only `64` annual training points and a `4`-year holdout (`2018–2021`) exist, limiting strong generalization guarantees.
            """
        )

    sha = bundle.get("dataset_sha")
    sha_ok = bundle.get("dataset_checksum_ok")
    if sha:
        st.caption(f"Verified Read-Only Dataset SHA-256: `{sha}` (Integrity match: `{sha_ok}`)")
    else:
        st.caption(
            "Standalone Mode: External `Dataset.csv` is not present locally; "
            "dashboard metrics and forecasts are served from verified precomputed artifacts."
        )


def main() -> None:
    """Application entry point."""
    configure_page()
    st.title("Netflix Trend Forecasting Explorer")
    st.caption("Auspify ML Internship — Task 5: Historical Catalog Analysis, Model Evaluation & 2022–2024 Projections")

    bundle = get_dashboard_bundle()
    if bundle.get("errors"):
        with st.expander("Artifact Loading Warnings", expanded=True):
            for err in bundle["errors"]:
                st.error(err)

    with st.sidebar:
        st.subheader("Navigation")
        selected_section = st.radio(
            "Go to Section",
            options=list(NAVIGATION_SECTIONS),
            index=0,
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("**Dataset Snapshot:** Ends `2021-09-25`")
        st.markdown("**Modeling Window:** `1958–2021` (`64` yrs)")
        checksum_status = bundle.get("dataset_status") or (
            "Verified" if bundle.get("dataset_checksum_ok") else "Standalone (Dataset.csv absent)"
        )
        st.markdown(f"**Dataset Integrity:** `{checksum_status}`")

    section_dispatch = {
        "Overview": render_overview,
        "Historical Trends": render_historical_trends,
        "Model Comparison": render_model_comparison,
        "Forecast Explorer": render_forecast_explorer,
        "Movie vs TV Show Forecasts": render_movie_vs_tv_forecasts,
        "Methodology & Limitations": render_methodology_and_limitations,
    }
    section_dispatch[selected_section](bundle)


if __name__ == "__main__":
    main()

