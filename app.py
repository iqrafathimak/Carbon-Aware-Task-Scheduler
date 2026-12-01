import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from run import (
    EXPERIMENTS,
    NUM_TASKS,
    RESULTS_DIR,
    calculate_target_metrics,
    train_and_evaluate,
)
from src.data.load_carbon import load_regional_carbon_data
from src.env.simulator import REGIONS


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_FILE = RESULTS_DIR / "comparison_results.json"
POLICY_LABELS = {
    "cost_only": "Cost-only",
    "carbon_only": "Carbon-only",
    "cost_focused": "Cost-focused",
    "balanced": "Balanced",
    "carbon_focused": "Carbon-focused",
}
POLICY_COLORS = {
    "Cost-only": "#94a3b8",
    "Carbon-only": "#8b5cf6",
    "Cost-focused": "#f59e0b",
    "Balanced": "#3b82f6",
    "Carbon-focused": "#10b981",
}


st.set_page_config(
    page_title="Carbon-Aware Cloud Scheduler",
    page_icon="🌱",
    layout="wide",
)


@st.cache_data(show_spinner="Loading regional carbon data...")
def get_carbon_data():
    return load_regional_carbon_data(PROJECT_ROOT / "data" / "raw")


def load_saved_results():
    if not RESULTS_FILE.exists():
        return None
    with RESULTS_FILE.open("r", encoding="utf-8") as result_file:
        return json.load(result_file)


def display_name(policy_key):
    return POLICY_LABELS.get(policy_key, policy_key.replace("_", " ").title())


def results_frame(results):
    baseline_carbon = results["cost_only"]["carbon"]
    rows = []
    for policy_key, values in results.items():
        rows.append(
            {
                "Policy": display_name(policy_key),
                "Carbon (kg CO2e)": values["carbon"] / 1000.0,
                "Cost ($)": values["cost"],
                "Carbon saved (%)": (
                    100.0 * (baseline_carbon - values["carbon"]) / baseline_carbon
                    if baseline_carbon
                    else 0.0
                ),
                "SLA violations": values.get("sla_violations", 0),
                "Average delay (hours)": values.get("average_delay_hours", 0.0),
            }
        )
    return pd.DataFrame(rows)


def render_overview(results):
    metrics = results_frame(results)
    baseline_carbon = results["cost_only"]["carbon"]
    model_policies = [key for key in EXPERIMENTS if key in results]
    best_policy = min(
        model_policies,
        key=lambda key: results[key]["carbon"],
        default=None,
    )
    best_saved = (
        100.0 * (baseline_carbon - results[best_policy]["carbon"]) / baseline_carbon
        if best_policy and baseline_carbon
        else 0.0
    )
    best_cost = min(
        model_policies,
        key=lambda key: results[key]["cost"],
        default=None,
    )
    best_model_violations = (
        results[best_policy].get("sla_violations", 0) if best_policy else 0
    )

    carbon_metric, saving_metric, cost_metric, sla_metric = st.columns(4)
    carbon_metric.metric(
        "Baseline emissions",
        f"{baseline_carbon / 1000:,.1f} kg",
    )
    saving_metric.metric(
        "Best carbon reduction",
        f"{best_saved:.1f}%",
        display_name(best_policy) if best_policy else "No trained model",
    )
    cost_metric.metric(
        "Lowest model cost",
        f"${results[best_cost]['cost']:,.2f}" if best_cost else "—",
        display_name(best_cost) if best_cost else None,
    )
    sla_metric.metric(
        "Best-carbon model SLA violations",
        f"{best_model_violations:,}",
    )

    left, right = st.columns(2)
    with left:
        carbon_chart = px.bar(
            metrics,
            x="Policy",
            y="Carbon (kg CO2e)",
            color="Policy",
            color_discrete_map=POLICY_COLORS,
            title="Emissions by scheduling policy",
            hover_data=["Carbon saved (%)", "SLA violations"],
        )
        carbon_chart.update_layout(showlegend=False, xaxis_title=None)
        st.plotly_chart(carbon_chart, width="stretch")
    with right:
        cost_chart = px.bar(
            metrics,
            x="Policy",
            y="Cost ($)",
            color="Policy",
            color_discrete_map=POLICY_COLORS,
            title="Scheduling cost by policy",
            hover_data=["Average delay (hours)", "SLA violations"],
        )
        cost_chart.update_layout(showlegend=False, xaxis_title=None)
        st.plotly_chart(cost_chart, width="stretch")

    tradeoff = px.scatter(
        metrics,
        x="Cost ($)",
        y="Carbon (kg CO2e)",
        color="Policy",
        color_discrete_map=POLICY_COLORS,
        hover_data=["Carbon saved (%)", "Average delay (hours)"],
        title="Cost–emissions trade-off",
    )
    st.plotly_chart(tradeoff, width="stretch")
    st.dataframe(metrics, hide_index=True, width="stretch")


def render_regions(results):
    region_rows = []
    for policy_key, values in results.items():
        counts = values.get("regions", {})
        for region_id, region in REGIONS.items():
            count = counts.get(str(region_id), counts.get(region_id, 0))
            region_rows.append(
                {
                    "Policy": display_name(policy_key),
                    "Region": region["name"],
                    "Tasks scheduled": count,
                }
            )
    region_frame = pd.DataFrame(region_rows)
    left, right = st.columns([1.2, 1])
    with left:
        distribution = px.bar(
            region_frame,
            x="Region",
            y="Tasks scheduled",
            color="Policy",
            barmode="group",
            color_discrete_map=POLICY_COLORS,
            title="Region choices across policies",
        )
        st.plotly_chart(distribution, width="stretch")
    with right:
        available = [
            policy
            for policy, values in results.items()
            if policy != "cost_only" and any(values.get("regions", {}).values())
        ]
        if not available:
            st.info("No model region assignments are available.")
            return
        selected_policy = st.selectbox(
            "Policy for region breakdown",
            available,
            format_func=display_name,
        )
        pie = px.pie(
            region_frame[region_frame["Policy"] == display_name(selected_policy)],
            names="Region",
            values="Tasks scheduled",
            color="Region",
            title=f"Region distribution: {display_name(selected_policy)}",
        )
        st.plotly_chart(pie, width="stretch")


def render_task_explorer(results):
    policies = [
        policy
        for policy, values in results.items()
        if values.get("tasks")
    ]
    if not policies:
        st.info("Task-level results are not present. Run the experiment to generate them.")
        return

    policy = st.selectbox("Policy", policies, format_func=display_name)
    task_rows = results[policy]["tasks"]
    task_frame = pd.DataFrame(task_rows)
    if task_frame.empty:
        st.info("This policy has no task-level records.")
        return

    view = task_frame.copy()
    view["task_id"] = view["task_id"].astype(int)
    low = int(view["task_id"].min())
    high = int(view["task_id"].max())
    selected_task_id = st.slider("Task ID", low, high, low)
    selected = view.loc[view["task_id"] == selected_task_id].iloc[0]
    detail_columns = st.columns(4)
    detail_columns[0].metric("Region", selected["region"])
    detail_columns[1].metric("Delay", f"{selected['delay_hours']} h")
    detail_columns[2].metric("Emissions", f"{selected['emissions']:.2f} g")
    detail_columns[3].metric("Cost", f"${selected['cost']:.3f}")

    if "sla_violation" in selected and selected["sla_violation"]:
        st.error("This task exceeded its deadline.")
    else:
        st.success("This task met its deadline.")

    scatter = px.scatter(
        view,
        x="delay_hours",
        y="emissions",
        color="region",
        hover_data=["task_id", "cost", "carbon_intensity", "sla_violation"],
        title="Task emissions and deferral",
    )
    st.plotly_chart(scatter, width="stretch")
    st.dataframe(view, hide_index=True, width="stretch")
    st.download_button(
        "Download task schedule CSV",
        view.to_csv(index=False).encode("utf-8"),
        file_name=f"{policy}_schedule.csv",
        mime="text/csv",
    )


def render_model_card(results):
    target_metrics = calculate_target_metrics(results)
    carbon_metric, sla_metric = st.columns(2)
    carbon_metric.metric(
        "Carbon reduction target (≥10%)",
        f"{target_metrics['carbon_saved_percent']:.1f}%",
        "PASS" if target_metrics["carbon_target_met"] else "FAIL",
    )
    sla_metric.metric(
        "SLA compliance target (≥95%)",
        f"{target_metrics['sla_compliance_percent']:.1f}%",
        "PASS" if target_metrics["sla_target_met"] else "FAIL",
    )
    st.caption(
        f"Targets are evaluated for the best-carbon PPO model: "
        f"{display_name(target_metrics['best_model'])}."
    )

    rows = []
    baseline_carbon = results["cost_only"]["carbon"]
    for policy in EXPERIMENTS:
        values = results[policy]
        carbon_saved = (
            100.0 * (baseline_carbon - values["carbon"]) / baseline_carbon
            if baseline_carbon
            else 0.0
        )
        compliance = 100.0 * (
            1.0
            - values["sla_violations"]
            / values.get("num_tasks", len(values.get("tasks", [])))
        )
        rows.append(
            {
                "Model": display_name(policy),
                "Carbon saved (%)": carbon_saved,
                "Carbon target": "PASS" if carbon_saved >= 10.0 else "FAIL",
                "SLA compliance (%)": compliance,
                "SLA target": "PASS" if compliance >= 95.0 else "FAIL",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_carbon_explorer(carbon_data):
    region_names = {
        REGIONS[region_id]["zone"]: REGIONS[region_id]["name"]
        for region_id in REGIONS
    }
    default_regions = list(region_names)
    selected_regions = st.multiselect(
        "Regions to compare",
        default_regions,
        default=default_regions,
        format_func=lambda zone: region_names[zone],
    )
    maximum_hours = min(len(carbon_data), 24 * 30)
    hours = st.slider(
        "Hours to display",
        min_value=min(24, maximum_hours),
        max_value=maximum_hours,
        value=maximum_hours,
        step=24 if maximum_hours >= 24 else 1,
    )
    if not selected_regions:
        st.info("Select at least one region to display carbon-intensity data.")
        return

    chart_data = carbon_data.loc[:, selected_regions].tail(hours)
    chart_data = chart_data.rename(columns=region_names).rename_axis("Timestamp").reset_index()
    line_chart = px.line(
        chart_data,
        x="Timestamp",
        y=list(chart_data.columns[1:]),
        labels={"value": "Carbon intensity (gCO2e/kWh)", "variable": "Region"},
        title="Regional carbon intensity over time",
    )
    st.plotly_chart(line_chart, width="stretch")
    latest = (
        carbon_data.loc[:, selected_regions]
        .iloc[-1]
        .rename(index=region_names)
        .rename_axis("Region")
        .reset_index(name="Carbon intensity (gCO2e/kWh)")
    )
    st.subheader("Latest readings")
    latest_chart = px.bar(
        latest,
        x="Region",
        y="Carbon intensity (gCO2e/kWh)",
        color="Region",
        title="Latest carbon intensity by region",
    )
    st.plotly_chart(latest_chart, width="stretch")
    st.caption(
        f"Showing {len(chart_data):,} of {len(carbon_data):,} hourly observations."
    )


def main():
    st.title("🌱 Carbon-Aware Cloud Scheduler")
    st.write(
        "Explore regional carbon intensity, compare scheduling strategies, "
        "and train cost-focused, balanced, and carbon-focused PPO models."
    )

    with st.sidebar:
        st.header("Experiment controls")
        training_steps = st.number_input(
            "Training timesteps per model",
            min_value=2048,
            max_value=500_000,
            value=150_000,
            step=2048,
            help="Each of the three PPO models receives this many training timesteps.",
        )
        task_count = st.number_input(
            "Tasks per workload",
            min_value=NUM_TASKS,
            max_value=5000,
            value=NUM_TASKS,
            step=1000,
        )
        workload_source = st.selectbox(
            "Workload source",
            ["synthetic", "google", "alibaba"],
            help=(
                "Google and Alibaba are CSV adapters that expect task_id, "
                "arrival_time, cpu_req, duration, and deadline columns."
            ),
        )
        trace_path = (
            st.text_input("CSV trace path")
            if workload_source != "synthetic"
            else None
        )
        train_button = st.button(
            "Train and evaluate all models",
            type="primary",
            width="stretch",
        )
        st.caption("Training runs synchronously and may take several minutes.")
        st.divider()
        st.caption("Regional CSV data and generated models remain on this machine.")

    try:
        carbon_data = get_carbon_data()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()
    except ValueError as error:
        st.error(str(error))
        st.stop()

    if train_button:
        with st.spinner(
            "Training three PPO models and evaluating them. Keep this page open..."
        ):
            results = train_and_evaluate(
                total_timesteps=int(training_steps),
                num_tasks=int(task_count),
                workload_source=workload_source,
                trace_path=trace_path,
            )
        st.session_state["scheduler_results"] = results
        st.success("All models trained and evaluated.")

    results = st.session_state.get("scheduler_results")
    if results is None:
        results = load_saved_results()
    if results is None:
        st.info(
            "No saved comparison is available yet. Start a run from the sidebar, "
            "or use the carbon explorer while you decide on settings."
        )

    if results and "workload_scenarios" in results:
        scenario = st.selectbox(
            "Evaluation workload scenario",
            list(results["workload_scenarios"]),
            index=list(results["workload_scenarios"]).index("medium"),
            format_func=str.title,
        )
        active_results = results["workload_scenarios"][scenario]
        st.caption(f"Workload source: {results.get('workload_source', 'unknown')}")
    else:
        active_results = results

    if active_results and "baseline" in active_results:
        active_results["cost_only"] = active_results.pop("baseline")

    tabs = st.tabs(
        ["Overview", "Region choices", "Task explorer", "Model card", "Carbon explorer"]
    )
    with tabs[0]:
        if active_results:
            render_overview(active_results)
        else:
            st.write("Train the policies to populate the comparison dashboard.")
    with tabs[1]:
        if active_results:
            render_regions(active_results)
        else:
            st.write("Train the policies to compare region assignments.")
    with tabs[2]:
        if active_results:
            render_task_explorer(active_results)
        else:
            st.write("Train the policies to explore individual task assignments.")
    with tabs[3]:
        if active_results:
            render_model_card(active_results)
        else:
            st.write("Train policies to populate the model card.")
    with tabs[4]:
        render_carbon_explorer(carbon_data)


if __name__ == "__main__":
    main()
