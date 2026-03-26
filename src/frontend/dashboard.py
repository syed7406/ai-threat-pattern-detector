from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

import dash
from dash import Dash, Input, Output, State, dcc, html, dash_table, ctx
import pandas as pd
import plotly.express as px
import requests

API_URL = "http://127.0.0.1:8000"

app: Dash = dash.Dash(__name__, title="AI Cyber Threat Pattern Detector")

PAGE_STYLE = {
    "minHeight": "100vh",
    "margin": "0",
    "padding": "28px",
    "background": "linear-gradient(135deg, #0f172a 0%, #111827 40%, #1e293b 100%)",
    "fontFamily": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif",
}

CONTAINER_STYLE = {
    "maxWidth": "1220px",
    "margin": "0 auto",
}

CARD_STYLE = {
    "backgroundColor": "#ffffff",
    "borderRadius": "14px",
    "padding": "16px",
    "boxShadow": "0 8px 26px rgba(15, 23, 42, 0.14)",
}

BUTTON_BASE_STYLE = {
    "border": "none",
    "padding": "10px 16px",
    "borderRadius": "10px",
    "color": "white",
    "fontWeight": "600",
    "fontSize": "14px",
    "cursor": "pointer",
}

BUTTON_PRIMARY_STYLE = {
    **BUTTON_BASE_STYLE,
    "background": "linear-gradient(90deg, #2563eb, #1d4ed8)",
}

BUTTON_SECONDARY_STYLE = {
    **BUTTON_BASE_STYLE,
    "background": "linear-gradient(90deg, #0ea5e9, #0284c7)",
}

BUTTON_DANGER_STYLE = {
    **BUTTON_BASE_STYLE,
    "background": "linear-gradient(90deg, #ef4444, #dc2626)",
}

BUTTON_SUCCESS_STYLE = {
    **BUTTON_BASE_STYLE,
    "background": "linear-gradient(90deg, #16a34a, #15803d)",
}

app.layout = html.Div(
    [
        html.Div(
            [
                html.H2(
                    "AI Cyber Threat Pattern Detector",
                    style={"margin": "0", "color": "#e2e8f0", "fontWeight": "700", "letterSpacing": "0.3px"},
                ),
                html.P(
                    "Live anomaly monitoring, alerting, and AI-powered threat explanation",
                    style={"margin": "8px 0 0", "color": "#cbd5e1", "fontSize": "15px"},
                ),
            ],
            style={"marginBottom": "16px"},
        ),
        html.Div(
            [
                html.Div(id="dataset-status", style={"fontWeight": "600", "color": "#0f172a"}),
            ],
            style={**CARD_STYLE, "marginBottom": "14px"},
        ),
        html.Div(
            [
                html.Button("Start Simulation", id="toggle-btn", n_clicks=0, style=BUTTON_PRIMARY_STYLE),
                html.Button("Add One Log", id="single-btn", n_clicks=0, style={**BUTTON_SECONDARY_STYLE, "marginLeft": "10px"}),
                html.Button("Inject Demo Attack", id="demo-btn", n_clicks=0, style={**BUTTON_DANGER_STYLE, "marginLeft": "10px"}),
                html.Button("Capture Live Traffic", id="live-btn", n_clicks=0, style={**BUTTON_SUCCESS_STYLE, "marginLeft": "10px"}),
            ],
            style={**CARD_STYLE, "marginBottom": "14px"},
        ),
        html.Div(
            [
                html.Div([html.Div("Total Events", style={"color": "#64748b", "fontSize": "13px"}), html.Div(id="kpi-total", style={"fontSize": "26px", "fontWeight": "700", "color": "#0f172a"})], style={**CARD_STYLE, "flex": "1"}),
                html.Div([html.Div("Anomalies", style={"color": "#64748b", "fontSize": "13px"}), html.Div(id="kpi-anomaly", style={"fontSize": "26px", "fontWeight": "700", "color": "#b91c1c"})], style={**CARD_STYLE, "flex": "1"}),
                html.Div([html.Div("Normal", style={"color": "#64748b", "fontSize": "13px"}), html.Div(id="kpi-normal", style={"fontSize": "26px", "fontWeight": "700", "color": "#166534"})], style={**CARD_STYLE, "flex": "1"}),
                html.Div([html.Div("Anomaly Rate", style={"color": "#64748b", "fontSize": "13px"}), html.Div(id="kpi-rate", style={"fontSize": "26px", "fontWeight": "700", "color": "#7c3aed"})], style={**CARD_STYLE, "flex": "1"}),
            ],
            style={"display": "flex", "gap": "12px", "marginBottom": "14px"},
        ),
        dcc.Interval(id="stream-interval", interval=2000, disabled=True),
        dcc.Store(id="running-state", data=False),
        dcc.Store(id="event-store", data=[]),
        dcc.Store(id="training-source-store", data="unknown"),
        html.Div(id="latest-alert", style={**CARD_STYLE, "fontWeight": "700", "marginBottom": "14px"}),
        html.Div(
            [
                html.H4("Latest Predictions", style={"margin": "0 0 12px", "color": "#0f172a"}),
                dash_table.DataTable(
                    id="events-table",
                    columns=[
                        {"name": "Timestamp", "id": "timestamp"},
                        {"name": "Label", "id": "label"},
                        {"name": "Confidence", "id": "confidence"},
                        {"name": "RF Prob", "id": "rf_probability"},
                        {"name": "Mode", "id": "mode"},
                        {"name": "Explanation", "id": "explanation"},
                    ],
                    page_size=10,
                    style_header={"backgroundColor": "#0f172a", "color": "#e2e8f0", "fontWeight": "700", "border": "none"},
                    style_cell={"textAlign": "left", "whiteSpace": "normal", "height": "auto", "border": "none", "padding": "10px", "fontSize": "13px"},
                    style_data={"backgroundColor": "#ffffff", "color": "#111827"},
                    style_data_conditional=[
                        {
                            "if": {"filter_query": "{label} = anomaly"},
                            "backgroundColor": "#fee2e2",
                            "color": "#7f1d1d",
                            "fontWeight": "600",
                        },
                        {
                            "if": {"filter_query": "{label} = normal"},
                            "backgroundColor": "#dcfce7",
                            "color": "#14532d",
                        },
                    ],
                ),
            ],
            style={**CARD_STYLE, "marginBottom": "14px"},
        ),
        html.Div(
            [
                html.Div(
                    [
                        html.H4("Anomaly Trend", style={"margin": "0 0 10px", "color": "#0f172a"}),
                        dcc.Graph(id="trend-chart", config={"displayModeBar": False}),
                    ],
                    style={**CARD_STYLE, "flex": "2"},
                ),
                html.Div(
                    [
                        html.H4("Label Distribution", style={"margin": "0 0 10px", "color": "#0f172a"}),
                        dcc.Graph(id="label-chart", config={"displayModeBar": False}),
                    ],
                    style={**CARD_STYLE, "flex": "1"},
                ),
            ],
            style={"display": "flex", "gap": "12px"},
        ),
    ],
    style=PAGE_STYLE,
)

app.layout = html.Div([html.Div(app.layout.children, style=CONTAINER_STYLE)], style=PAGE_STYLE)


def _to_number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _inject_demo_attack(log_payload: Dict[str, Any]) -> Dict[str, Any]:
    modified = dict(log_payload)

    def set_numeric(field: str, value: float) -> None:
        if field in modified:
            modified[field] = value

    def scale_numeric(field: str, factor: float, fallback: float) -> None:
        if field in modified:
            current = _to_number(modified[field])
            modified[field] = (current * factor) if current is not None else fallback

    for candidate in ["src_bytes", "dst_bytes", "total_fwd_packets", "total_backward_packets", "Flow Bytes/s", "Flow Packets/s"]:
        scale_numeric(candidate, factor=18.0, fallback=250000.0)

    for candidate in ["count", "srv_count", "Dst Port", "Destination Port"]:
        scale_numeric(candidate, factor=6.0, fallback=600.0)

    set_numeric("serror_rate", 0.95)
    set_numeric("rerror_rate", 0.85)

    if "flag" in modified:
        modified["flag"] = "S0"
    if "protocol_type" in modified:
        modified["protocol_type"] = "udp"
    if "service" in modified:
        modified["service"] = "http"

    if "Label" in modified:
        modified["Label"] = "DDoS"

    return modified


def fetch_prediction(mode: str = "sample") -> Dict[str, Any]:
    if mode == "live":
        pred_response = requests.post(f"{API_URL}/predict-live", json={"capture_seconds": 2.0}, timeout=20)
        pred_response.raise_for_status()
        pred = pred_response.json()
        event_mode = "live_capture" if pred.get("input_source") == "connected_network" else "live_fallback"
    else:
        sample_response = requests.get(f"{API_URL}/sample-log", timeout=10)
        sample_response.raise_for_status()
        log_payload = sample_response.json()["log"]

        if mode == "demo":
            log_payload = _inject_demo_attack(log_payload)

        pred_response = requests.post(f"{API_URL}/predict", json={"log": log_payload}, timeout=10)
        pred_response.raise_for_status()
        pred = pred_response.json()
        event_mode = "demo_attack" if mode == "demo" else "normal_stream"

    return {
        "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "label": pred["prediction"]["label"],
        "confidence": pred["prediction"]["confidence"],
        "rf_probability": round(pred["evidence"]["rf_probability"], 4),
        "explanation": pred["explanation"],
        "training_dataset_source": pred.get("training_dataset_source", "unknown"),
        "mode": event_mode,
    }


def fetch_status() -> Dict[str, Any]:
    response = requests.get(f"{API_URL}/status", timeout=5)
    response.raise_for_status()
    return response.json()


@app.callback(
    Output("running-state", "data"),
    Output("stream-interval", "disabled"),
    Output("toggle-btn", "children"),
    Input("toggle-btn", "n_clicks"),
    State("running-state", "data"),
    prevent_initial_call=True,
)
def toggle_stream(_, running):
    next_running = not running
    return next_running, (not next_running), ("Stop Simulation" if next_running else "Start Simulation")


@app.callback(
    Output("event-store", "data"),
    Output("training-source-store", "data"),
    Input("stream-interval", "n_intervals"),
    Input("single-btn", "n_clicks"),
    Input("demo-btn", "n_clicks"),
    Input("live-btn", "n_clicks"),
    State("event-store", "data"),
    State("training-source-store", "data"),
    prevent_initial_call=True,
)
def add_event(_, __, ___, ____, events: List[Dict[str, Any]], training_source: str):
    if events is None:
        events = []

    latest_training_source = training_source or "unknown"
    trigger_id = ctx.triggered_id
    if trigger_id == "demo-btn":
        mode = "demo"
    elif trigger_id == "live-btn":
        mode = "live"
    else:
        mode = "sample"

    try:
        event = fetch_prediction(mode=mode)
        events.append(event)
        latest_training_source = event.get("training_dataset_source", latest_training_source)
    except Exception as error:
        events.append(
            {
                "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
                "label": "error",
                "confidence": 0,
                "rf_probability": 0,
                "mode": "error",
                "explanation": f"Could not fetch prediction: {error}",
                "training_dataset_source": latest_training_source,
            }
        )

    return events[-100:], latest_training_source


@app.callback(
    Output("dataset-status", "children"),
    Input("event-store", "data"),
    State("training-source-store", "data"),
)
def refresh_dataset_status(_, training_source: str):
    try:
        status = fetch_status()
        model_state = "loaded" if status.get("model_loaded") else "not loaded"
        live_state = "enabled" if status.get("live_capture_supported") else "not available"
        return (
            "Config dataset: "
            f"{status.get('config_dataset_source', 'unknown')} | "
            f"Model: {model_state} | "
            f"Training dataset: {status.get('training_dataset_source', training_source or 'unknown')} | "
            f"Live capture: {live_state}"
        )
    except Exception:
        return f"Config dataset: unknown | Model: unreachable | Training dataset: {training_source or 'unknown'}"


@app.callback(
    Output("kpi-total", "children"),
    Output("kpi-anomaly", "children"),
    Output("kpi-normal", "children"),
    Output("kpi-rate", "children"),
    Output("events-table", "data"),
    Output("latest-alert", "children"),
    Output("latest-alert", "style"),
    Output("trend-chart", "figure"),
    Output("label-chart", "figure"),
    Input("event-store", "data"),
)
def refresh_dashboard(events: List[Dict[str, Any]]):
    events = events or []

    if not events:
        empty_df = pd.DataFrame(columns=["timestamp", "label", "confidence", "rf_probability", "mode", "explanation"])
        return "0", "0", "0", "0%", [], "No events yet.", {**CARD_STYLE, "fontWeight": "700", "color": "#0f172a"}, px.line(empty_df), px.pie(empty_df)

    df = pd.DataFrame(events)
    latest = df.iloc[-1].to_dict()
    total_events = len(df)
    anomalies = int((df["label"] == "anomaly").sum())
    normal_events = int((df["label"] == "normal").sum())
    anomaly_rate = f"{((anomalies / max(total_events, 1)) * 100):.1f}%"

    if latest["label"] == "anomaly":
        prefix = "DEMO ALERT" if latest.get("mode") == "demo_attack" else "ALERT"
        alert_text = f"{prefix}: Suspicious pattern detected at {latest['timestamp']}. {latest['explanation']}"
        alert_style = {**CARD_STYLE, "fontWeight": "700", "backgroundColor": "#fee2e2", "color": "#7f1d1d"}
    elif latest["label"] == "error":
        alert_text = latest["explanation"]
        alert_style = {**CARD_STYLE, "fontWeight": "700", "backgroundColor": "#fef3c7", "color": "#78350f"}
    else:
        alert_text = f"Normal traffic at {latest['timestamp']}."
        alert_style = {**CARD_STYLE, "fontWeight": "700", "backgroundColor": "#dcfce7", "color": "#14532d"}

    trend_df = df.copy()
    trend_df["is_anomaly"] = (trend_df["label"] == "anomaly").astype(int)
    trend_chart = px.line(
        trend_df,
        x="timestamp",
        y="is_anomaly",
        markers=True,
        color_discrete_sequence=["#2563eb"],
    )
    trend_chart.update_layout(
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        paper_bgcolor="white",
        plot_bgcolor="white",
        yaxis_title="Anomaly (0/1)",
        xaxis_title="Time",
    )

    label_chart = px.pie(
        df,
        names="label",
        color="label",
        color_discrete_map={"normal": "#16a34a", "anomaly": "#dc2626", "error": "#d97706"},
        hole=0.45,
    )
    label_chart.update_layout(margin={"l": 10, "r": 10, "t": 10, "b": 10}, paper_bgcolor="white")

    return (
        str(total_events),
        str(anomalies),
        str(normal_events),
        anomaly_rate,
        df.to_dict(orient="records")[-10:],
        alert_text,
        alert_style,
        trend_chart,
        label_chart,
    )


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
