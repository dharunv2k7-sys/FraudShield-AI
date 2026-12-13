"""FraudShield AI — Interactive Financial Fraud Intelligence Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from fraudshield.config import ARTIFACTS_DIR, DATA_DIR
from fraudshield.data.loader import load_and_normalize_csv, summarize_dataset
from fraudshield.features.graph_features import extract_suspicious_network
from fraudshield.pipeline import FraudShieldPipeline


st.set_page_config(
    page_title="FraudShield AI | Financial Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f3d56 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        border: 1px solid #334155;
        margin-bottom: 1.2rem;
    }
    .main-header h1 {
        color: #f8fafc;
        margin: 0;
        font-size: 1.9rem;
    }
    .main-header p {
        color: #94a3b8;
        margin: 0.35rem 0 0 0;
        font-size: 0.98rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_or_train_pipeline() -> FraudShieldPipeline:
    if (ARTIFACTS_DIR / "fraudshield_pipeline.joblib").exists():
        return FraudShieldPipeline.load(ARTIFACTS_DIR)
    return FraudShieldPipeline.train_and_evaluate(save_artifacts=True)


@st.cache_data
def load_scored_transactions(_pipeline: FraudShieldPipeline) -> pd.DataFrame:
    scored_path = DATA_DIR / "scored_transactions.csv"
    if scored_path.exists():
        return pd.read_csv(scored_path)
    raw_path = DATA_DIR / "transactions.csv"
    if raw_path.exists():
        return _pipeline.score_dataframe(pd.read_csv(raw_path))
    from fraudshield.data.generator import generate_transaction_dataset

    raw_df = generate_transaction_dataset(_pipeline.config)
    return _pipeline.score_dataframe(raw_df)


def render_plotly_network(subgraph: dict) -> go.Figure:
    nodes = subgraph["nodes"]
    edges = subgraph["edges"]
    pos_map = {n["id"]: (n["x"], n["y"]) for n in nodes}

    edge_traces = []
    color_by_rel = {
        "transacted_with": "rgba(239, 68, 68, 0.55)",
        "used_device": "rgba(245, 158, 11, 0.55)",
        "from_ip": "rgba(56, 189, 248, 0.50)",
    }
    for rel, color in color_by_rel.items():
        ex, ey = [], []
        for e in edges:
            if e["relation"] == rel and e["source"] in pos_map and e["target"] in pos_map:
                x0, y0 = pos_map[e["source"]]
                x1, y1 = pos_map[e["target"]]
                ex.extend([x0, x1, None])
                ey.extend([y0, y1, None])
        edge_traces.append(
            go.Scatter(
                x=ex,
                y=ey,
                line=dict(width=1.4, color=color),
                hoverinfo="none",
                mode="lines",
                name=rel.replace("_", " ").title(),
            )
        )

    kind_styles = {
        "account": ("#ef4444", "circle", "Account"),
        "merchant": ("#3b82f6", "diamond", "Merchant"),
        "device": ("#f59e0b", "square", "Device"),
        "ip": ("#06b6d4", "triangle-up", "IP Address"),
    }
    node_traces = []
    for kind, (color, symbol, label) in kind_styles.items():
        sub = [n for n in nodes if n["kind"] == kind]
        if not sub:
            continue
        node_traces.append(
            go.Scatter(
                x=[n["x"] for n in sub],
                y=[n["y"] for n in sub],
                mode="markers",
                name=label,
                marker=dict(
                    color=color,
                    symbol=symbol,
                    size=[min(30, 10 + n["degree"] * 2.5) for n in sub],
                    line=dict(width=1.2, color="#0f172a"),
                ),
                text=[
                    f"<b>{n['label']}</b><br>Type: {n['kind']}<br>Risk: {n['risk']:.2%}<br>"
                    f"Degree: {n['degree']}<br>Tx Count: {n['tx_count']}<br>Volume: ${n['total_amount']:,.2f}"
                    for n in sub
                ],
                hoverinfo="text",
            )
        )

    fig = go.Figure(data=edge_traces + node_traces)
    fig.update_layout(
        template="plotly_dark",
        height=600,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig


def render_pyvis_html(subgraph: dict) -> str:
    net = Network(height="580px", width="100%", bgcolor="#0b1120", font_color="#e2e8f0")
    net.barnes_hut(gravity=-3200, central_gravity=0.3, spring_length=110)

    kind_colors = {
        "account": "#ef4444",
        "merchant": "#3b82f6",
        "device": "#f59e0b",
        "ip": "#06b6d4",
    }
    kind_shapes = {
        "account": "dot",
        "merchant": "diamond",
        "device": "square",
        "ip": "triangle",
    }
    for n in subgraph["nodes"]:
        title = (
            f"{n['label']} ({n['kind']}) | Risk: {n['risk']:.1%} | "
            f"Degree: {n['degree']} | Tx: {n['tx_count']} | ${n['total_amount']:,.2f}"
        )
        net.add_node(
            n["id"],
            label=n["label"],
            color=kind_colors.get(n["kind"], "#94a3b8"),
            shape=kind_shapes.get(n["kind"], "dot"),
            size=min(34, 12 + n["degree"] * 3),
            title=title,
        )

    edge_colors = {
        "transacted_with": "#f87171",
        "used_device": "#fbbf24",
        "from_ip": "#38bdf8",
    }
    for e in subgraph["edges"]:
        title = f"{e['relation']} | Risk: {e['risk']:.1%} | Amount: ${e['amount']:,.2f} | Pattern: {e['fraud_type']}"
        net.add_edge(
            e["source"],
            e["target"],
            color=edge_colors.get(e["relation"], "#64748b"),
            title=title,
            width=1.8 if e["relation"] == "transacted_with" else 1.2,
        )
    return net.generate_html()


def main() -> None:
    st.markdown(
        """
        <div class="main-header">
            <h1>🛡️ FraudShield AI — Intelligent Financial Fraud Detection</h1>
            <p>Hybrid Machine Learning (LightGBM) + Deep Learning Anomaly Detection (Autoencoder &amp; Isolation Forest) + Graph ML (GraphSAGE)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pipeline = load_or_train_pipeline()
    scored_df = load_scored_transactions(pipeline)
    report = pipeline.metrics_report

    with st.sidebar:
        st.header("⚙️ Controls & Upload")
        uploaded_file = st.file_uploader("Upload Custom Transaction CSV", type=["csv"])
        if uploaded_file is not None:
            try:
                custom_df = load_and_normalize_csv(uploaded_file)
                scored_df = pipeline.score_dataframe(custom_df)
                st.success(f"Scored {len(scored_df):,} uploaded transactions.")
            except Exception as exc:
                st.error(f"Could not process CSV: {exc}")

        risk_filter = st.slider("Suspicious Network Risk Threshold", 0.30, 0.95, 0.65, 0.05)
        max_net_tx = st.slider("Max Suspicious Transactions in Graph", 25, 200, 90, 15)

        if st.button("🔄 Retrain Models on Fresh Simulation"):
            st.cache_resource.clear()
            st.cache_data.clear()
            FraudShieldPipeline.train_and_evaluate(save_artifacts=True)
            st.rerun()

    # Executive KPI Row
    total_tx = len(scored_df)
    flagged_tx = int((scored_df["fraud_probability"] >= pipeline.config.threshold_high).sum())
    critical_tx = int((scored_df["risk_tier"] == "CRITICAL").sum())
    avg_prob = float(scored_df["fraud_probability"].mean())
    ens_auc = report["models"]["fraudshield_ensemble"]["roc_auc"]
    unseen_rec = report["unseen_fraud_benchmark"].get("ensemble_recall_at_medium", 0.0)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Transactions Analyzed", f"{total_tx:,}")
    k2.metric("High/Critical Flagged", f"{flagged_tx:,}", f"{critical_tx:,} critical")
    k3.metric("Mean Fraud Probability", f"{avg_prob:.2%}")
    k4.metric("Ensemble ROC-AUC", f"{ens_auc:.4f}")
    k5.metric("Unseen Fraud Recall", f"{unseen_rec:.1%}")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Dataset & Behavioral Patterns",
            "🧠 ML + DL + Graph ML Benchmark",
            "🕸️ Suspicious Transaction Network",
            "⚡ Live Scorer & Batch Export",
        ]
    )

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            fig_amt = px.histogram(
                scored_df,
                x="amount",
                color="risk_tier",
                nbins=50,
                log_y=True,
                title="Transaction Amount Distribution by Risk Tier",
                color_discrete_map={"LOW": "#22c55e", "MEDIUM": "#eab308", "HIGH": "#f97316", "CRITICAL": "#ef4444"},
                template="plotly_dark",
            )
            st.plotly_chart(fig_amt, use_container_width=True)

        with c2:
            temp = scored_df.copy()
            temp["hour"] = pd.to_datetime(temp["timestamp"]).dt.hour
            hourly = temp.groupby("hour")[["fraud_probability", "anomaly_probability"]].mean().reset_index()
            fig_hr = px.line(
                hourly,
                x="hour",
                y=["fraud_probability", "anomaly_probability"],
                markers=True,
                title="Average Fraud & Anomaly Probability by Hour of Day",
                template="plotly_dark",
            )
            st.plotly_chart(fig_hr, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            cat_risk = (
                scored_df.groupby("merchant_category")["fraud_probability"]
                .mean()
                .sort_values(ascending=True)
                .reset_index()
            )
            fig_cat = px.bar(
                cat_risk,
                x="fraud_probability",
                y="merchant_category",
                orientation="h",
                title="Average Fraud Risk by Merchant Category",
                color="fraud_probability",
                color_continuous_scale="Reds",
                template="plotly_dark",
            )
            st.plotly_chart(fig_cat, use_container_width=True)

        with c4:
            # Pattern breakdown
            pattern_counts = {}
            for p_str in scored_df["suspicious_patterns"].astype(str):
                if p_str != "NONE":
                    for tag in p_str.split("; "):
                        pattern_counts[tag] = pattern_counts.get(tag, 0) + 1
            pat_df = pd.DataFrame(
                sorted(pattern_counts.items(), key=lambda x: x[1], reverse=True),
                columns=["Pattern", "Detections"],
            )
            if not pat_df.empty:
                fig_pat = px.bar(
                    pat_df,
                    x="Detections",
                    y="Pattern",
                    orientation="h",
                    title="Detected Suspicious Transaction Patterns",
                    color="Detections",
                    color_continuous_scale="OrRd",
                    template="plotly_dark",
                )
                st.plotly_chart(fig_pat, use_container_width=True)
            else:
                st.info("No suspicious rule/behavioral patterns triggered in this dataset.")

        st.subheader("Top Flagged Suspicious Transactions")
        st.dataframe(
            scored_df.sort_values("fraud_probability", ascending=False)
            .head(25)[
                [
                    "transaction_id",
                    "timestamp",
                    "account_id",
                    "amount",
                    "channel",
                    "merchant_category",
                    "country",
                    "fraud_probability",
                    "ml_probability",
                    "anomaly_probability",
                    "graph_probability",
                    "risk_tier",
                    "suspicious_patterns",
                ]
            ],
            use_container_width=True,
        )

    with tab2:
        st.subheader("Model Architecture Comparison (Test Split)")
        models_df = pd.DataFrame(
            [
                {"Model": name.replace("_", " ").title(), **{k: v for k, v in vals.items() if k != "confusion_matrix"}}
                for name, vals in report["models"].items()
            ]
        )
        st.dataframe(models_df, use_container_width=True)

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            melted = models_df.melt(id_vars="Model", value_vars=["roc_auc", "pr_auc", "precision", "recall", "f1"])
            fig_m = px.bar(
                melted,
                x="variable",
                y="value",
                color="Model",
                barmode="group",
                title="ROC-AUC, PR-AUC, Precision, Recall & F1 Comparison",
                template="plotly_dark",
            )
            st.plotly_chart(fig_m, use_container_width=True)

        with m_col2:
            if report.get("by_fraud_type"):
                ft_df = pd.DataFrame(
                    [{"fraud_type": k, **v} for k, v in report["by_fraud_type"].items()]
                )
                fig_ft = px.bar(
                    ft_df,
                    x="fraud_type",
                    y=["avg_fraud_probability", "avg_anomaly_probability", "avg_graph_probability"],
                    barmode="group",
                    title="Detection Probability by Fraud Typology (Including Zero-Day Unseen)",
                    template="plotly_dark",
                )
                st.plotly_chart(fig_ft, use_container_width=True)

        st.subheader("Zero-Day / Previously Unseen Fraud Detection Benchmark")
        unseen = report.get("unseen_fraud_benchmark", {})
        u1, u2, u3, u4 = st.columns(4)
        u1.metric("Held-Out Unseen Fraud Cases", unseen.get("count", 0))
        u2.metric("Tabular ML Alone (Recall)", f"{unseen.get('ml_recall_at_0_50', 0.0):.1%}")
        u3.metric("Deep Anomaly Detector (Recall)", f"{unseen.get('anomaly_recall_at_0_55', 0.0):.1%}")
        u4.metric("Hybrid Ensemble (Recall @ Med)", f"{unseen.get('ensemble_recall_at_medium', 0.0):.1%}")

        t_col1, t_col2 = st.columns(2)
        with t_col1:
            imp_items = list(report.get("feature_importances", {}).items())[:12]
            imp_df = pd.DataFrame(imp_items, columns=["Feature", "Importance"])
            fig_imp = px.bar(
                imp_df.iloc[::-1],
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top Behavioral & Graph Feature Importances",
                template="plotly_dark",
            )
            st.plotly_chart(fig_imp, use_container_width=True)

        with t_col2:
            curves = report.get("training_curves", {})
            curve_df = pd.DataFrame(
                {
                    "Epoch": list(range(1, len(curves.get("autoencoder_loss", [])) + 1)),
                    "Deep Autoencoder Loss": curves.get("autoencoder_loss", []),
                }
            )
            if not curve_df.empty:
                fig_loss = px.line(
                    curve_df,
                    x="Epoch",
                    y="Deep Autoencoder Loss",
                    markers=True,
                    title="Deep Autoencoder Convergence (Normal-Only Training)",
                    template="plotly_dark",
                )
                st.plotly_chart(fig_loss, use_container_width=True)

    with tab3:
        st.subheader("Interactive Suspicious Transaction Network")
        subgraph = extract_suspicious_network(
            df=scored_df,
            scores=scored_df["fraud_probability"].to_numpy(dtype=float),
            min_risk_score=risk_filter,
            max_transactions=max_net_tx,
        )
        ns = subgraph["summary"]
        s1, s2, s3 = st.columns(3)
        s1.metric("Subgraph Nodes", ns["total_nodes"])
        s2.metric("Entity Links", ns["total_edges"])
        s3.metric("Suspicious Connected Rings", ns["detected_rings"])

        viz_mode = st.radio("Network Renderer", ["Interactive Physics Graph (PyVis)", "Interactive Vector Graph (Plotly)"], horizontal=True)
        if viz_mode == "Interactive Physics Graph (PyVis)":
            html_str = render_pyvis_html(subgraph)
            components.html(html_str, height=600, scrolling=False)
        else:
            st.plotly_chart(render_plotly_network(subgraph), use_container_width=True)

        if subgraph["rings"]:
            st.subheader("Detected Suspicious Fraud Rings & Shared-Entity Clusters")
            rings_df = pd.DataFrame(
                [
                    {
                        "Ring ID": r["ring_id"],
                        "Connected Entities": r["size"],
                        "Account Count": len(r["accounts"]),
                        "Average Risk": r["avg_risk"],
                        "Accounts": ", ".join(r["accounts"][:10]) + ("..." if len(r["accounts"]) > 10 else ""),
                    }
                    for r in subgraph["rings"]
                ]
            )
            st.dataframe(rings_df, use_container_width=True)

    with tab4:
        st.subheader("Real-Time Transaction Fraud Probability Scorer")
        presets = {
            "Legitimate Domestic Grocery": {
                "account_id": "ACC_0005",
                "merchant_id": "MRC_0002",
                "recipient_account_id": "MRC_0002",
                "device_id": "DEV_0005",
                "ip_address": "172.25.10.12",
                "amount": 64.50,
                "channel": "card_present",
                "merchant_category": "groceries",
                "country": "US",
                "is_international": 0,
                "timestamp": "2026-01-30T14:22:00",
            },
            "Account Takeover (New Device + Foreign High Value)": {
                "account_id": "ACC_0012",
                "merchant_id": "MRC_0040",
                "recipient_account_id": "MRC_0040",
                "device_id": "DEV_ATO_999",
                "ip_address": "172.222.44.91",
                "amount": 6850.00,
                "channel": "online_web",
                "merchant_category": "luxury_goods",
                "country": "NG",
                "is_international": 1,
                "timestamp": "2026-01-30T02:41:00",
            },
            "Structuring / Smurfing (Near $10k Threshold)": {
                "account_id": "ACC_0020",
                "merchant_id": "MRC_0011",
                "recipient_account_id": "EXT_MULE_01",
                "device_id": "DEV_0020",
                "ip_address": "172.30.12.4",
                "amount": 9750.00,
                "channel": "wire_transfer",
                "merchant_category": "wire_remittance",
                "country": "US",
                "is_international": 0,
                "timestamp": "2026-01-30T16:05:00",
            },
            "Zero-Day Crypto Drain (Unseen Pattern)": {
                "account_id": "ACC_0050",
                "merchant_id": "MRC_0088",
                "recipient_account_id": "CRYPTO_VAULT_01",
                "device_id": "DEV_ZERODAY_NEW_88",
                "ip_address": "172.250.88.19",
                "amount": 19800.00,
                "channel": "wire_transfer",
                "merchant_category": "crypto_exchange",
                "country": "RU",
                "is_international": 1,
                "timestamp": "2026-01-30T03:12:00",
            },
        }
        selected_preset = st.selectbox("Load Scenario Preset", list(presets.keys()))
        p = presets[selected_preset]

        with st.form("live_tx_form"):
            fc1, fc2, fc3 = st.columns(3)
            acc_id = fc1.text_input("Account ID", value=p["account_id"])
            rec_id = fc2.text_input("Recipient / Merchant ID", value=p["recipient_account_id"])
            amount = fc3.number_input("Amount (USD)", min_value=1.0, max_value=100000.0, value=float(p["amount"]), step=25.0)

            fc4, fc5, fc6 = st.columns(3)
            dev_id = fc4.text_input("Device ID", value=p["device_id"])
            ip_addr = fc5.text_input("IP Address", value=p["ip_address"])
            country = fc6.selectbox("Country", ["US", "UK", "CA", "DE", "IN", "SG", "NG", "RU", "BR", "UA"], index=["US", "UK", "CA", "DE", "IN", "SG", "NG", "RU", "BR", "UA"].index(p["country"]) if p["country"] in ["US", "UK", "CA", "DE", "IN", "SG", "NG", "RU", "BR", "UA"] else 0)

            fc7, fc8, fc9 = st.columns(3)
            channel = fc7.selectbox("Channel", ["card_present", "online_web", "mobile_app", "wire_transfer", "p2p_transfer", "atm"], index=["card_present", "online_web", "mobile_app", "wire_transfer", "p2p_transfer", "atm"].index(p["channel"]))
            category = fc8.selectbox("Merchant Category", ["groceries", "dining", "utilities", "electronics", "travel", "luxury_goods", "crypto_exchange", "gaming", "wire_remittance", "pharmacy"], index=["groceries", "dining", "utilities", "electronics", "travel", "luxury_goods", "crypto_exchange", "gaming", "wire_remittance", "pharmacy"].index(p["merchant_category"]))
            ts_str = fc9.text_input("Timestamp (ISO)", value=p["timestamp"])

            submitted = st.form_submit_button("🔍 Score Transaction")

        if submitted:
            result = pipeline.predict_single(
                {
                    "account_id": acc_id,
                    "merchant_id": p["merchant_id"],
                    "recipient_account_id": rec_id,
                    "device_id": dev_id,
                    "ip_address": ip_addr,
                    "amount": amount,
                    "channel": channel,
                    "merchant_category": category,
                    "country": country,
                    "is_international": int(country not in {"US", "UK", "CA", "DE", "IN", "SG"}),
                    "timestamp": ts_str,
                }
            )
            rc1, rc2 = st.columns([1, 1.4])
            with rc1:
                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=result["fraud_probability"] * 100.0,
                        number={"suffix": "%"},
                        title={"text": f"Fraud Risk ({result['risk_tier']})"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#ef4444" if result["fraud_probability"] >= 0.65 else "#f59e0b" if result["fraud_probability"] >= 0.35 else "#22c55e"},
                            "steps": [
                                {"range": [0, 35], "color": "#14532d"},
                                {"range": [35, 65], "color": "#713f12"},
                                {"range": [65, 100], "color": "#7f1d1d"},
                            ],
                        },
                    )
                )
                fig_gauge.update_layout(template="plotly_dark", height=290, margin=dict(l=20, r=20, t=50, b=10))
                st.plotly_chart(fig_gauge, use_container_width=True)

            with rc2:
                st.markdown(f"### Recommended Action: `{result['recommended_action']}`")
                st.write(f"**Tabular ML Probability:** `{result['ml_probability']:.2%}`")
                st.write(f"**Deep Anomaly Score (Autoencoder + IsoForest):** `{result['anomaly_probability']:.2%}`")
                st.write(f"**Graph ML Network Risk (GraphSAGE):** `{result['graph_probability']:.2%}`")
                st.write(f"**Suspicious Patterns:** `{result['suspicious_patterns']}`")
                st.write(f"**Primary Risk Drivers:** `{result['risk_drivers']}`")

        st.divider()
        csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Full Scored Transactions Report (CSV)",
            data=csv_bytes,
            file_name="fraudshield_scored_transactions.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
