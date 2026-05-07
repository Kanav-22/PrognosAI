# ============================================================
# PrognosAI — dashboard.py
# Streamlit Dashboard
# Run: streamlit run dashboard.py
# Keep main.py (FastAPI) running on port 8000 first
# ============================================================

import streamlit as st
import requests
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import json
from datetime import datetime

# ── CONFIG ────────────────────────────────────────────────────
API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="PrognosAI",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252a3d);
        border: 1px solid #2d3250;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 5px;
    }
    .metric-value { font-size: 2rem; font-weight: 700; margin: 8px 0; }
    .metric-label { font-size: 0.85rem; color: #8892b0; text-transform: uppercase; letter-spacing: 1px; }
    .status-good    { color: #00d4aa; }
    .status-warn    { color: #ffa500; }
    .status-danger  { color: #ff4757; }
    .status-normal  { color: #00d4aa; }
    .fault-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-normal  { background: #00d4aa22; color: #00d4aa; border: 1px solid #00d4aa; }
    .badge-fault   { background: #ff475722; color: #ff4757; border: 1px solid #ff4757; }
    .chat-msg-user { background: #1e2130; border-radius: 10px; padding: 10px 15px; margin: 5px 0; }
    .chat-msg-ai   { background: #252a3d; border-radius: 10px; padding: 10px 15px; margin: 5px 0; border-left: 3px solid #00d4aa; }
    h1 { color: #ccd6f6 !important; }
    h2, h3 { color: #a8b2d8 !important; }
    .stTabs [data-baseweb="tab"] { color: #8892b0; }
    .stTabs [aria-selected="true"] { color: #00d4aa; }
</style>
""", unsafe_allow_html=True)


# ── HELPERS ───────────────────────────────────────────────────
def api_get(endpoint):
    try:
        r = requests.get(f"{API_URL}{endpoint}", timeout=10)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None

def api_post(endpoint, data):
    try:
        r = requests.post(f"{API_URL}{endpoint}", json=data, timeout=30)
        return r.json() if r.status_code == 200 else {"error": r.text}
    except Exception as e:
        return {"error": str(e)}

def health_color(status):
    return {"good": "#00d4aa", "degrading": "#ffa500",
            "poor": "#ff6b35", "critical": "#ff4757"}.get(status, "#8892b0")

def rul_gauge(rul_pct, rul_cycles, rul_cap):
    color = "#00d4aa" if rul_pct > 60 else ("#ffa500" if rul_pct > 25 else "#ff4757")
    fig = go.Figure(go.Indicator(
        mode  = "gauge+number+delta",
        value = rul_cycles,
        delta = {"reference": rul_cap, "valueformat": ".0f"},
        title = {"text": "Remaining Useful Life (cycles)", "font": {"color": "#a8b2d8"}},
        number= {"font": {"color": color, "size": 48}},
        gauge = {
            "axis"  : {"range": [0, rul_cap], "tickcolor": "#8892b0",
                       "tickfont": {"color": "#8892b0"}},
            "bar"   : {"color": color},
            "bgcolor": "#1e2130",
            "steps" : [{"range": [0, rul_cap*0.25], "color": "rgba(255,71,87,0.08)"},
                       {"range": [rul_cap*0.25, rul_cap*0.6], "color": "rgba(255,165,0,0.08)"},
                       {"range": [rul_cap*0.6, rul_cap], "color": "rgba(0,212,170,0.08)"}],
            "threshold": {"line": {"color": "#ff4757", "width": 3},
                          "thickness": 0.75, "value": rul_cap * 0.1}
        }
    ))
    fig.update_layout(paper_bgcolor="#0e1117", font_color="#a8b2d8",
                      height=280, margin=dict(t=60, b=20, l=30, r=30))
    return fig

def fault_pie(all_probs):
    colors = {"Ball": "#3498db", "InnerRace": "#e74c3c",
              "Normal": "#00d4aa", "OuterRace": "#f39c12"}
    labels = list(all_probs.keys())
    values = list(all_probs.values())
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        marker_colors=[colors.get(l, "#8892b0") for l in labels],
        hole=0.5,
        textfont={"color": "#ccd6f6"},
        hovertemplate="<b>%{label}</b><br>Probability: %{value:.1%}<extra></extra>"
    ))
    fig.update_layout(
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        font_color="#a8b2d8", height=280,
        legend={"font": {"color": "#a8b2d8"}},
        margin=dict(t=20, b=20, l=20, r=20),
        annotations=[{"text": "Fault<br>Class", "x": 0.5, "y": 0.5,
                      "font_size": 14, "font_color": "#8892b0",
                      "showarrow": False}]
    )
    return fig


# ── SIDEBAR ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ PrognosAI")
    st.markdown("*Industrial Fault Intelligence System*")
    st.markdown("---")

    # Health check
    health = api_get("/health")
    if health:
        st.markdown("### System Status")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"{'🟢' if health['cnn_loaded'] else '🔴'} CNN Model")
            st.markdown(f"{'🟢' if health['lstm_loaded'] else '🔴'} LSTM Model")
        with col2:
            st.markdown(f"{'🟢' if health['rag_ready'] else '🔴'} RAG Engine")
            st.markdown("🟢 Database")

        if health.get("cnn_accuracy"):
            st.markdown("---")
            st.markdown("### Model Performance")
            st.metric("CNN Accuracy",  f"{health['cnn_accuracy']*100:.1f}%")
            st.metric("LSTM RMSE",     f"{health['lstm_rmse']:.1f} cycles")
            st.metric("RUL Cap",       f"{health['lstm_rul_cap']} cycles")
    else:
        st.error("⚠️ API not reachable\nMake sure main.py is running on port 8000")

    st.markdown("---")
    st.markdown("### Navigation")
    page = st.radio("", ["🏠 Dashboard", "🔍 Fault Analysis",
                         "⏱️ RUL Prediction", "💬 RAG Assistant", "📋 History"],
                    label_visibility="collapsed")


# ── PAGE: DASHBOARD ───────────────────────────────────────────
if page == "🏠 Dashboard":
    st.markdown("# PrognosAI Dashboard")
    st.markdown("*Real-time industrial machine health monitoring*")
    st.markdown("---")

    # Demo predictions for 4 machines
    machines = ["Machine-001", "Machine-002", "Machine-003", "Machine-004"]

    if "demo_results" not in st.session_state:
        st.session_state.demo_results = {}

    col_btn, _ = st.columns([1, 4])
    with col_btn:
        if st.button("🔄 Refresh All Machines", use_container_width=True):
            with st.spinner("Running diagnostics..."):
                for m in machines:
                    result = api_post("/predict/demo", {"machine_id": m})
                    if "error" not in result:
                        st.session_state.demo_results[m] = result

    if not st.session_state.demo_results:
        st.info("Click **Refresh All Machines** to run live diagnostics on all machines.")
    else:
        cols = st.columns(4)
        for i, machine in enumerate(machines):
            result = st.session_state.demo_results.get(machine, {})
            fa = result.get("fault_analysis", {})
            ra = result.get("rul_analysis", {})

            with cols[i]:
                fault_class = fa.get("fault_class", "Unknown") if fa else "Unknown"
                rul_pct     = ra.get("life_remaining_pct", 0) if ra else 0
                health_st   = ra.get("health_status", "unknown") if ra else "unknown"
                color       = health_color(health_st)

                is_faulty = fault_class != "Normal"
                badge_cls = "badge-fault" if is_faulty else "badge-normal"

                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{machine}</div>
                    <div class="metric-value" style="color:{color}">{rul_pct:.0f}%</div>
                    <div style="font-size:0.8rem; color:#8892b0">Life Remaining</div>
                    <br>
                    <span class="fault-badge {badge_cls}">{fault_class}</span>
                    <br><br>
                    <div style="color:{color}; font-size:0.85rem; font-weight:600">
                        {health_st.upper()}
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # Summary stats
        st.markdown("---")
        st.markdown("### Fleet Summary")
        results = list(st.session_state.demo_results.values())
        total   = len(results)
        faulty  = sum(1 for r in results if r.get("fault_analysis", {}) and
                      r["fault_analysis"].get("fault_class") != "Normal")
        critical = sum(1 for r in results if r.get("rul_analysis", {}) and
                       r["rul_analysis"].get("health_status") == "critical")
        avg_life = np.mean([r["rul_analysis"]["life_remaining_pct"]
                            for r in results if r.get("rul_analysis")]) if results else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Machines",    total)
        c2.metric("Faulty",            faulty,   delta=f"{faulty} need attention" if faulty else "All clear")
        c3.metric("Critical",          critical, delta="⚠️ Urgent" if critical else "None critical")
        c4.metric("Avg Life Remaining", f"{avg_life:.1f}%")


# ── PAGE: FAULT ANALYSIS ──────────────────────────────────────
elif page == "🔍 Fault Analysis":
    st.markdown("# Fault Analysis")
    st.markdown("*CNN-based bearing fault classification from vibration signals*")
    st.markdown("---")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### Run Demo Analysis")
        machine_id = st.text_input("Machine ID", value="MACHINE-001")

        if st.button("▶ Run Fault Classification", use_container_width=True):
            with st.spinner("Running CNN inference..."):
                result = api_post("/predict/demo", {"machine_id": machine_id})

            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                fa = result.get("fault_analysis", {})
                if fa:
                    st.session_state.fault_result = fa
                    fault_class = fa["fault_class"]
                    confidence  = fa["confidence"]
                    is_faulty   = fault_class != "Normal"

                    st.markdown("---")
                    st.markdown("### Result")

                    color = "#ff4757" if is_faulty else "#00d4aa"
                    icon  = "⚠️" if is_faulty else "✅"

                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="font-size:2.5rem">{icon}</div>
                        <div class="metric-value" style="color:{color}">{fault_class}</div>
                        <div class="metric-label">Detected Fault Class</div>
                        <br>
                        <div style="color:#8892b0">Confidence: <span style="color:{color}; font-weight:700">{confidence*100:.1f}%</span></div>
                    </div>
                    """, unsafe_allow_html=True)

    with col2:
        if "fault_result" in st.session_state:
            fa = st.session_state.fault_result
            st.markdown("### Probability Distribution")
            st.plotly_chart(fault_pie(fa["all_probs"]), use_container_width=True)

            st.markdown("### Fault Interpretation")
            fault_info = {
                "Normal"    : "✅ No fault detected. Continue normal operation.",
                "InnerRace" : "⚠️ Inner race fault detected. Inspect within 7 days. Check shaft alignment.",
                "Ball"      : "⚠️ Ball fault detected. Monitor closely. Schedule inspection within 14 days.",
                "OuterRace" : "🚨 Outer race fault detected. Urgent maintenance within 3-5 days."
            }
            st.info(fault_info.get(fa["fault_class"], "Unknown fault type."))


# ── PAGE: RUL PREDICTION ──────────────────────────────────────
elif page == "⏱️ RUL Prediction":
    st.markdown("# Remaining Useful Life Prediction")
    st.markdown("*LSTM-based engine health monitoring (NASA CMAPSS)*")
    st.markdown("---")

    machine_id = st.text_input("Machine ID", value="ENGINE-001")

    if st.button("▶ Run RUL Prediction", use_container_width=True):
        with st.spinner("Running LSTM inference..."):
            result = api_post("/predict/demo", {"machine_id": machine_id})

        if "error" in result:
            st.error(f"Error: {result['error']}")
        else:
            ra = result.get("rul_analysis", {})
            if ra:
                st.session_state.rul_result = ra

    if "rul_result" in st.session_state:
        ra          = st.session_state.rul_result
        rul_cycles  = ra["rul_cycles"]
        rul_pct     = ra["life_remaining_pct"]
        health_st   = ra["health_status"]
        rul_cap     = 125

        col1, col2 = st.columns([1, 1])

        with col1:
            st.plotly_chart(rul_gauge(rul_pct, rul_cycles, rul_cap), use_container_width=True)

        with col2:
            color = health_color(health_st)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Health Status</div>
                <div class="metric-value" style="color:{color}">{health_st.upper()}</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            urgency_map = {
                "good"      : ("✅ Routine", "No immediate action needed. Monitor normally."),
                "degrading" : ("⚠️ Schedule Soon", "Plan maintenance within 30 days."),
                "poor"      : ("🔶 Urgent", "Schedule maintenance within 7 days."),
                "critical"  : ("🚨 Immediate", "Stop machine at earliest safe opportunity.")
            }
            urgency_label, urgency_desc = urgency_map.get(health_st, ("Unknown", ""))
            st.markdown(f"**Urgency:** {urgency_label}")
            st.warning(urgency_desc) if health_st in ["poor", "critical"] else st.info(urgency_desc)

            st.markdown("---")
            st.markdown(f"**Cycles Remaining:** `{rul_cycles}`")
            st.markdown(f"**Life Remaining:** `{rul_pct:.1f}%`")
            st.markdown(f"**RUL Cap:** `{rul_cap} cycles`")

        # Simulated degradation curve
        st.markdown("---")
        st.markdown("### Degradation Trend")
        x   = np.linspace(0, rul_cap, 100)
        y   = np.linspace(100, 0, 100) + np.random.normal(0, 2, 100)
        y   = np.clip(y, 0, 100)
        cur = int((1 - rul_pct/100) * 100)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x[:cur], y=y[:cur], name="Historical",
                                 line=dict(color="#00d4aa", width=2), fill="tozeroy",
                                 fillcolor="rgba(0,212,170,0.08)"))
        fig.add_trace(go.Scatter(x=x[cur:], y=y[cur:], name="Projected",
                                 line=dict(color="#ffa500", width=2, dash="dash")))
        fig.add_vline(x=x[cur], line_color="#ff4757", line_dash="dot",
                      annotation_text="Now", annotation_font_color="#ff4757")
        fig.update_layout(
            paper_bgcolor="#0e1117", plot_bgcolor="#1e2130",
            font_color="#a8b2d8", height=250,
            xaxis=dict(title="Cycles", gridcolor="#2d3250", color="#8892b0"),
            yaxis=dict(title="Health Index (%)", gridcolor="#2d3250", color="#8892b0"),
            legend=dict(font=dict(color="#a8b2d8")),
            margin=dict(t=20, b=40, l=60, r=20)
        )
        st.plotly_chart(fig, use_container_width=True)


# ── PAGE: RAG ASSISTANT ───────────────────────────────────────
elif page == "💬 RAG Assistant":
    st.markdown("# Maintenance RAG Assistant")
    st.markdown("*Ask questions about faults, maintenance, and RUL — answers grounded in technical documentation*")
    st.markdown("---")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Context from previous analysis
    context_parts = []
    if "fault_result" in st.session_state:
        fa = st.session_state.fault_result
        context_parts.append(f"Fault detected: {fa['fault_class']} (confidence {fa['confidence']*100:.0f}%)")
    if "rul_result" in st.session_state:
        ra = st.session_state.rul_result
        context_parts.append(f"RUL: {ra['rul_cycles']} cycles remaining, health: {ra['health_status']}")

    context = ". ".join(context_parts) if context_parts else None

    if context:
        st.info(f"📋 **Context from your analysis:** {context}")

    # Suggested questions
    st.markdown("### Suggested Questions")
    suggestions = [
        "What does an inner race fault mean and what should I do?",
        "How urgent is it if RUL is below 20 cycles?",
        "What are the ISO 13374 alarm thresholds?",
        "How often should bearings be lubricated?",
        "What causes outer race faults in industrial bearings?"
    ]
    cols = st.columns(3)
    for i, q in enumerate(suggestions[:3]):
        with cols[i]:
            if st.button(q, key=f"sug_{i}", use_container_width=True):
                st.session_state.pending_question = q
    cols2 = st.columns(2)
    for i, q in enumerate(suggestions[3:]):
        with cols2[i]:
            if st.button(q, key=f"sug2_{i}", use_container_width=True):
                st.session_state.pending_question = q

    st.markdown("---")

    # Chat interface
    question = st.text_input("Ask a maintenance question:",
                              value=st.session_state.pop("pending_question", ""),
                              placeholder="e.g. What should I do about an outer race fault?")

    if st.button("💬 Ask", use_container_width=False):
        if question:
            with st.spinner("Retrieving from knowledge base..."):
                result = api_post("/chat", {"question": question, "context": context})
            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                st.session_state.chat_history.append({
                    "question": question,
                    "answer"  : result.get("answer", "No answer"),
                    "time"    : result.get("response_time", 0)
                })
                st.rerun()
        else:
            st.warning("Please enter a question.")

    # Display chat history
    if st.session_state.chat_history:
        st.markdown("### Conversation")
        for msg in reversed(st.session_state.chat_history):
            st.markdown(f"""
            <div class="chat-msg-user">
                <strong style="color:#8892b0">🧑 You:</strong><br>
                {msg['question']}
            </div>
            <div class="chat-msg-ai">
                <strong style="color:#00d4aa">🤖 PrognosAI:</strong><br>
                {msg['answer']}
                <div style="color:#8892b0; font-size:0.75rem; margin-top:5px">
                    Response time: {msg['time']}s
                </div>
            </div>
            """, unsafe_allow_html=True)

        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()


# ── PAGE: HISTORY ─────────────────────────────────────────────
elif page == "📋 History":
    st.markdown("# Prediction History")
    st.markdown("*All predictions stored in SQLite database*")
    st.markdown("---")

    col1, col2 = st.columns([2, 1])
    with col1:
        machine_filter = st.text_input("Filter by Machine ID (leave blank for all)")
    with col2:
        limit = st.slider("Max records", 10, 100, 50)

    endpoint = f"/history?limit={limit}"
    if machine_filter:
        endpoint += f"&machine_id={machine_filter}"

    history = api_get(endpoint)

    if history:
        st.markdown(f"**{len(history)} records found**")

        # Summary
        pred_types  = [h["pred_type"] for h in history]
        fault_count = pred_types.count("fault")
        rul_count   = pred_types.count("rul")
        demo_count  = pred_types.count("demo")

        c1, c2, c3 = st.columns(3)
        c1.metric("Fault Predictions", fault_count)
        c2.metric("RUL Predictions",   rul_count)
        c3.metric("Demo Runs",         demo_count)

        st.markdown("---")

        # Table
        for record in history:
            with st.expander(f"#{record['id']} | {record['machine_id']} | {record['pred_type']} | {record['timestamp'][:19]}"):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown(f"**Result:** `{record['result']}`")
                    st.markdown(f"**Confidence:** `{record['confidence']:.4f}`")
                with col_b:
                    try:
                        details = json.loads(record["details"]) if record["details"] else {}
                        st.json(details)
                    except Exception:
                        st.markdown(f"**Details:** `{record['details']}`")
    else:
        st.info("No prediction history yet. Run some analyses from the other pages first.")

    if st.button("🔄 Refresh"):
        st.rerun()