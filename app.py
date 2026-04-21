"""
app.py  —  Streamlit UI for Smart Power Consumption Scheduler
=============================================================
Run with:   streamlit run app.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time

from environment import PowerEnvironment, DEVICES, PRICE_BY_HOUR, NUM_DEVICES
from agent       import QLearningAgent
from baselines   import always_on_policy, fixed_schedule_policy, random_policy

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Power Scheduler — RL",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Dark background */
.stApp {
    background: #0d1117;
    color: #e6edf3;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #30363d;
}
[data-testid="stSidebar"] * { color: #e6edf3 !important; }

/* Main header */
.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #00d2ff, #7b2ff7, #00d2ff);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shine 3s linear infinite;
}
@keyframes shine {
    to { background-position: 200% center; }
}

.hero-sub {
    color: #8b949e;
    font-size: 1.05rem;
    margin-top: -6px;
    margin-bottom: 24px;
}

/* Metric cards */
.metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: #58a6ff; }
.metric-val {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: #00d2ff;
}
.metric-label {
    font-size: 0.8rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 4px;
}

/* Section headers */
.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 1.1rem;
    color: #58a6ff;
    border-left: 3px solid #58a6ff;
    padding-left: 12px;
    margin: 28px 0 16px 0;
}

/* Device status pills */
.device-on  { background:#1a472a; color:#3fb950; border:1px solid #3fb950; border-radius:20px; padding:3px 12px; font-size:0.8rem; }
.device-off { background:#3d1a1a; color:#f85149; border:1px solid #f85149; border-radius:20px; padding:3px 12px; font-size:0.8rem; }
.device-dly { background:#2d2a1a; color:#d29922; border:1px solid #d29922; border-radius:20px; padding:3px 12px; font-size:0.8rem; }

/* Info box */
.info-box {
    background: #1c2128;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 16px 20px;
    font-size: 0.9rem;
    color: #8b949e;
    line-height: 1.7;
}

/* Streamlit element overrides */
div[data-testid="stMetric"] { background: #161b22; border-radius: 10px; padding: 12px; border: 1px solid #30363d; }
div[data-testid="stMetric"] label { color: #8b949e !important; }
div[data-testid="stMetric"] [data-testid="metric-container"] { color: #00d2ff !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #1f6feb, #7b2ff7);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    padding: 10px 24px;
    width: 100%;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

/* Progress bar */
.stProgress > div > div { background: linear-gradient(90deg, #00d2ff, #7b2ff7); }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { background: #161b22; border-radius: 8px; }
.stTabs [data-baseweb="tab"]      { color: #8b949e; }
.stTabs [aria-selected="true"]    { color: #00d2ff !important; }

hr { border-color: #30363d; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Training Parameters")
    num_episodes   = st.slider("Number of Episodes",  100, 2000, 1000, 100)
    alpha          = st.slider("Learning Rate (α)",   0.01, 0.5,  0.1,  0.01)
    gamma          = st.slider("Discount Factor (γ)", 0.5,  0.99, 0.95, 0.01)
    epsilon_decay  = st.slider("Epsilon Decay",       0.990, 0.999, 0.995, 0.001, format="%.3f")
    num_eval       = st.slider("Evaluation Episodes", 20, 200, 100, 10)

    st.markdown("---")
    st.markdown("### 🏠 About")
    st.markdown("""
<div class='info-box'>
This project applies <b>Q-Learning</b> to intelligently schedule home appliances
(AC, Lights, Washing Machine, EV Charger) to minimise electricity costs by
shifting load to <b>off-peak hours</b>.
<br><br>
<b>Devices:</b> 4<br>
<b>Time slots:</b> 24 (hourly)<br>
<b>Algorithm:</b> Q-Learning + ε-greedy<br>
<b>Pricing:</b> ₹2–₹9 / kWh
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────────────────────────
st.markdown("<div class='hero-title'>⚡ Smart Power Consumption Scheduler</div>", unsafe_allow_html=True)
st.markdown("<div class='hero-sub'>Reinforcement Learning · Q-Learning Agent · Energy Optimisation</div>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["🚀  Train & Evaluate", "📊  Results & Graphs", "🕹️  Live Simulation", "📖  How It Works"])


# ══════════════════════════════════════════════════════════════
# TAB 1 — TRAIN
# ══════════════════════════════════════════════════════════════
with tab1:
    st.markdown("<div class='section-header'>Training the Q-Learning Agent</div>", unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
<div class='info-box'>
The agent simulates <b>one full day (24 hours)</b> per episode. At each hour it observes the
current state (time, price, load, device states) and decides which device to turn
ON / OFF / Delay. The <b>Q-table</b> is updated using the Bellman equation after every step.
Over thousands of days, the agent learns to <i>avoid peak hours and minimise cost</i>.
</div>
""", unsafe_allow_html=True)

    with col2:
        st.markdown("""
<div class='metric-card'>
<div class='metric-val'>{}</div>
<div class='metric-label'>Episodes to Train</div>
</div>
""".format(num_episodes), unsafe_allow_html=True)

    st.markdown("")
    run_col, _ = st.columns([1, 3])
    with run_col:
        train_btn = st.button("▶  Start Training")

    if train_btn or "trained" in st.session_state:

        if train_btn or "agent" not in st.session_state:
            # ── fresh training ─────────────────────────────────────────
            env   = PowerEnvironment(24)
            agent = QLearningAgent(env.num_actions, alpha, gamma,
                                   epsilon_decay=epsilon_decay)

            episode_costs   = []
            episode_rewards = []

            progress_bar  = st.progress(0, text="Training… episode 0")
            status_text   = st.empty()
            live_chart    = st.empty()

            WINDOW = 50
            smoothed = []

            for ep in range(num_episodes):
                state = env.reset()
                done  = False
                total_reward = 0
                while not done:
                    action = agent.choose_action(state)
                    ns, reward, done, info = env.step(action)
                    agent.update(state, action, reward, ns, done)
                    state = ns
                    total_reward += reward
                agent.decay_epsilon()
                episode_costs.append(env.total_cost)
                episode_rewards.append(total_reward)

                start = max(0, ep - WINDOW + 1)
                smoothed.append(np.mean(episode_costs[start:ep+1]))

                # Update UI every 50 episodes
                if (ep + 1) % 50 == 0 or ep == num_episodes - 1:
                    pct = (ep + 1) / num_episodes
                    progress_bar.progress(pct, text=f"Training… episode {ep+1}/{num_episodes}")

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        y=episode_costs, mode="lines", name="Episode Cost",
                        line=dict(color="rgba(0,210,255,0.25)", width=1)
                    ))
                    fig.add_trace(go.Scatter(
                        y=smoothed, mode="lines", name=f"{WINDOW}-ep Avg",
                        line=dict(color="#00d2ff", width=2.5)
                    ))
                    fig.update_layout(
                        paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                        font_color="#e6edf3",
                        xaxis_title="Episode", yaxis_title="Daily Cost (₹)",
                        legend=dict(bgcolor="#161b22"),
                        margin=dict(l=40, r=20, t=20, b=40), height=300,
                        xaxis=dict(gridcolor="#21262d"),
                        yaxis=dict(gridcolor="#21262d"),
                    )
                    live_chart.plotly_chart(fig, use_container_width=True, key=f"live_{ep}")

            progress_bar.progress(1.0, text="✅ Training complete!")

            # ── run baselines ───────────────────────────────────────────
            rl_costs = []
            rl_loads = [[] for _ in range(24)]
            for _ in range(num_eval):
                state = env.reset(); done = False; hourly = []
                while not done:
                    a = agent.greedy_action(state)
                    state, _, done, info = env.step(a)
                    hourly.append(info["load_kw"])
                rl_costs.append(env.total_cost)
                for h, kw in enumerate(hourly[:24]):
                    rl_loads[h].append(kw)

            ao_costs  = [always_on_policy(PowerEnvironment(24))      for _ in range(num_eval)]
            fs_costs  = [fixed_schedule_policy(PowerEnvironment(24)) for _ in range(num_eval)]
            rnd_costs = [random_policy(PowerEnvironment(24))         for _ in range(num_eval)]

            st.session_state.update({
                "trained":        True,
                "agent":          agent,
                "episode_costs":  episode_costs,
                "episode_rewards":episode_rewards,
                "smoothed":       smoothed,
                "rl_costs":       rl_costs,
                "rl_loads":       rl_loads,
                "ao_costs":       ao_costs,
                "fs_costs":       fs_costs,
                "rnd_costs":      rnd_costs,
            })

        # ── Summary metrics ─────────────────────────────────────────────
        rl_mean  = np.mean(st.session_state["rl_costs"])
        ao_mean  = np.mean(st.session_state["ao_costs"])
        rnd_mean = np.mean(st.session_state["rnd_costs"])
        saving_pct = (ao_mean - rl_mean) / ao_mean * 100

        st.markdown("<div class='section-header'>Training Summary</div>", unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("RL Agent Cost",    f"₹{rl_mean:.2f}",  "per day")
        c2.metric("Always ON Cost",   f"₹{ao_mean:.2f}",  f"RL saves ₹{ao_mean-rl_mean:.1f}")
        c3.metric("Cost Savings",     f"{saving_pct:.1f}%", "vs Always ON")
        c4.metric("Q-Table States",   str(len(st.session_state["agent"].q_table)), "explored")


# ══════════════════════════════════════════════════════════════
# TAB 2 — RESULTS
# ══════════════════════════════════════════════════════════════
with tab2:
    if "trained" not in st.session_state:
        st.info("👈 Go to **Train & Evaluate** tab and run training first.")
    else:
        ec  = st.session_state["episode_costs"]
        sm  = st.session_state["smoothed"]
        rl  = st.session_state["rl_costs"]
        ao  = st.session_state["ao_costs"]
        fs  = st.session_state["fs_costs"]
        rnd = st.session_state["rnd_costs"]
        rl_loads = st.session_state["rl_loads"]

        means   = [np.mean(rl), np.mean(ao), np.mean(fs), np.mean(rnd)]
        labels  = ["RL Agent", "Always ON", "Fixed Schedule", "Random"]
        clrs    = ["#00d2ff", "#f85149", "#58a6ff", "#d29922"]

        # ── Row 1: Training curve + Bar chart ───────────────────────────
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("<div class='section-header'>Cost Over Training Episodes</div>", unsafe_allow_html=True)
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=ec, mode="lines", name="Episode Cost",
                                     line=dict(color="rgba(0,210,255,0.2)", width=1)))
            fig.add_trace(go.Scatter(y=sm, mode="lines", name="Smoothed Avg",
                                     line=dict(color="#00d2ff", width=2.5)))
            fig.update_layout(
                paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                font_color="#e6edf3", height=320,
                xaxis=dict(title="Episode", gridcolor="#21262d"),
                yaxis=dict(title="Daily Cost (₹)", gridcolor="#21262d"),
                legend=dict(bgcolor="#161b22"),
                margin=dict(l=40, r=20, t=10, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("<div class='section-header'>Policy Comparison</div>", unsafe_allow_html=True)
            fig2 = go.Figure(go.Bar(
                x=labels, y=means, marker_color=clrs,
                text=[f"₹{m:.1f}" for m in means],
                textposition="outside", textfont_color="#e6edf3",
            ))
            fig2.update_layout(
                paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                font_color="#e6edf3", height=320,
                yaxis=dict(title="Mean Daily Cost (₹)", gridcolor="#21262d"),
                xaxis=dict(gridcolor="#21262d"),
                margin=dict(l=40, r=20, t=10, b=40),
                showlegend=False,
            )
            st.plotly_chart(fig2, use_container_width=True)

        # ── Row 2: Hourly load vs price ──────────────────────────────────
        st.markdown("<div class='section-header'>Hourly Power Load vs Electricity Price</div>", unsafe_allow_html=True)
        hours    = list(range(24))
        avg_load = [np.mean(rl_loads[h]) if rl_loads[h] else 0 for h in hours]
        bar_clrs = ["#f85149" if PRICE_BY_HOUR[h] >= 7 else
                    ("#d29922" if PRICE_BY_HOUR[h] >= 5 else "#3fb950") for h in hours]

        fig3 = make_subplots(specs=[[{"secondary_y": True}]])
        fig3.add_trace(go.Bar(
            x=[f"{h:02d}:00" for h in hours], y=avg_load,
            name="RL Avg Load (kW)", marker_color=bar_clrs, opacity=0.85,
        ), secondary_y=False)
        fig3.add_trace(go.Scatter(
            x=[f"{h:02d}:00" for h in hours], y=list(PRICE_BY_HOUR),
            name="Price ₹/kWh", mode="lines+markers",
            line=dict(color="#7b2ff7", width=2.5), marker=dict(size=5),
        ), secondary_y=True)
        fig3.update_layout(
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font_color="#e6edf3", height=350,
            legend=dict(bgcolor="#161b22"),
            margin=dict(l=40, r=60, t=10, b=40),
            xaxis=dict(gridcolor="#21262d"),
        )
        fig3.update_yaxes(title_text="Load (kW)",    gridcolor="#21262d", secondary_y=False)
        fig3.update_yaxes(title_text="Price (₹/kWh)", gridcolor="#21262d", secondary_y=True)
        st.plotly_chart(fig3, use_container_width=True)

        # ── Row 3: Cost distribution box plot ───────────────────────────
        st.markdown("<div class='section-header'>Cost Distribution Across Evaluation Episodes</div>", unsafe_allow_html=True)
        fig4 = go.Figure()
        for data, label, clr in zip([rl, ao, fs, rnd], labels, clrs):
            fig4.add_trace(go.Box(
                y=data, name=label, marker_color=clr,
                boxmean=True, line_color=clr,
            ))
        fig4.update_layout(
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font_color="#e6edf3", height=320,
            yaxis=dict(title="Daily Cost (₹)", gridcolor="#21262d"),
            xaxis=dict(gridcolor="#21262d"),
            margin=dict(l=40, r=20, t=10, b=40),
        )
        st.plotly_chart(fig4, use_container_width=True)


# ══════════════════════════════════════════════════════════════
# TAB 3 — LIVE SIMULATION
# ══════════════════════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-header'>Watch the Agent Schedule One Day Live</div>", unsafe_allow_html=True)

    if "trained" not in st.session_state:
        st.info("👈 Go to **Train & Evaluate** tab and run training first.")
    else:
        st.markdown("""
<div class='info-box'>
Press <b>Run Simulation</b> to watch the trained agent go through a full 24-hour day,
deciding at each hour whether to turn each device ON, OFF, or DELAY.
</div>
""", unsafe_allow_html=True)
        st.markdown("")

        sim_col, _ = st.columns([1, 3])
        with sim_col:
            sim_btn = st.button("▶  Run Simulation")

        if sim_btn:
            agent = st.session_state["agent"]
            env   = PowerEnvironment(24)
            state = env.reset()
            done  = False

            log_placeholder  = st.empty()
            chart_placeholder = st.empty()
            
            hours_log   = []
            costs_log   = []
            loads_log   = []
            device_logs = {d["name"]: [] for d in DEVICES}
            ACTION_LABELS = {0: "OFF", 1: "ON", 2: "DELAY"}
            DEVICE_ICONS  = ["❄️", "💡", "🫧", "🔋"]
            hour = 0

            while not done:
                action = agent.greedy_action(state)
                dev_idx, new_state = env.action_list[action]
                state, reward, done, info = env.step(action)

                hours_log.append(f"{hour:02d}:00")
                costs_log.append(info["cost"])
                loads_log.append(info["load_kw"])
                for i, d in enumerate(DEVICES):
                    device_logs[d["name"]].append(env.device_states[i])

                # Build device status row
                dev_html = ""
                for i, d in enumerate(DEVICES):
                    s = env.device_states[i]
                    new_s = new_state if i == dev_idx else s
                    if i == dev_idx:
                        if new_s == 1:
                            pill = f"<span class='device-on'>{DEVICE_ICONS[i]} {d['name']} ON</span>"
                        elif new_s == 0:
                            pill = f"<span class='device-off'>{DEVICE_ICONS[i]} {d['name']} OFF</span>"
                        else:
                            pill = f"<span class='device-dly'>{DEVICE_ICONS[i]} {d['name']} DELAY</span>"
                    else:
                        pill = f"<span class='{'device-on' if s==1 else 'device-off'}'>{DEVICE_ICONS[i]} {d['name']} {'ON' if s==1 else 'OFF'}</span>"
                    dev_html += pill + "  "

                price = PRICE_BY_HOUR[hour % 24]
                price_color = "#f85149" if price >= 7 else ("#d29922" if price >= 5 else "#3fb950")

                log_placeholder.markdown(f"""
<div class='metric-card' style='text-align:left; margin-bottom:10px;'>
<span style='font-family:Space Mono,monospace; color:#58a6ff; font-size:1.1rem;'>
⏰ {hour:02d}:00 — {hours_log[-1]}</span> &nbsp;
<span style='color:{price_color}; font-size:0.9rem;'>₹{price:.1f}/kWh</span> &nbsp;
<span style='color:#8b949e; font-size:0.9rem;'>Load: {info['load_kw']:.1f} kW</span> &nbsp;
<span style='color:#d29922; font-size:0.9rem;'>Cost this hour: ₹{info['cost']:.2f}</span><br><br>
{dev_html}
</div>
""", unsafe_allow_html=True)

                # Live cumulative cost chart
                fig_sim = go.Figure()
                fig_sim.add_trace(go.Scatter(
                    x=hours_log, y=np.cumsum(costs_log),
                    mode="lines+markers", fill="tozeroy",
                    fillcolor="rgba(0,210,255,0.08)",
                    line=dict(color="#00d2ff", width=2.5),
                    name="Cumulative Cost",
                ))
                fig_sim.update_layout(
                    paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                    font_color="#e6edf3", height=260,
                    xaxis=dict(title="Hour", gridcolor="#21262d"),
                    yaxis=dict(title="Cumulative Cost (₹)", gridcolor="#21262d"),
                    margin=dict(l=40, r=20, t=10, b=40),
                )
                chart_placeholder.plotly_chart(fig_sim, use_container_width=True, key=f"sim_{hour}")
                hour += 1
                time.sleep(0.15)

            total = sum(costs_log)
            st.success(f"✅ Simulation complete! Total daily cost: **₹{total:.2f}**  |  Peak load hours avoided: **{env.peak_load_hours}**")


# ══════════════════════════════════════════════════════════════
# TAB 4 — HOW IT WORKS
# ══════════════════════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-header'>Project Architecture</div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
**🧠 Q-Learning Algorithm**

The core update equation:

> **Q(s, a) ← Q(s, a) + α × [r + γ × max Q(s', a') − Q(s, a)]**

- **α (alpha)** — Learning rate: how fast we update beliefs
- **γ (gamma)** — Discount factor: how much future rewards matter
- **ε (epsilon)** — Exploration rate: starts at 1.0, decays to 0.05

The agent starts by exploring randomly (ε = 1.0), then gradually exploits
its learned knowledge as ε decays each episode.

---

**🏠 State Space**

Each state is a tuple:
```
(time_period, price_level, load_level, d0, d1, d2, d3)
```
- **time_period**: Morning / Afternoon / Evening / Night
- **price_level**: Low (≤₹3) / Medium (≤₹6) / High (>₹6)
- **load_level**: Low / Medium / High (based on total kW)
- **d0–d3**: Each device ON(1) or OFF(0)
""")
    with col2:
        st.markdown("""
**⚡ Reward Design**

| Condition | Reward |
|-----------|--------|
| Running devices during peak hours | **−5** |
| Turning OFF essential device in active period | **−10** |
| Shifting load to off-peak hours | **+2** |
| Electricity cost this hour | **−cost** |

The agent learns to **maximise cumulative reward** which means
minimising cost while keeping essential devices running when needed.

---

**🔌 Devices Modelled**

| Device | Power | Essential |
|--------|-------|-----------|
| ❄️ AC | 1.5 kW | Yes — min 8 hrs, mandatory 12PM–10PM |
| 💡 Lights | 0.3 kW | Yes — min 6 hrs, mandatory 6PM–11PM |
| 🫧 Washing Machine | 0.8 kW | No — min 1 hr, fully schedulable |
| 🔋 EV Charger | 2.0 kW | No — min 2 hrs, fully schedulable |

Essential devices get comfort penalties if turned OFF during morning/evening.
Non-essential devices are freely schedulable — the agent learns to run them at night.
""")

    st.markdown("<div class='section-header'>Pricing Model (Time-of-Day Tariff)</div>", unsafe_allow_html=True)
    hours = list(range(24))
    fig_price = go.Figure(go.Bar(
        x=[f"{h:02d}:00" for h in hours],
        y=list(PRICE_BY_HOUR),
        marker_color=["#f85149" if p >= 7 else ("#d29922" if p >= 5 else "#3fb950")
                      for p in PRICE_BY_HOUR],
        text=[f"₹{p}" for p in PRICE_BY_HOUR],
        textposition="outside",
    ))
    fig_price.update_layout(
        paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        font_color="#e6edf3", height=280,
        xaxis=dict(gridcolor="#21262d"),
        yaxis=dict(title="Price (₹/kWh)", gridcolor="#21262d"),
        margin=dict(l=40, r=20, t=10, b=40),
        showlegend=False,
    )
    st.plotly_chart(fig_price, use_container_width=True)
    st.caption("🟢 Off-peak (₹2–3)  🟡 Medium (₹4–6)  🔴 Peak (₹7–9) — Agent learns to shift load to green hours")

    st.markdown("<div class='section-header'>File Structure</div>", unsafe_allow_html=True)
    st.code("""
smart_power_scheduler/
├── app.py          ← Streamlit UI (this file)
├── environment.py  ← Simulated home: devices, pricing, rewards
├── agent.py        ← Q-Learning agent (Q-table + ε-greedy policy)
├── baselines.py    ← 3 comparison strategies
└── main.py         ← CLI version: train + evaluate + save plots
""", language="bash")