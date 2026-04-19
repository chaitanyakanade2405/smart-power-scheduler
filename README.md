# ⚡ Smart Power Consumption Scheduler using Reinforcement Learning

A **Q-Learning** based agent that intelligently schedules home electrical devices
(AC, Lights, Washing Machine, EV Charger) to minimise electricity bills by shifting
load to off-peak hours — achieving up to **97.7% cost savings** vs always-on strategy.

---

## 📌 Problem Statement

Unplanned power usage leads to:
- High electricity costs due to peak-hour consumption (₹9/unit at 6PM–10PM)
- Overloading of the power grid
- Inefficient utilisation of appliances and energy resources

Traditional rule-based approaches are static. This project uses **Reinforcement Learning**
to learn an optimal dynamic scheduling policy through interaction with a simulated environment.

---

## 🧠 How It Works

### RL Formulation

| Component | Description |
|---|---|
| **Agent** | Power Scheduler Controller |
| **Environment** | Simulated home with 4 devices + time-of-day pricing |
| **State** | `(time_period, price_level, load_level, device_states)` |
| **Actions** | Turn each device ON / OFF / DELAY |
| **Algorithm** | Q-Learning with ε-greedy exploration |

### Q-Learning Update Rule

```
Q(s, a) ← Q(s, a) + α × [reward + γ × max Q(s', a') − Q(s, a)]
```

### Reward Design

| Condition | Reward |
|---|---|
| Running devices during peak hours | −5 |
| Turning OFF essential device during active period | −10 |
| Shifting load to off-peak hours | +2 |
| Electricity cost this hour | −cost |

---

## 🏠 Devices Modelled

| Device | Power | Essential |
|---|---|---|
| ❄️ AC | 1.5 kW | Yes |
| 💡 Lights | 0.3 kW | Yes |
| 🫧 Washing Machine | 0.8 kW | No |
| 🔋 EV Charger | 2.0 kW | No |

---

## 📊 Results

| Strategy | Mean Daily Cost (₹) |
|---|---|
| **RL Agent (Q-Learning)** | **₹4.50** |
| Always ON | ₹195.00 |
| Fixed Schedule | ₹195.00 |
| Random | ₹177.26 |

> RL agent saves **97.7%** compared to the Always ON baseline.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/smart-power-scheduler.git
cd smart-power-scheduler

# Install dependencies
pip install -r requirements.txt
```

### Run the Streamlit Dashboard (Recommended)

```bash
streamlit run app.py
# OR on Windows if the above doesn't work:
python -m streamlit run app.py
```

Opens at **http://localhost:8501**

### Run CLI Version (saves graphs to outputs/)

```bash
python main.py
```

---

## 📁 Project Structure

```
smart_power_scheduler/
├── app.py           → Streamlit interactive dashboard
├── environment.py   → Simulated home environment (devices, pricing, rewards)
├── agent.py         → Q-Learning agent (Q-table + ε-greedy policy)
├── baselines.py     → 3 comparison strategies (Always ON, Fixed, Random)
├── main.py          → CLI training + evaluation + plot generation
├── requirements.txt → Python dependencies
└── README.md        → This file
```

---

## 🖥️ Dashboard Features

- **Train & Evaluate** — Live training with real-time cost graph
- **Results & Graphs** — 4 interactive Plotly charts
- **Live Simulation** — Watch the agent schedule a full 24-hour day
- **How It Works** — Q-Learning theory, reward design, pricing model

---

## 🔮 Future Enhancements

- Incorporate renewable energy sources (solar panels, batteries)
- Multi-home / multi-campus scenario using Multi-Agent RL
- Real-time electricity pricing API integration
- Minimum runtime constraints per device for realistic modelling

---

## 📚 Tech Stack

`Python` · `NumPy` · `Streamlit` · `Plotly` · `Matplotlib` · `Q-Learning`

---

## 👨‍💻 Author

Made as part of a Reinforcement Learning Mini Project.
