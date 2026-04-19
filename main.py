"""
main.py
-------
Smart Power Consumption Scheduler using Reinforcement Learning
==============================================================

Run this file to:
  1. Train the Q-Learning agent over 1000 simulated days
  2. Evaluate it against 3 baselines
  3. Generate 3 visualisation plots saved to ./outputs/

Usage:
    python main.py
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── local imports ─────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from environment import PowerEnvironment, DEVICES, PRICE_BY_HOUR, NUM_DEVICES
from agent       import QLearningAgent
from baselines   import always_on_policy, fixed_schedule_policy, random_policy

os.makedirs("outputs", exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# 1.  TRAINING
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  Smart Power Consumption Scheduler — RL Mini Project")
print("=" * 60)
print("\n[1/3] Training Q-Learning agent …")

NUM_EPISODES    = 1_000
EVAL_INTERVAL   = 50     # log every N episodes

env   = PowerEnvironment(num_hours=24)
agent = QLearningAgent(
    num_actions   = env.num_actions,
    alpha         = 0.1,
    gamma         = 0.95,
    epsilon       = 1.0,
    epsilon_min   = 0.05,
    epsilon_decay = 0.995,
)

episode_costs    = []
episode_rewards  = []
smoothed_costs   = []
WINDOW           = 50

for ep in range(NUM_EPISODES):
    state        = env.reset()
    total_reward = 0
    done         = False

    while not done:
        action              = agent.choose_action(state)
        next_state, reward, done, info = env.step(action)
        agent.update(state, action, reward, next_state, done)
        state        = next_state
        total_reward += reward

    agent.decay_epsilon()
    episode_costs.append(env.total_cost)
    episode_rewards.append(total_reward)

    if (ep + 1) % EVAL_INTERVAL == 0:
        avg_cost   = np.mean(episode_costs[-EVAL_INTERVAL:])
        avg_reward = np.mean(episode_rewards[-EVAL_INTERVAL:])
        print(f"  Episode {ep+1:>4}/{NUM_EPISODES}  |  "
              f"Avg Cost: ₹{avg_cost:.2f}  |  "
              f"Avg Reward: {avg_reward:.1f}  |  "
              f"ε: {agent.epsilon:.3f}")

# Rolling average for smooth curve
for i in range(len(episode_costs)):
    start = max(0, i - WINDOW + 1)
    smoothed_costs.append(np.mean(episode_costs[start:i+1]))

print(f"\n  Training complete. Q-table size: {len(agent.q_table)} states explored.")


# ══════════════════════════════════════════════════════════════════════════════
# 2.  EVALUATION  (greedy agent vs. baselines, 100 test episodes)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[2/3] Evaluating policies …")

NUM_EVAL = 100

# ── RL agent (greedy, ε=0) ────────────────────────────────────────────────
rl_costs, rl_loads_by_hour = [], [[] for _ in range(24)]

for _ in range(NUM_EVAL):
    state      = env.reset()
    done       = False
    hourly_kws = []

    while not done:
        action     = agent.greedy_action(state)
        state, _, done, info = env.step(action)
        hourly_kws.append(info["load_kw"])

    rl_costs.append(env.total_cost)
    for h, kw in enumerate(hourly_kws[:24]):
        rl_loads_by_hour[h].append(kw)

# ── Baselines ─────────────────────────────────────────────────────────────
ao_costs  = [always_on_policy(PowerEnvironment(24))    for _ in range(NUM_EVAL)]
fs_costs  = [fixed_schedule_policy(PowerEnvironment(24)) for _ in range(NUM_EVAL)]
rnd_costs = [random_policy(PowerEnvironment(24))       for _ in range(NUM_EVAL)]

rl_mean  = np.mean(rl_costs)
ao_mean  = np.mean(ao_costs)
fs_mean  = np.mean(fs_costs)
rnd_mean = np.mean(rnd_costs)

print(f"\n  {'Strategy':<22} {'Mean Daily Cost (₹)':>20}  {'vs RL':>10}")
print(f"  {'-'*56}")
for label, mean in [
    ("RL Agent (Q-Learning)",  rl_mean),
    ("Always ON",              ao_mean),
    ("Fixed Schedule",         fs_mean),
    ("Random",                 rnd_mean),
]:
    diff = f"+{mean - rl_mean:.2f}" if mean > rl_mean else f"{mean - rl_mean:.2f}"
    print(f"  {label:<22} {mean:>20.2f}  {diff:>10}")


# ══════════════════════════════════════════════════════════════════════════════
# 3.  VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n[3/3] Generating plots …")

COLORS = {
    "rl":    "#2ecc71",
    "ao":    "#e74c3c",
    "fs":    "#3498db",
    "rnd":   "#f39c12",
    "price": "#9b59b6",
    "peak":  "#e74c3c",
}

# ── Plot 1: Training curve (cost over episodes) ───────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(episode_costs,   alpha=0.25, color=COLORS["rl"], label="Episode cost")
ax.plot(smoothed_costs,  lw=2.5,     color=COLORS["rl"], label=f"Smoothed ({WINDOW}-ep avg)")
ax.axhline(ao_mean,  ls="--", lw=1.5, color=COLORS["ao"],  label=f"Always ON  ₹{ao_mean:.1f}")
ax.axhline(rnd_mean, ls=":",  lw=1.5, color=COLORS["rnd"], label=f"Random     ₹{rnd_mean:.1f}")
ax.set_xlabel("Training Episode (day)", fontsize=12)
ax.set_ylabel("Total Daily Electricity Cost (₹)", fontsize=12)
ax.set_title("Q-Learning Agent: Cost Reduction Over Training Episodes", fontsize=13, fontweight="bold")
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("outputs/plot1_training_curve.png", dpi=150)
plt.close()
print("  Saved: outputs/plot1_training_curve.png")

# ── Plot 2: Strategy comparison bar chart ────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
strategies = ["RL Agent\n(Q-Learning)", "Always ON", "Fixed\nSchedule", "Random"]
means      = [rl_mean, ao_mean, fs_mean, rnd_mean]
colors     = [COLORS["rl"], COLORS["ao"], COLORS["fs"], COLORS["rnd"]]
bars = ax.bar(strategies, means, color=colors, edgecolor="white", width=0.5)

for bar, val in zip(bars, means):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
            f"₹{val:.1f}", ha="center", va="bottom", fontweight="bold", fontsize=11)

savings_ao  = ((ao_mean  - rl_mean) / ao_mean)  * 100
savings_rnd = ((rnd_mean - rl_mean) / rnd_mean) * 100
ax.set_title(
    f"Policy Comparison — RL saves {savings_ao:.1f}% vs Always ON",
    fontsize=13, fontweight="bold"
)
ax.set_ylabel("Mean Daily Electricity Cost (₹)", fontsize=12)
ax.set_ylim(0, max(means) * 1.18)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("outputs/plot2_policy_comparison.png", dpi=150)
plt.close()
print("  Saved: outputs/plot2_policy_comparison.png")

# ── Plot 3: Hourly power load + price overlay ─────────────────────────────
avg_rl_load = [np.mean(rl_loads_by_hour[h]) if rl_loads_by_hour[h] else 0
               for h in range(24)]

fig, ax1 = plt.subplots(figsize=(12, 5))
hours = list(range(24))

# Bar: RL agent's average load per hour
bar_colors = [
    COLORS["peak"] if PRICE_BY_HOUR[h] >= 7 else
    ("#f39c12" if PRICE_BY_HOUR[h] >= 5 else COLORS["rl"])
    for h in hours
]
ax1.bar(hours, avg_rl_load, color=bar_colors, alpha=0.75, label="RL Avg Load (kW)")
ax1.set_xlabel("Hour of Day", fontsize=12)
ax1.set_ylabel("Average Power Load (kW)", fontsize=12, color="black")
ax1.set_xticks(hours)
ax1.set_xticklabels([f"{h:02d}:00" for h in hours], rotation=45, ha="right", fontsize=8)

# Line: electricity price
ax2 = ax1.twinx()
ax2.plot(hours, PRICE_BY_HOUR, color=COLORS["price"], lw=2.5,
         marker="o", ms=4, label="Price (₹/kWh)")
ax2.set_ylabel("Electricity Price (₹/kWh)", fontsize=12, color=COLORS["price"])
ax2.tick_params(axis="y", labelcolor=COLORS["price"])

# Legend
patches = [
    mpatches.Patch(color=COLORS["rl"],    label="Load — Off-peak"),
    mpatches.Patch(color="#f39c12",        label="Load — Medium"),
    mpatches.Patch(color=COLORS["peak"],   label="Load — Peak"),
    mpatches.Patch(color=COLORS["price"],  label="Price (₹/kWh)"),
]
ax1.legend(handles=patches, loc="upper left", fontsize=9)
ax1.set_title("RL Agent: Average Power Load vs Electricity Price by Hour",
              fontsize=13, fontweight="bold")
ax1.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("outputs/plot3_load_vs_price.png", dpi=150)
plt.close()
print("  Saved: outputs/plot3_load_vs_price.png")

print("\n✅ All done! Check the 'outputs/' folder for the three plots.")
print("=" * 60)