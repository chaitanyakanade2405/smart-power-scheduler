"""
main.py  (v2)
Smart Power Consumption Scheduler using Reinforcement Learning
Run: python main.py
"""

import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(__file__))
from environment import PowerEnvironment, DEVICES, PRICE_BY_HOUR, NUM_DEVICES
from agent       import QLearningAgent
from baselines   import always_on_policy, fixed_schedule_policy, random_policy

os.makedirs("outputs", exist_ok=True)

print("=" * 60)
print("  Smart Power Consumption Scheduler — RL Mini Project v2")
print("=" * 60)
print("\n[1/3] Training Q-Learning agent …")

NUM_EPISODES  = 2000
EVAL_INTERVAL = 100
WINDOW        = 100

env   = PowerEnvironment(num_hours=24)
agent = QLearningAgent(
    num_actions   = env.num_actions,
    alpha         = 0.1,
    gamma         = 0.95,
    epsilon       = 1.0,
    epsilon_min   = 0.05,
    epsilon_decay = 0.997,
)

episode_costs   = []
smoothed_costs  = []

for ep in range(NUM_EPISODES):
    state = env.reset(); done = False
    while not done:
        action = agent.choose_action(state)
        ns, reward, done, info = env.step(action)
        agent.update(state, action, reward, ns, done)
        state = ns
    agent.decay_epsilon()
    episode_costs.append(env.total_cost)
    start = max(0, ep - WINDOW + 1)
    smoothed_costs.append(np.mean(episode_costs[start:ep+1]))

    if (ep + 1) % EVAL_INTERVAL == 0:
        avg = np.mean(episode_costs[-EVAL_INTERVAL:])
        print(f"  Ep {ep+1:>4}/{NUM_EPISODES} | Avg Cost: ₹{avg:.2f} | ε: {agent.epsilon:.3f}")

print(f"\n  Training complete. States explored: {len(agent.q_table)}")

# ── Evaluation ─────────────────────────────────────────────────────────────
print("\n[2/3] Evaluating …")
NUM_EVAL = 100

rl_costs, rl_loads_by_hour = [], [[] for _ in range(24)]
for _ in range(NUM_EVAL):
    state = env.reset(); done = False; hourly = []
    while not done:
        a = agent.greedy_action(state)
        state, _, done, info = env.step(a)
        hourly.append(info["load_kw"])
    rl_costs.append(env.total_cost)
    for h, kw in enumerate(hourly[:24]):
        rl_loads_by_hour[h].append(kw)

ao_costs  = [always_on_policy(PowerEnvironment(24))      for _ in range(NUM_EVAL)]
fs_costs  = [fixed_schedule_policy(PowerEnvironment(24)) for _ in range(NUM_EVAL)]
rnd_costs = [random_policy(PowerEnvironment(24))         for _ in range(NUM_EVAL)]

rl_mean  = np.mean(rl_costs)
ao_mean  = np.mean(ao_costs)
fs_mean  = np.mean(fs_costs)
rnd_mean = np.mean(rnd_costs)

print(f"\n  {'Strategy':<22} {'Mean Daily Cost (₹)':>20}  {'Savings vs RL':>14}")
print(f"  {'-'*60}")
for label, mean in [("RL Agent",rl_mean),("Always ON",ao_mean),("Fixed Schedule",fs_mean),("Random",rnd_mean)]:
    diff = f"+₹{mean-rl_mean:.1f} ({(mean-rl_mean)/mean*100:.1f}%)" if mean > rl_mean else "—"
    print(f"  {label:<22} ₹{mean:>18.2f}  {diff:>14}")

# ── Plots ───────────────────────────────────────────────────────────────────
print("\n[3/3] Saving plots …")
COLORS = {"rl":"#2ecc71","ao":"#e74c3c","fs":"#3498db","rnd":"#f39c12","price":"#9b59b6"}

fig, ax = plt.subplots(figsize=(10,5))
ax.plot(episode_costs, alpha=0.2, color=COLORS["rl"], label="Episode cost")
ax.plot(smoothed_costs, lw=2.5, color=COLORS["rl"], label=f"{WINDOW}-ep avg")
ax.axhline(ao_mean, ls="--", lw=1.5, color=COLORS["ao"], label=f"Always ON ₹{ao_mean:.1f}")
ax.axhline(fs_mean, ls="-.", lw=1.5, color=COLORS["fs"], label=f"Fixed Sched ₹{fs_mean:.1f}")
ax.set_xlabel("Episode"); ax.set_ylabel("Daily Cost (₹)")
ax.set_title("Q-Learning: Cost Reduction Over Training", fontweight="bold")
ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
fig.savefig("outputs/plot1_training_curve.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(8,5))
labels = ["RL Agent","Always ON","Fixed Schedule","Random"]
means  = [rl_mean, ao_mean, fs_mean, rnd_mean]
colors = [COLORS["rl"],COLORS["ao"],COLORS["fs"],COLORS["rnd"]]
bars = ax.bar(labels, means, color=colors, edgecolor="white", width=0.5)
for bar, val in zip(bars, means):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3, f"₹{val:.1f}",
            ha="center", fontweight="bold")
ax.set_title(f"Policy Comparison — RL saves {(ao_mean-rl_mean)/ao_mean*100:.1f}% vs Always ON", fontweight="bold")
ax.set_ylabel("Mean Daily Cost (₹)"); ax.set_ylim(0, max(means)*1.18)
ax.grid(axis="y", alpha=0.3); fig.tight_layout()
fig.savefig("outputs/plot2_policy_comparison.png", dpi=150); plt.close()

avg_load = [np.mean(rl_loads_by_hour[h]) if rl_loads_by_hour[h] else 0 for h in range(24)]
fig, ax1 = plt.subplots(figsize=(12,5))
bar_colors = [COLORS["ao"] if PRICE_BY_HOUR[h]>=7 else ("#f39c12" if PRICE_BY_HOUR[h]>=5 else COLORS["rl"]) for h in range(24)]
ax1.bar(range(24), avg_load, color=bar_colors, alpha=0.75)
ax1.set_xlabel("Hour"); ax1.set_ylabel("Avg Load (kW)")
ax1.set_xticks(range(24)); ax1.set_xticklabels([f"{h:02d}" for h in range(24)], rotation=45)
ax2 = ax1.twinx()
ax2.plot(range(24), PRICE_BY_HOUR, color=COLORS["price"], lw=2.5, marker="o", ms=4)
ax2.set_ylabel("Price (₹/kWh)", color=COLORS["price"])
ax1.set_title("RL Agent: Avg Load vs Price by Hour", fontweight="bold")
ax1.grid(axis="y", alpha=0.3); fig.tight_layout()
fig.savefig("outputs/plot3_load_vs_price.png", dpi=150); plt.close()

print("  Saved 3 plots to outputs/")
print("\n✅ Done!")
print("="*60)