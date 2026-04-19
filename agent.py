"""
agent.py
--------
Q-Learning agent with epsilon-greedy exploration.

Q(s, a) ← Q(s, a) + α * [reward + γ * max(Q(s', a')) − Q(s, a)]

The Q-table maps (state → action → value).
Over thousands of episodes the agent learns that running
high-power devices during off-peak hours yields higher rewards.
"""

import numpy as np
import random
from collections import defaultdict


class QLearningAgent:
    def __init__(
        self,
        num_actions,
        alpha=0.1,    # learning rate
        gamma=0.95,   # discount factor
        epsilon=1.0,  # initial exploration rate
        epsilon_min=0.05,
        epsilon_decay=0.995,
    ):
        self.num_actions   = num_actions
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: defaultdict → unseen states start with 0 for all actions
        self.q_table = defaultdict(lambda: np.zeros(num_actions))

    # ── ε-greedy action selection ────────────────────────────────────────────
    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)   # explore
        return int(np.argmax(self.q_table[state]))           # exploit

    # ── Q-table update (Bellman equation) ───────────────────────────────────
    def update(self, state, action, reward, next_state, done):
        current_q  = self.q_table[state][action]
        future_q   = 0.0 if done else np.max(self.q_table[next_state])
        target     = reward + self.gamma * future_q
        self.q_table[state][action] += self.alpha * (target - current_q)

    # ── decay ε after each episode ───────────────────────────────────────────
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ── greedy policy (for evaluation, no exploration) ───────────────────────
    def greedy_action(self, state):
        return int(np.argmax(self.q_table[state]))