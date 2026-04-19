"""
baselines.py
------------
Three simple non-learning strategies to compare against the RL agent.
"""

import random


def always_on_policy(env):
    """All devices always ON — the worst-case scenario (maximum cost)."""
    state = env.reset()
    total_cost = 0
    done = False
    while not done:
        # Pick action that turns all devices ON: action_list has (dev, 1) for ON
        # We cycle through all ON actions each hour
        dev_idx = env.hour % env.num_actions
        # Find first ON action
        action = next(
            i for i, (d, s) in enumerate(env.action_list) if s == 1
        )
        _, _, done, info = env.step(action)
        total_cost += info["cost"]
    return total_cost


def fixed_schedule_policy(env):
    """
    Rule-based: run non-essential devices only during Night (cheap).
    Essential devices always ON.
    """
    state = env.reset()
    total_cost = 0
    done = False
    from environment import get_price_level, DEVICES

    while not done:
        hour        = env.hour % 24
        price_level = get_price_level(hour)
        # Choose an action based on fixed rules
        # Find a reasonable action: prefer OFF during peak for non-essential
        best_action = 0
        for i, (dev_idx, new_state) in enumerate(env.action_list):
            device = DEVICES[dev_idx]
            if device["essential"]:
                if new_state == 1:
                    best_action = i
                    break
            else:
                # Non-essential: ON during low price, OFF during peak
                if price_level == 0 and new_state == 1:
                    best_action = i
                    break
                elif price_level == 2 and new_state == 0:
                    best_action = i
                    break

        _, _, done, info = env.step(best_action)
        total_cost += info["cost"]
    return total_cost


def random_policy(env):
    """Completely random scheduling."""
    state = env.reset()
    total_cost = 0
    done = False
    while not done:
        action = random.randint(0, env.num_actions - 1)
        _, _, done, info = env.step(action)
        total_cost += info["cost"]
    return total_cost