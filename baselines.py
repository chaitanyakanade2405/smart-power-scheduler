"""
baselines.py  (v2 — Realistic baselines that also respect device constraints)
"""
import random
from environment import PowerEnvironment, DEVICES, PRICE_BY_HOUR, get_price_level, NUM_DEVICES


def always_on_policy(env):
    """All devices always ON every hour."""
    env.reset()
    total_cost = 0
    done = False
    while not done:
        # Find any ON action for device 0 (all will be ON anyway due to forced constraints)
        action = next(i for i, (d, s) in enumerate(env.action_list) if s == 1)
        _, _, done, info = env.step(action)
        total_cost += info["cost"]
    return total_cost


def fixed_schedule_policy(env):
    """
    Rule-based: non-essential devices run during cheapest hours,
    essential devices follow required slots + minimum runtime.
    """
    env.reset()
    total_cost = 0
    done = False
    while not done:
        hour = env.hour % 24
        price_level = get_price_level(hour)
        best_action = 0
        # Try to find a sensible action
        for i, (dev_idx, new_state) in enumerate(env.action_list):
            device = DEVICES[dev_idx]
            if device["essential"]:
                if new_state == 1:
                    best_action = i
                    break
            else:
                if price_level == 0 and new_state == 1:
                    best_action = i
                    break
                elif price_level == 2 and new_state == 2:
                    best_action = i
                    break
        _, _, done, info = env.step(best_action)
        total_cost += info["cost"]
    return total_cost


def random_policy(env):
    """Completely random scheduling."""
    env.reset()
    total_cost = 0
    done = False
    while not done:
        action = random.randint(0, env.num_actions - 1)
        _, _, done, info = env.step(action)
        total_cost += info["cost"]
    return total_cost