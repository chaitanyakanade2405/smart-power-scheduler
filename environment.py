"""
environment.py
--------------
Simulates a home with electrical devices and time-of-day pricing.
The RL agent interacts with this environment to learn smart scheduling.
"""

import numpy as np

# ─── DEVICES ────────────────────────────────────────────────────────────────
# Each device: (name, power_kW, is_essential)
# Essential devices carry a comfort penalty if turned OFF at the wrong time
DEVICES = [
    {"name": "AC",              "power_kw": 1.5, "essential": True},
    {"name": "Lights",          "power_kw": 0.3, "essential": True},
    {"name": "Washing Machine", "power_kw": 0.8, "essential": False},
    {"name": "EV Charger",      "power_kw": 2.0, "essential": False},
]
NUM_DEVICES = len(DEVICES)

# ─── TIME SLOTS ─────────────────────────────────────────────────────────────
# 24 slots (one per hour), grouped into 4 periods
TIME_PERIODS = {
    "Morning":   list(range(6, 12)),   # 06:00–11:00
    "Afternoon": list(range(12, 18)),  # 12:00–17:00
    "Evening":   list(range(18, 23)),  # 18:00–22:00
    "Night":     list(range(23, 24)) + list(range(0, 6)),  # 23:00–05:00
}
PERIOD_LABELS = ["Morning", "Afternoon", "Evening", "Night"]

# ─── ELECTRICITY PRICING ────────────────────────────────────────────────────
# Price per kWh (₹/unit) by hour — mimics real Indian time-of-day tariffs
PRICE_BY_HOUR = np.array([
    2.0, 2.0, 2.0, 2.0, 2.0, 2.0,   # 00–05  Night  → Low
    4.0, 5.0, 6.0, 7.0, 7.0, 6.0,   # 06–11  Morning → Medium→High
    7.0, 8.0, 8.0, 7.0, 6.0, 5.0,   # 12–17  Afternoon → Peak
    9.0, 9.0, 8.0, 7.0, 6.0, 3.0,   # 18–23  Evening → Peak
])

def get_price_level(hour):
    price = PRICE_BY_HOUR[hour % 24]
    if price <= 3.0:
        return 0   # Low
    elif price <= 6.0:
        return 1   # Medium
    else:
        return 2   # High (Peak)

def get_period_index(hour):
    for i, (period, hours) in enumerate(TIME_PERIODS.items()):
        if hour in hours:
            return i
    return 3  # Night default


class PowerEnvironment:
    """
    State  = (time_period, price_level, load_level, device_0, device_1, ..., device_N)
    Action = integer index into a flat list of (device_index, new_state) pairs
             new_state: 0=OFF, 1=ON, 2=DELAY(skip this slot)
    """

    def __init__(self, num_hours=24):
        self.num_hours   = num_hours
        self.action_list = self._build_action_list()
        self.num_actions = len(self.action_list)
        self.reset()

    # ── build discrete action list ──────────────────────────────────────────
    def _build_action_list(self):
        actions = []
        for dev_idx in range(NUM_DEVICES):
            for new_state in [0, 1, 2]:   # 0=OFF, 1=ON, 2=DELAY
                actions.append((dev_idx, new_state))
        return actions  # 4 devices × 3 options = 12 actions

    # ── reset to start of a new day ─────────────────────────────────────────
    def reset(self):
        self.hour          = 0
        self.device_states = np.zeros(NUM_DEVICES, dtype=int)  # all OFF
        self.total_cost    = 0.0
        self.comfort_violations = 0
        self.peak_load_hours    = 0
        return self._get_state()

    # ── encode state as a tuple (hashable for Q-table) ──────────────────────
    def _get_state(self):
        hour        = self.hour % 24
        period      = get_period_index(hour)
        price_level = get_price_level(hour)
        total_kw    = sum(
            DEVICES[i]["power_kw"] * self.device_states[i]
            for i in range(NUM_DEVICES)
        )
        load_level = 0 if total_kw < 1.5 else (1 if total_kw < 3.5 else 2)
        return (period, price_level, load_level, *self.device_states.tolist())

    # ── step: agent takes an action ─────────────────────────────────────────
    def step(self, action_idx):
        dev_idx, new_state = self.action_list[action_idx]
        hour = self.hour % 24
        price_per_kwh = PRICE_BY_HOUR[hour]
        price_level   = get_price_level(hour)

        # Apply action (DELAY = keep device OFF this slot)
        if new_state == 2:
            self.device_states[dev_idx] = 0
        else:
            self.device_states[dev_idx] = new_state

        # ── Calculate cost for this hour ─────────────────────────────────
        total_kw   = sum(
            DEVICES[i]["power_kw"] * self.device_states[i]
            for i in range(NUM_DEVICES)
        )
        hourly_cost = total_kw * price_per_kwh   # ₹ for this hour

        # ── Reward components ─────────────────────────────────────────────
        reward = -hourly_cost  # negative: lower cost = higher reward

        # Extra penalty for running anything during peak hours
        if price_level == 2 and total_kw > 0:
            peak_penalty = -5.0
            self.peak_load_hours += 1
        else:
            peak_penalty = 0.0

        # Comfort penalty: turning OFF an essential device during active hours
        comfort_penalty = 0.0
        if dev_idx < NUM_DEVICES and DEVICES[dev_idx]["essential"]:
            # Essential devices should be ON during Morning/Evening (periods 0 & 2)
            active_period = (get_period_index(hour) in [0, 2])
            if new_state == 0 and active_period:
                comfort_penalty = -10.0
                self.comfort_violations += 1

        # Bonus for shifting to off-peak
        offpeak_bonus = +2.0 if price_level == 0 and total_kw > 0 else 0.0

        reward = reward + peak_penalty + comfort_penalty + offpeak_bonus
        self.total_cost += hourly_cost

        # ── Advance time ──────────────────────────────────────────────────
        self.hour += 1
        done  = self.hour >= self.num_hours
        state = self._get_state()
        info  = {
            "hour": hour,
            "cost": hourly_cost,
            "total_cost": self.total_cost,
            "load_kw": total_kw,
        }
        return state, reward, done, info