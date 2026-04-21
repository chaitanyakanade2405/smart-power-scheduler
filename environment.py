"""
environment.py  (v2 — Realistic Constraints)
---------------------------------------------
Key changes from v1:
  - Every device has a MINIMUM hours it must run per day
  - Every device has REQUIRED hours where it cannot be turned OFF
  - Comfort penalty is now proportional and much stronger
  - Reward scale is balanced so savings are realistic (20-40%)
"""

import numpy as np

DEVICES = [
    {
        "name":      "AC",
        "power_kw":  1.5,
        "essential": True,
        "min_hours": 8,
        "required":  list(range(12, 18)) + list(range(20, 23)),
    },
    {
        "name":      "Lights",
        "power_kw":  0.3,
        "essential": True,
        "min_hours": 6,
        "required":  list(range(18, 23)),
    },
    {
        "name":      "Washing Machine",
        "power_kw":  0.8,
        "essential": False,
        "min_hours": 1,
        "required":  [],
    },
    {
        "name":      "EV Charger",
        "power_kw":  2.0,
        "essential": False,
        "min_hours": 2,
        "required":  [],
    },
]
NUM_DEVICES = len(DEVICES)

TIME_PERIODS = {
    "Morning":   list(range(6, 12)),
    "Afternoon": list(range(12, 18)),
    "Evening":   list(range(18, 23)),
    "Night":     list(range(23, 24)) + list(range(0, 6)),
}
PERIOD_LABELS = ["Morning", "Afternoon", "Evening", "Night"]

PRICE_BY_HOUR = np.array([
    2.5, 2.5, 2.5, 2.5, 2.5, 2.5,
    4.0, 5.0, 6.5, 7.0, 7.0, 6.5,
    7.5, 8.0, 8.0, 7.5, 6.5, 5.0,
    9.0, 9.0, 8.5, 7.0, 6.0, 3.5,
])

def get_price_level(hour):
    p = PRICE_BY_HOUR[hour % 24]
    if p <= 3.5:   return 0
    elif p <= 6.5: return 1
    else:          return 2

def get_period_index(hour):
    for i, (_, hours) in enumerate(TIME_PERIODS.items()):
        if hour % 24 in hours:
            return i
    return 3


class PowerEnvironment:
    def __init__(self, num_hours=24):
        self.num_hours   = num_hours
        self.action_list = self._build_action_list()
        self.num_actions = len(self.action_list)
        self.reset()

    def _build_action_list(self):
        actions = []
        for dev_idx in range(NUM_DEVICES):
            for new_state in [0, 1, 2]:
                actions.append((dev_idx, new_state))
        return actions

    def reset(self):
        self.hour               = 0
        self.device_states      = np.zeros(NUM_DEVICES, dtype=int)
        self.hours_run          = np.zeros(NUM_DEVICES, dtype=int)
        self.total_cost         = 0.0
        self.comfort_violations = 0
        self.peak_load_hours    = 0
        return self._get_state()

    def _get_state(self):
        hour        = self.hour % 24
        period      = get_period_index(hour)
        price_level = get_price_level(hour)
        total_kw    = sum(DEVICES[i]["power_kw"] * self.device_states[i]
                         for i in range(NUM_DEVICES))
        load_level  = 0 if total_kw < 1.5 else (1 if total_kw < 3.5 else 2)
        run_levels  = tuple(
            min(2, self.hours_run[i] * 3 // max(1, DEVICES[i]["min_hours"]))
            for i in range(NUM_DEVICES)
        )
        return (period, price_level, load_level, *self.device_states.tolist(), *run_levels)

    def step(self, action_idx):
        dev_idx, new_state = self.action_list[action_idx]
        hour        = self.hour % 24
        price_level = get_price_level(hour)
        price_kw    = PRICE_BY_HOUR[hour]

        # Force ON in required slots
        if hour in DEVICES[dev_idx]["required"] and new_state in [0, 2]:
            new_state = 1

        # Force ON if minimum runtime is at risk
        hours_remaining  = self.num_hours - self.hour
        hours_still_need = DEVICES[dev_idx]["min_hours"] - self.hours_run[dev_idx]
        if hours_still_need > 0 and hours_still_need >= hours_remaining and new_state != 1:
            new_state = 1

        if new_state == 2:
            self.device_states[dev_idx] = 0
        else:
            self.device_states[dev_idx] = new_state

        for i in range(NUM_DEVICES):
            if self.device_states[i] == 1:
                self.hours_run[i] += 1

        total_kw    = sum(DEVICES[i]["power_kw"] * self.device_states[i]
                         for i in range(NUM_DEVICES))
        hourly_cost = total_kw * price_kw
        self.total_cost += hourly_cost

        reward = -hourly_cost

        if price_level == 2 and total_kw > 2.0:
            reward -= 8.0
            self.peak_load_hours += 1

        if DEVICES[dev_idx]["essential"] and new_state == 0:
            deficit = max(0, DEVICES[dev_idx]["min_hours"] - self.hours_run[dev_idx])
            if hour in DEVICES[dev_idx]["required"]:
                reward -= 20.0
            elif deficit > 2:
                reward -= 15.0
            else:
                reward -= 5.0
            self.comfort_violations += 1

        if price_level == 0 and not DEVICES[dev_idx]["essential"] and new_state == 1:
            reward += 5.0

        if self.hour == self.num_hours - 1:
            for i in range(NUM_DEVICES):
                shortfall = max(0, DEVICES[i]["min_hours"] - self.hours_run[i])
                reward -= shortfall * 8.0

        self.hour += 1
        done  = self.hour >= self.num_hours
        state = self._get_state()
        info  = {
            "hour":       hour,
            "cost":       hourly_cost,
            "total_cost": self.total_cost,
            "load_kw":    total_kw,
        }
        return state, reward, done, info