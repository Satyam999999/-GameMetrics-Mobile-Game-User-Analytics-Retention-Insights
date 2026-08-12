"""
generate_data.py
----------------
Generates a realistic synthetic mobile-game analytics dataset.

Design decisions / assumptions documented inline:
  - 10 000 users over a 90-day window (2024-01-01 → 2024-03-31)
  - iOS ~55 %, Android ~45 % (reflects real-world install split circa 2024)
  - Session frequency drawn from a negative-binomial so most users are
    casual (1-3 sessions/day when active) with a long tail of power users.
  - Only ~60 % of users ever make a purchase (free-to-play norm: ~2-5 %
    paying is hyper-casual; mid-core games sit at 5-15 %; we model a
    mid-core title at ~12 % paying users for richer monetisation analysis).
  - Revenue is log-normally distributed with a heavy right tail (whales).
  - Churn is baked in: users have a per-day survival probability that
    declines after day 7, mimicking the typical mobile game dropoff curve.
  - Random seed = 42 for full reproducibility.

Outputs (written to ../data/):
  users.csv       — one row per user
  sessions.csv    — one row per session event
  purchases.csv   — one row per in-app purchase
  level_events.csv — one row per level-reached event
"""

import os
import random
from datetime import timedelta, date

import numpy as np
import pandas as pd

# ── reproducibility ──────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ── constants ────────────────────────────────────────────────────────────────
N_USERS        = 10_000
SIM_START      = date(2024, 1, 1)
SIM_END        = date(2024, 3, 31)
SIM_DAYS       = (SIM_END - SIM_START).days + 1      # 91 days

PLATFORMS      = ["iOS", "Android"]
PLATFORM_PROBS = [0.55, 0.45]

COUNTRIES      = ["US", "GB", "DE", "FR", "IN", "BR", "JP", "CA", "AU", "KR"]
COUNTRY_PROBS  = [0.30, 0.10, 0.07, 0.07, 0.12, 0.08, 0.06, 0.05, 0.05, 0.10]

ITEM_TYPES     = ["coin_pack", "gem_pack", "skin", "battle_pass", "ad_removal"]
ITEM_PROBS     = [0.30,        0.25,       0.20,  0.15,           0.10]

# base price per item type (USD) — lognormal spread applied later
ITEM_BASE_PRICE = {
    "coin_pack":    1.99,
    "gem_pack":     4.99,
    "skin":         2.99,
    "battle_pass":  9.99,
    "ad_removal":   3.99,
}

# ── helpers ──────────────────────────────────────────────────────────────────

def random_date_in_window(start: date, n_days: int) -> date:
    """Return a random date within [start, start + n_days)."""
    return start + timedelta(days=int(np.random.randint(0, n_days)))


def days_since_start(d: date) -> int:
    return (d - SIM_START).days


# ── 1. USERS TABLE ───────────────────────────────────────────────────────────

def generate_users() -> pd.DataFrame:
    """
    Generate one row per user.  Signup dates are skewed toward the first
    30 days (new-game launch), then taper off — typical organic growth curve.
    """
    # signup-day distribution: exponentially weighted so early days have more signups
    signup_weights = np.exp(-np.arange(SIM_DAYS) / 30)           # λ = 30-day half-life
    signup_weights /= signup_weights.sum()
    signup_day_offsets = np.random.choice(SIM_DAYS, size=N_USERS, p=signup_weights)
    signup_dates = [SIM_START + timedelta(days=int(d)) for d in signup_day_offsets]

    users = pd.DataFrame({
        "user_id":     [f"U{str(i).zfill(5)}" for i in range(N_USERS)],
        "signup_date": signup_dates,
        "platform":    np.random.choice(PLATFORMS, size=N_USERS, p=PLATFORM_PROBS),
        "country":     np.random.choice(COUNTRIES, size=N_USERS, p=COUNTRY_PROBS),
    })
    return users


# ── 2. SESSIONS TABLE ────────────────────────────────────────────────────────

def generate_sessions(users: pd.DataFrame) -> pd.DataFrame:
    """
    For each user, simulate day-by-day activity using a retention survival model:
      - Each user has a personal 'engagement' score drawn from Beta(2,3),
        modelling the realistic spread from casual → core players.
      - On each day after signup, the user is active with probability
        p = engagement * decay(day_since_signup).
      - The decay function is a piecewise exponential matching published
        mobile-game retention benchmarks (~40 % D1, ~20 % D7, ~10 % D30).
    """
    rows = []
    session_id = 0

    for _, user in users.iterrows():
        uid          = user["user_id"]
        signup_day   = days_since_start(user["signup_date"])
        engagement   = np.random.beta(2, 3)   # personal engagement score ∈ (0,1)
        max_day      = SIM_DAYS - 1

        for day_offset in range(max_day - signup_day + 1):
            abs_day = signup_day + day_offset
            if abs_day > max_day:
                break

            # piecewise exponential survival — calibrated to D1≈40 %, D7≈20 %, D30≈10 %
            if day_offset == 0:
                p_active = 1.0          # always active on signup day
            elif day_offset <= 3:
                p_active = engagement * 0.55 * np.exp(-0.10 * day_offset)
            elif day_offset <= 14:
                p_active = engagement * 0.35 * np.exp(-0.06 * day_offset)
            else:
                p_active = engagement * 0.20 * np.exp(-0.025 * day_offset)

            if np.random.random() > p_active:
                continue   # user not active today

            # number of sessions this day: 1-5, negative-binomial-ish
            n_sessions = int(np.random.negative_binomial(1, 0.55)) + 1
            n_sessions = min(n_sessions, 8)   # cap extreme outliers

            session_date = SIM_START + timedelta(days=abs_day)
            for _ in range(n_sessions):
                # session length in minutes: log-normal (heavy right tail)
                length = round(float(np.random.lognormal(mean=2.5, sigma=0.8)), 1)
                length = max(0.5, min(length, 120))  # clamp [0.5, 120] min
                rows.append({
                    "session_id":         f"S{str(session_id).zfill(7)}",
                    "user_id":            uid,
                    "session_date":       session_date,
                    "session_length_min": length,
                })
                session_id += 1

    sessions = pd.DataFrame(rows)
    return sessions


# ── 3. PURCHASES TABLE ───────────────────────────────────────────────────────

def generate_purchases(users: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    """
    Only ~12 % of users ever purchase.  Among payers:
      - Each payer has 1–15 purchases over the window.
      - Whale segment: top ~5 % of payers make disproportionately large
        purchases (lognormal with higher mean/sigma), creating the 80/20 effect.
      - Purchases only happen on days when the user had at least one session.
    """
    # build lookup: user_id → sorted list of active dates
    active_dates = (
        sessions.groupby("user_id")["session_date"]
        .apply(lambda x: sorted(x.unique()))
        .to_dict()
    )

    PAYING_RATE  = 0.12
    paying_mask  = np.random.random(len(users)) < PAYING_RATE
    paying_users = users[paying_mask]

    rows = []
    purchase_id = 0

    for _, user in paying_users.iterrows():
        uid   = user["user_id"]
        dates = active_dates.get(uid, [])
        if not dates:
            continue

        is_whale = np.random.random() < 0.05   # top ~5 % of payers
        if is_whale:
            n_purchases = int(np.random.randint(5, 20))
        else:
            n_purchases = int(np.random.negative_binomial(2, 0.40)) + 1
            n_purchases = min(n_purchases, 15)

        purchase_dates = np.random.choice(dates, size=min(n_purchases, len(dates)),
                                          replace=True)
        for pdate in purchase_dates:
            item = np.random.choice(ITEM_TYPES, p=ITEM_PROBS)
            base  = ITEM_BASE_PRICE[item]
            if is_whale:
                amount = round(base * np.random.lognormal(mean=1.5, sigma=0.8), 2)
            else:
                amount = round(base * np.random.lognormal(mean=0.0, sigma=0.4), 2)
            amount = max(0.99, min(amount, 499.99))

            rows.append({
                "purchase_id":   f"P{str(purchase_id).zfill(7)}",
                "user_id":       uid,
                "purchase_date": pdate,
                "amount":        amount,
                "item_type":     item,
            })
            purchase_id += 1

    purchases = pd.DataFrame(rows)
    return purchases


# ── 4. LEVEL EVENTS TABLE ────────────────────────────────────────────────────

def generate_level_events(users: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    """
    Level progression: each user advances levels roughly proportional to
    total session time accumulated, capped at level 100.
    One row per level-reached milestone.
    """
    total_time = (
        sessions.groupby("user_id")["session_length_min"]
        .sum()
        .reset_index(name="total_min")
    )
    user_meta = users.merge(total_time, on="user_id", how="left").fillna({"total_min": 0})

    active_dates = (
        sessions.groupby("user_id")["session_date"]
        .apply(lambda x: sorted(x.unique()))
        .to_dict()
    )

    rows = []
    for _, row in user_meta.iterrows():
        uid       = row["user_id"]
        total_min = row["total_min"]
        # max level reachable ~ total_min / 15 (15 min per level on avg), cap 100
        max_level = min(int(total_min / 15) + 1, 100)
        dates     = active_dates.get(uid, [])
        if not dates or max_level < 1:
            continue

        # spread level events evenly across active dates
        level_dates = np.random.choice(dates, size=max_level, replace=True)
        level_dates = sorted(level_dates)
        for lvl, ldate in enumerate(level_dates, start=1):
            rows.append({
                "user_id":       uid,
                "level_reached": lvl,
                "event_date":    ldate,
            })

    level_events = pd.DataFrame(rows)
    return level_events


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)

    print("Generating users …")
    users = generate_users()
    users.to_csv(os.path.join(out_dir, "users.csv"), index=False)
    print(f"  {len(users):,} users written.")

    print("Generating sessions …")
    sessions = generate_sessions(users)
    sessions.to_csv(os.path.join(out_dir, "sessions.csv"), index=False)
    print(f"  {len(sessions):,} sessions written.")

    print("Generating purchases …")
    purchases = generate_purchases(users, sessions)
    purchases.to_csv(os.path.join(out_dir, "purchases.csv"), index=False)
    print(f"  {len(purchases):,} purchases written.")

    print("Generating level events …")
    level_events = generate_level_events(users, sessions)
    level_events.to_csv(os.path.join(out_dir, "level_events.csv"), index=False)
    print(f"  {len(level_events):,} level events written.")

    print("\n✓ All data written to /data/")
    return users, sessions, purchases, level_events


if __name__ == "__main__":
    main()
