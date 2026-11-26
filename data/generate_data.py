#!/usr/bin/env python
"""
Synthetic data generator for the Bharat Product Analytics portfolio project.

Simulates 25,000 users of a vernacular super-app (Local News, Lokal Jobs,
Matrimony, Astro) across 12 Tier-2/Tier-3 Indian districts over a 60-day
window and writes:

    data/bharat_app.db            SQLite DB with `users` and `events` tables
    data/samples/users_sample.csv 1,000 random users
    data/samples/events_sample.csv all events of those sampled users

Planted behavioural patterns (the "ground truth" for downstream analysis):
  1. WhatsApp_Referral users retain better (D7/D30) and convert to job
     applications more than Paid_Meta users.
  2. job_click -> job_apply_submit leaks heavily on 2GB-RAM devices.
  3. Week 5: content_view / job_apply_submit collapse in one district while
     app_open / feed_scroll traffic stays normal (root-cause exercise).
  4. A/B test: treatment_vernacular_onboarding lifts Day-1 activation
     (content_view >= 2 or job_apply_submit >= 1 within 24h of signup) by ~14%
     relative, with crash / drop-off guardrails flat.

Usage:
    python data/generate_data.py                 # generate + validate
    python data/generate_data.py --validate-only # re-run checks on existing DB
"""
from __future__ import annotations

import argparse
import math
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
N_USERS = 25_000
N_DAYS = 60
START = np.datetime64("2026-08-03T00:00:00", "s")  # Monday, IST
END = START + np.timedelta64(N_DAYS, "D")          # exclusive
DAY = 86_400
WEEK = 7 * DAY
WINDOW_SEC = N_DAYS * DAY

ANOMALY_DISTRICT = "Warangal"
ANOMALY_DAYS = (28, 34)  # inclusive 0-indexed study days == Week 5
ANOMALY_DROP = {"content_view": 0.70, "job_apply_submit": 0.75}

DATA_DIR = Path(__file__).resolve().parent
DB_PATH = DATA_DIR / "bharat_app.db"
SAMPLES_DIR = DATA_DIR / "samples"
SAMPLE_USERS = 1_000

DISTRICTS = [  # district, tier, home language, relative user share
    ("Gorakhpur", "Tier-2", "Hindi", 1.30),
    ("Sitapur", "Tier-3", "Hindi", 0.90),
    ("Bahraich", "Tier-3", "Hindi", 0.80),
    ("Warangal", "Tier-2", "Telugu", 1.20),
    ("Guntur", "Tier-2", "Telugu", 1.10),
    ("Karimnagar", "Tier-3", "Telugu", 0.80),
    ("Hubballi-Dharwad", "Tier-2", "Kannada", 1.10),
    ("Raichur", "Tier-3", "Kannada", 0.70),
    ("Kalaburagi", "Tier-3", "Kannada", 0.80),
    ("Nashik", "Tier-2", "Marathi", 1.20),
    ("Kolhapur", "Tier-2", "Marathi", 1.00),
    ("Latur", "Tier-3", "Marathi", 0.80),
]
LANGUAGES = ["Hindi", "Telugu", "Kannada", "Marathi"]
HOME_LANGUAGE_SHARE = 0.85  # the rest pick a Hindi UI

CHANNELS = ["WhatsApp_Referral", "Organic_PlayStore", "Paid_Meta", "QR_Offline"]
CHANNEL_SHARE = [0.30, 0.30, 0.28, 0.12]
WA, ORGANIC, PAID, QR = range(len(CHANNELS))
RAM_LEVELS = np.array([2, 3, 4, 6])
RAM_SHARE = {"Tier-2": [0.20, 0.30, 0.32, 0.18], "Tier-3": [0.32, 0.32, 0.26, 0.10]}
TIERS = ["Tier-2", "Tier-3"]
VARIANTS = ["control", "treatment_vernacular_onboarding"]
VERTICALS = ["Local_News", "Lokal_Jobs", "Matrimony", "Astro"]
NEWS, JOBS, MATRIMONY, ASTRO = range(len(VERTICALS))
EVENT_NAMES = [
    "app_open", "feed_scroll", "content_view", "job_click", "job_apply_start",
    "job_apply_submit", "whatsapp_share", "payment_initiate", "payment_success",
]
(APP_OPEN, FEED_SCROLL, CONTENT_VIEW, JOB_CLICK, APPLY_START, APPLY_SUBMIT,
 WA_SHARE, PAY_INIT, PAY_SUCCESS) = range(len(EVENT_NAMES))

# --- Behavioural knobs (indexed by channel / RAM position) -----------------
# Day-1 activation probability = base * channel mult * treatment mult
ACT_BASE = 0.36
ACT_TREATMENT_MULT = 1.14
ACT_CHANNEL_MULT = np.array([1.15, 1.05, 0.85, 1.00])
# Daily return prob on day d = engagement * boost * (amp * (d+1)^-decay + floor)
RET_AMP = np.array([0.55, 0.50, 0.42, 0.46])
RET_FLOOR = np.array([0.12, 0.09, 0.04, 0.07])
RET_DECAY = 0.60
RET_BOOST_ACTIVATED = 1.15
RET_BOOST_NOT_ACTIVATED = 0.92
ENGAGEMENT_SIGMA = 0.5
EXTRA_SESSIONS_LAMBDA = 0.5       # sessions per active day = 1 + Poisson
DAY0_EXTRA_SESSIONS_LAMBDA = 0.4
# Session composition
BOUNCE_BY_RAM = np.array([0.18, 0.11, 0.08, 0.06])       # app_open-only session = crash proxy
APPLY_START_BY_RAM = np.array([0.48, 0.56, 0.57, 0.58])  # per job_click
APPLY_SUBMIT_BY_RAM = np.array([0.38, 0.70, 0.73, 0.75])  # per job_apply_start
SUBMIT_CHANNEL_MULT = np.array([1.12, 1.00, 0.85, 0.97])
FEED_SCROLL_LAMBDA = np.array([2.5, 1.5, 1.5, 1.5])      # by vertical
CONTENT_VIEW_LAMBDA = np.array([1.8, 0.8, 1.3, 1.3])
JOB_CLICK_LAMBDA = 1.3
PAY_INIT_PROB = np.array([0.0, 0.0, 0.09, 0.07])
PAY_SUCCESS_PROB = 0.67
PAY_SUCCESS_PROB_2GB = 0.55
SHARE_LAMBDA = np.array([0.30, 0.10, 0.10, 0.10])        # by channel
VERTICAL_BASE = np.array([0.40, 0.30, 0.15, 0.15])
VERTICAL_TIER3_SHIFT = np.array([-0.10, 0.10, 0.0, 0.0])
VERTICAL_LANG_SHIFT = {  # Matrimony / Astro over-index for Hindi & Marathi
    "Hindi": np.array([-0.03, -0.04, 0.03, 0.04]),
    "Marathi": np.array([-0.03, -0.04, 0.03, 0.04]),
    "Telugu": np.array([0.02, 0.02, -0.02, -0.02]),
    "Kannada": np.array([0.02, 0.02, -0.02, -0.02]),
}
# Local clock-time profile of app usage (morning commute + evening peak)
HOUR_WEIGHTS = np.array([
    0.30, 0.20, 0.15, 0.10, 0.15, 0.40, 1.00, 1.80, 2.20, 1.90, 1.50, 1.40,
    1.60, 1.50, 1.20, 1.10, 1.20, 1.50, 2.00, 2.60, 2.80, 2.40, 1.50, 0.70,
])
HOUR_P = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def clock_seconds(rng: np.random.Generator, n: int) -> np.ndarray:
    """Seconds since local midnight, following the hourly usage profile."""
    hour = rng.choice(24, size=n, p=HOUR_P)
    return hour * 3600 + rng.integers(0, 3600, size=n)


def offset_in_window(rng: np.random.Generator, signup_clock: np.ndarray,
                     day: np.ndarray | int) -> np.ndarray:
    """Session offset (s since signup) on `day` days since signup.

    Lands in [day*24h, day*24h + 23h) so "Dn" windows are exact, at a realistic
    local clock time; the last hour is left free so session events never spill
    into the next window.
    """
    target = clock_seconds(rng, len(signup_clock))
    within = (target - signup_clock) % DAY
    return day * DAY + np.minimum(within, DAY - 3600)


def to_ts(sec: np.ndarray) -> np.ndarray:
    """Seconds since START -> 'YYYY-MM-DD HH:MM:SS' strings."""
    s = np.datetime_as_string(START + sec.astype("timedelta64[s]"), unit="s")
    return np.char.replace(s, "T", " ")


def within_group_rank(group_sizes: np.ndarray) -> np.ndarray:
    first = np.cumsum(group_sizes) - group_sizes
    return np.arange(group_sizes.sum()) - np.repeat(first, group_sizes)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def generate_users(rng: np.random.Generator) -> pd.DataFrame:
    n = N_USERS
    dist = pd.DataFrame(DISTRICTS, columns=["district", "tier", "home_language", "weight"])
    d_idx = rng.choice(len(dist), size=n, p=dist.weight / dist.weight.sum())
    tier = dist.tier.to_numpy()[d_idx]
    home = dist.home_language.to_numpy()[d_idx]
    language = np.where(rng.random(n) < HOME_LANGUAGE_SHARE, home, "Hindi")

    ch_idx = rng.choice(len(CHANNELS), size=n, p=CHANNEL_SHARE)
    ram_idx = np.empty(n, dtype=np.int64)
    for t, p in RAM_SHARE.items():
        m = tier == t
        ram_idx[m] = rng.choice(len(RAM_LEVELS), size=m.sum(), p=p)
    treat = (rng.random(n) < 0.5).astype(np.int64)

    days = np.arange(N_DAYS)
    weekend = (days % 7) >= 5  # START is a Monday
    day_w = (1 + 0.6 * days / (N_DAYS - 1)) * np.where(weekend, 1.15, 1.0)
    signup_day = rng.choice(N_DAYS, size=n, p=day_w / day_w.sum())
    signup_clock = clock_seconds(rng, n)

    users = pd.DataFrame({
        "district": dist.district.to_numpy()[d_idx],
        "tier": tier,
        "language": language,
        "ch_idx": ch_idx,
        "ram_idx": ram_idx,
        "treat": treat,
        "signup_clock": signup_clock,
        "signup_sec": signup_day * DAY + signup_clock,
    })
    users = users.sort_values("signup_sec", kind="stable").reset_index(drop=True)
    users.insert(0, "user_id", [f"U{i:06d}" for i in range(1, n + 1)])
    return users


def simulate_sessions(rng: np.random.Generator, users: pd.DataFrame):
    """Return (sessions frame sorted by start time, activated flag per user)."""
    n = len(users)
    ch = users.ch_idx.to_numpy()
    signup_sec = users.signup_sec.to_numpy()
    signup_clock = users.signup_clock.to_numpy()

    # Activation is decided up front; day-0 behaviour is shaped to match it.
    # Stratified draw: exactly round(n * p) random users per channel x variant
    # cell, so the realised lift tracks ACT_TREATMENT_MULT instead of seed luck.
    p_act = ACT_BASE * ACT_CHANNEL_MULT[ch] * np.where(users.treat == 1, ACT_TREATMENT_MULT, 1.0)
    activated = np.zeros(n, dtype=bool)
    strata = ch * 2 + users.treat.to_numpy()
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        k = round(len(idx) * min(p_act[idx[0]], 0.95))
        activated[rng.choice(idx, size=k, replace=False)] = True
    engagement = rng.lognormal(-0.5 * ENGAGEMENT_SIGMA**2, ENGAGEMENT_SIGMA, n)

    # Day 0: first session at the signup moment, plus a few more within 24h.
    n0 = 1 + rng.poisson(DAY0_EXTRA_SESSIONS_LAMBDA, n)
    u0 = np.repeat(np.arange(n), n0)
    rank0 = within_group_rank(n0)
    off0 = np.where(rank0 == 0, 0, offset_in_window(rng, signup_clock[u0], 0))
    off0 = np.where((rank0 > 0) & (off0 == 0), 60, off0)  # keep the signup session unique

    # Days 1..59: decaying return probability, only while observable.
    d = np.arange(1, N_DAYS)
    boost = np.where(activated, RET_BOOST_ACTIVATED, RET_BOOST_NOT_ACTIVATED)
    p_ret = (engagement * boost)[:, None] * (
        RET_AMP[ch][:, None] * (d + 1.0) ** -RET_DECAY + RET_FLOOR[ch][:, None])
    observable = signup_sec[:, None] + d[None, :] * DAY < WINDOW_SEC
    active = (rng.random(p_ret.shape) < np.clip(p_ret, 0, 0.95)) & observable
    ui, di = np.nonzero(active)
    k = 1 + rng.poisson(EXTRA_SESSIONS_LAMBDA, len(ui))
    u1 = np.repeat(ui, k)
    day1 = np.repeat(d[di], k)
    off1 = offset_in_window(rng, signup_clock[u1], day1)

    sess = pd.DataFrame({
        "user": np.concatenate([u0, u1]),
        "day": np.concatenate([np.zeros_like(u0), day1]),
        "offset": np.concatenate([off0, off1]),
    })
    sess["start_sec"] = signup_sec[sess.user] + sess.offset
    sess = sess[sess.start_sec < WINDOW_SEC]
    sess = sess.sort_values(["start_sec", "user"], kind="stable").reset_index(drop=True)
    return sess, activated


def compose_sessions(rng: np.random.Generator, users: pd.DataFrame,
                     sess: pd.DataFrame, activated: np.ndarray):
    """Per-session event counts (S x len(EVENT_NAMES)) and vertical index."""
    S = len(sess)
    u = sess.user.to_numpy()
    ch = users.ch_idx.to_numpy()[u]
    ram = users.ram_idx.to_numpy()[u]

    # Vertical mix by tier and language
    vp = np.tile(VERTICAL_BASE, (len(users), 1))
    vp[users.tier.to_numpy() == "Tier-3"] += VERTICAL_TIER3_SHIFT
    for lang, shift in VERTICAL_LANG_SHIFT.items():
        vp[users.language.to_numpy() == lang] += shift
    vp /= vp.sum(axis=1, keepdims=True)
    cum = vp[u].cumsum(axis=1)
    v = np.minimum((rng.random(S)[:, None] > cum).sum(axis=1), len(VERTICALS) - 1)

    C = np.zeros((S, len(EVENT_NAMES)), dtype=np.int64)
    C[:, APP_OPEN] = 1
    C[:, FEED_SCROLL] = 1 + rng.poisson(FEED_SCROLL_LAMBDA[v] - 1)  # >=1 in any non-bounce session
    C[:, CONTENT_VIEW] = rng.poisson(CONTENT_VIEW_LAMBDA[v])
    C[:, JOB_CLICK] = rng.poisson(JOB_CLICK_LAMBDA, S) * (v == JOBS)
    C[:, APPLY_START] = rng.binomial(C[:, JOB_CLICK], APPLY_START_BY_RAM[ram])
    C[:, APPLY_SUBMIT] = rng.binomial(
        C[:, APPLY_START], np.clip(APPLY_SUBMIT_BY_RAM[ram] * SUBMIT_CHANNEL_MULT[ch], 0, 0.95))
    C[:, WA_SHARE] = rng.poisson(SHARE_LAMBDA[ch] * np.where(v == NEWS, 1.5, 1.0)) * (
        (C[:, CONTENT_VIEW] + C[:, JOB_CLICK]) > 0)
    C[:, PAY_INIT] = rng.binomial(1, PAY_INIT_PROB[v])
    C[:, PAY_SUCCESS] = rng.binomial(
        C[:, PAY_INIT], np.where(RAM_LEVELS[ram] == 2, PAY_SUCCESS_PROB_2GB, PAY_SUCCESS_PROB))

    # Bounce / crash proxy: app_open only. Depends on RAM, never on variant.
    bounce = rng.random(S) < BOUNCE_BY_RAM[ram]
    C[bounce, 1:] = 0

    # --- Enforce the pre-drawn Day-1 activation outcome on day-0 sessions ---
    day0 = sess.day.to_numpy() == 0
    act_s = activated[u]
    first_of_user = np.full(len(users), -1)
    first_idx = np.flatnonzero(day0 & (sess.offset.to_numpy() == 0))
    first_of_user[u[first_idx]] = first_idx

    # Not activated: at most one content_view and no job funnel in first 24h.
    m = day0 & ~act_s
    C[m, CONTENT_VIEW] = 0
    C[m, JOB_CLICK:APPLY_SUBMIT + 1] = 0
    C[m, WA_SHARE] = 0
    fm = first_idx[~act_s[first_idx] & ~bounce[first_idx]]
    C[fm, CONTENT_VIEW] = rng.binomial(1, 0.5, len(fm))

    # Activated: top up the signup session if the condition isn't already met.
    cv0 = np.bincount(u[day0], weights=C[day0, CONTENT_VIEW], minlength=len(users))
    sub0 = np.bincount(u[day0], weights=C[day0, APPLY_SUBMIT], minlength=len(users))
    need = activated & (cv0 < 2) & (sub0 == 0)
    fs = first_of_user[need]
    C[fs, FEED_SCROLL] = np.maximum(C[fs, FEED_SCROLL], 1)
    C[fs, CONTENT_VIEW] += (2 - cv0[need]).astype(np.int64)
    return C, v


def expand_events(rng: np.random.Generator, users: pd.DataFrame,
                  sess: pd.DataFrame, C: np.ndarray, v: np.ndarray) -> pd.DataFrame:
    S, K = C.shape
    n_ev = C.sum(axis=1)
    ev_type = np.repeat(np.tile(np.arange(K), S), C.ravel())
    ev_sess = np.repeat(np.arange(S), n_ev)
    rank = within_group_rank(n_ev)

    # Within-session timing: app_open at session start, then dwell gaps.
    gaps = np.where(rank == 0, 0, (rng.gamma(2.0, 12.0, len(ev_type)) + 2).astype(np.int64))
    cum = np.cumsum(gaps)
    first = np.cumsum(n_ev) - n_ev
    ev_sec = sess.start_sec.to_numpy()[ev_sess] + cum - np.repeat(cum[first], n_ev)

    ev_user = sess.user.to_numpy()[ev_sess]
    keep = ev_sec < WINDOW_SEC

    # Week-5 incident: content & applications vanish in one district.
    is_district = users.district.to_numpy()[ev_user] == ANOMALY_DISTRICT
    study_day = ev_sec // DAY
    in_window = (study_day >= ANOMALY_DAYS[0]) & (study_day <= ANOMALY_DAYS[1])
    r = rng.random(len(ev_type))
    for name, drop in ANOMALY_DROP.items():
        hit = is_district & in_window & (ev_type == EVENT_NAMES.index(name)) & (r < drop)
        keep &= ~hit

    ev_type, ev_sess, rank, ev_sec, ev_user = (a[keep] for a in (ev_type, ev_sess, rank, ev_sec, ev_user))
    order = np.lexsort((rank, ev_sess, ev_sec))
    ev_type, ev_sess, ev_sec, ev_user = (a[order] for a in (ev_type, ev_sess, ev_sec, ev_user))

    session_ids = np.array([f"S{i:07d}" for i in range(1, S + 1)], dtype=object)
    return pd.DataFrame({
        "event_id": np.arange(1, len(ev_type) + 1),
        "user_id": users.user_id.to_numpy()[ev_user],
        "event_ts": to_ts(ev_sec),
        "session_id": session_ids[ev_sess],
        "vertical": np.array(VERTICALS, dtype=object)[v[ev_sess]],
        "event_name": np.array(EVENT_NAMES, dtype=object)[ev_type],
    })


def finalize_users(users: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "user_id": users.user_id,
        "signup_ts": to_ts(users.signup_sec.to_numpy()),
        "district": users.district,
        "tier": users.tier,
        "language": users.language,
        "acquisition_channel": np.array(CHANNELS, dtype=object)[users.ch_idx],
        "device_ram_gb": RAM_LEVELS[users.ram_idx],
        "experiment_variant": np.array(VARIANTS, dtype=object)[users.treat],
    })


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE users (
    user_id             TEXT PRIMARY KEY,
    signup_ts           TEXT NOT NULL,
    district            TEXT NOT NULL,
    tier                TEXT NOT NULL,
    language            TEXT NOT NULL,
    acquisition_channel TEXT NOT NULL,
    device_ram_gb       INTEGER NOT NULL,
    experiment_variant  TEXT NOT NULL
);
CREATE TABLE events (
    event_id   INTEGER PRIMARY KEY,
    user_id    TEXT NOT NULL REFERENCES users(user_id),
    event_ts   TEXT NOT NULL,
    session_id TEXT NOT NULL,
    vertical   TEXT NOT NULL,
    event_name TEXT NOT NULL
);
"""
# Covering indexes: per-user / per-session analytics in sql/ read only the index.
INDEXES = """
CREATE INDEX idx_events_user_name_ts ON events(user_id, event_name, event_ts);
CREATE INDEX idx_events_session_ts ON events(session_id, event_ts, user_id, event_name);
CREATE INDEX idx_events_ts ON events(event_ts);
CREATE INDEX idx_events_name ON events(event_name);
ANALYZE;
"""


def write_outputs(users: pd.DataFrame, events: pd.DataFrame, rng: np.random.Generator) -> None:
    DB_PATH.unlink(missing_ok=True)
    con = sqlite3.connect(DB_PATH)
    try:
        con.execute("PRAGMA journal_mode = OFF")
        con.execute("PRAGMA synchronous = OFF")
        con.executescript(SCHEMA)
        users.to_sql("users", con, if_exists="append", index=False)
        events.to_sql("events", con, if_exists="append", index=False, chunksize=200_000)
        con.executescript(INDEXES)
        con.commit()
    finally:
        con.close()

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    sample_ids = rng.choice(users.user_id.to_numpy(), size=SAMPLE_USERS, replace=False)
    users[users.user_id.isin(sample_ids)].to_csv(SAMPLES_DIR / "users_sample.csv", index=False)
    events[events.user_id.isin(sample_ids)].to_csv(SAMPLES_DIR / "events_sample.csv", index=False)


def generate() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    users_raw = generate_users(rng)
    sess, activated = simulate_sessions(rng, users_raw)
    C, v = compose_sessions(rng, users_raw, sess, activated)
    events = expand_events(rng, users_raw, sess, C, v)
    users = finalize_users(users_raw)
    print(f"Simulated {len(users):,} users, {events.session_id.nunique():,} sessions, "
          f"{len(events):,} events in {time.perf_counter() - t0:.1f}s")
    write_outputs(users, events, rng)
    print(f"Wrote {DB_PATH} and samples in {SAMPLES_DIR} ({time.perf_counter() - t0:.1f}s total)")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate(db_path: Path = DB_PATH) -> list[str]:
    con = sqlite3.connect(db_path)
    q = lambda sql: pd.read_sql_query(sql, con)  # noqa: E731
    scalar = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731
    failures: list[str] = []
    start_s, end_s = str(START).replace("T", " "), str(END).replace("T", " ")
    pd.set_option("display.width", 140)

    def check(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))
        if not ok:
            failures.append(label)

    print("\n=== 1. Row counts ===")
    n_users = scalar("SELECT COUNT(*) FROM users")
    n_events = scalar("SELECT COUNT(*) FROM events")
    n_sessions = scalar("SELECT COUNT(DISTINCT session_id) FROM events")
    check("users = 25,000", n_users == N_USERS, f"{n_users:,}")
    check("events in plausible range (1M-4M)", 1_000_000 <= n_events <= 4_000_000, f"{n_events:,}")
    print(f"  sessions: {n_sessions:,} | events/user: {n_events / n_users:.1f} | "
          f"events/session: {n_events / n_sessions:.1f}")
    for f in sorted(SAMPLES_DIR.glob("*.csv")):
        print(f"  sample {f.name}: {len(pd.read_csv(f)):,} rows")

    print("\n=== 2. Domains, NULLs, uniqueness ===")
    domains = {
        ("users", "tier"): TIERS, ("users", "language"): LANGUAGES,
        ("users", "acquisition_channel"): CHANNELS, ("users", "device_ram_gb"): RAM_LEVELS.tolist(),
        ("users", "experiment_variant"): VARIANTS,
        ("users", "district"): [d[0] for d in DISTRICTS],
        ("events", "vertical"): VERTICALS, ("events", "event_name"): EVENT_NAMES,
    }
    for (tbl, col), allowed in domains.items():
        found = {r[0] for r in con.execute(f"SELECT DISTINCT {col} FROM {tbl}")}
        check(f"{tbl}.{col} values == expected set", found == set(allowed), f"{len(found)} values")
    for tbl in ("users", "events"):
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({tbl})")]
        nulls = scalar(f"SELECT {' + '.join(f'SUM({c} IS NULL)' for c in cols)} FROM {tbl}")
        check(f"no NULLs in {tbl}", nulls == 0, f"{nulls}")
    check("user_id unique", scalar("SELECT COUNT(DISTINCT user_id) FROM users") == n_users)

    print("\n=== 3. Referential & temporal integrity ===")
    check("no orphan events", scalar(
        "SELECT COUNT(*) FROM events e LEFT JOIN users u USING(user_id) WHERE u.user_id IS NULL") == 0)
    check("event_ts >= signup_ts", scalar(
        "SELECT COUNT(*) FROM events e JOIN users u USING(user_id) WHERE e.event_ts < u.signup_ts") == 0)
    lo, hi = con.execute("SELECT MIN(event_ts), MAX(event_ts) FROM events").fetchone()
    check("events inside 60-day window", lo >= start_s and hi < end_s, f"{lo} .. {hi}")
    lo, hi = con.execute("SELECT MIN(signup_ts), MAX(signup_ts) FROM users").fetchone()
    check("signups inside 60-day window", lo >= start_s and hi < end_s, f"{lo} .. {hi}")
    check("every session starts with app_open", scalar("""
        SELECT COUNT(*) FROM (SELECT MIN(event_id) AS mid FROM events GROUP BY session_id) s
        JOIN events e ON e.event_id = s.mid WHERE e.event_name <> 'app_open'""") == 0)
    check("each session belongs to one user", scalar("""
        SELECT COUNT(*) FROM (SELECT session_id FROM events GROUP BY session_id
                              HAVING COUNT(DISTINCT user_id) > 1)""") == 0)
    check("every user has a signup-time app_open", scalar(
        "SELECT COUNT(DISTINCT user_id) FROM events WHERE event_name = 'app_open'") == n_users)
    fc = q("SELECT event_name, COUNT(*) AS n FROM events GROUP BY 1").set_index("event_name").n
    check("funnel monotone: click >= start >= submit",
          fc.job_click >= fc.job_apply_start >= fc.job_apply_submit,
          f"{fc.job_click:,} / {fc.job_apply_start:,} / {fc.job_apply_submit:,}")
    check("payment_success <= payment_initiate", fc.payment_success <= fc.payment_initiate)
    print("  event mix:\n" + (fc / fc.sum()).round(3).sort_values(ascending=False).to_string()
          .replace("\n", "\n    ").join(["    ", ""]))

    print("\n=== 4. Planted patterns ===")
    # User x day-since-signup activity, in exact 24h windows (integer seconds)
    ud = q("""
        SELECT e.user_id,
               (CAST(strftime('%s', e.event_ts) AS INTEGER)
                - CAST(strftime('%s', u.signup_ts) AS INTEGER)) / 86400 AS dsn,
               SUM(e.event_name = 'content_view') AS cv,
               SUM(e.event_name = 'job_apply_submit') AS sub
        FROM events e JOIN users u USING(user_id) GROUP BY 1, 2""")
    users = q("SELECT * FROM users")
    age_sec = (END - pd.to_datetime(users.signup_ts).to_numpy().astype("datetime64[s]")).astype(np.int64)
    for k in (1, 7, 30):
        users[f"d{k}"] = np.where(age_sec >= (k + 1) * DAY,
                                  users.user_id.isin(ud.loc[ud.dsn == k, "user_id"]), np.nan)
    d0 = ud[ud.dsn == 0]
    users["activated"] = users.user_id.isin(d0.loc[(d0["cv"] >= 2) | (d0["sub"] >= 1), "user_id"])

    funnel_sql = """
        SELECT u.{col} AS grp,
               SUM(e.event_name = 'job_click') AS clicks,
               SUM(e.event_name = 'job_apply_start') AS starts,
               SUM(e.event_name = 'job_apply_submit') AS submits
        FROM events e JOIN users u USING(user_id)
        WHERE e.event_name IN ('job_click', 'job_apply_start', 'job_apply_submit')
        GROUP BY 1"""

    def funnel(col: str) -> pd.DataFrame:
        f = q(funnel_sql.format(col=col)).set_index("grp")
        f["click_to_start"] = f.starts / f.clicks
        f["start_to_submit"] = f.submits / f.starts
        f["click_to_submit"] = f.submits / f.clicks
        return f

    # 4a. Channel quality
    print("\n[4a] Retention & job conversion by acquisition channel (mature cohorts only)")
    ret = users.groupby("acquisition_channel")[["d1", "d7", "d30", "activated"]].mean()
    ch_f = funnel("acquisition_channel")
    tbl = ret.join(ch_f[["click_to_submit"]]).round(3)
    tbl.insert(0, "users", users.acquisition_channel.value_counts())
    print(tbl.to_string().replace("\n", "\n    ").join(["    ", ""]))
    wa, pm = tbl.loc["WhatsApp_Referral"], tbl.loc["Paid_Meta"]
    check("WhatsApp D7 >= 1.3x Paid_Meta D7", wa.d7 >= 1.3 * pm.d7, f"{wa.d7:.3f} vs {pm.d7:.3f}")
    check("WhatsApp D30 >= 1.5x Paid_Meta D30", wa.d30 >= 1.5 * pm.d30, f"{wa.d30:.3f} vs {pm.d30:.3f}")
    check("WhatsApp click->submit > Paid_Meta", wa.click_to_submit > pm.click_to_submit * 1.15,
          f"{wa.click_to_submit:.3f} vs {pm.click_to_submit:.3f}")

    # 4b. Device RAM funnel leak
    print("\n[4b] Job funnel by device RAM")
    ram_f = funnel("device_ram_gb")
    print(ram_f.round(3).to_string().replace("\n", "\n    ").join(["    ", ""]))
    others = ram_f.drop(index=2).click_to_submit.min()
    check("2GB click->submit < 0.65x other RAM tiers", ram_f.loc[2, "click_to_submit"] < 0.65 * others,
          f"{ram_f.loc[2, 'click_to_submit']:.3f} vs min other {others:.3f}")

    # 4c. Week-5 district incident
    print(f"\n[4c] Weekly engagement per active user (Week 5 = study days {ANOMALY_DAYS[0]}-{ANOMALY_DAYS[1]})")
    wk = q(f"""
        SELECT u.district,
               (CAST(strftime('%s', e.event_ts) AS INTEGER)
                - CAST(strftime('%s', '{start_s}') AS INTEGER)) / {WEEK} + 1 AS week,
               COUNT(DISTINCT e.user_id) AS wau,
               SUM(e.event_name = 'app_open') AS opens,
               SUM(e.event_name = 'content_view') AS cv,
               SUM(e.event_name = 'job_apply_submit') AS sub
        FROM events e JOIN users u USING(user_id) GROUP BY 1, 2""")
    wk["is_target"] = np.where(wk.district == ANOMALY_DISTRICT, ANOMALY_DISTRICT, "Other 11 districts")
    g = wk.groupby(["is_target", "week"])[["wau", "opens", "cv", "sub"]].sum()
    rates = pd.DataFrame({"opens_per_wau": g.opens / g.wau, "cv_per_wau": g.cv / g.wau,
                          "submits_per_wau": g["sub"] / g.wau})
    print(rates.unstack(0).round(3).to_string().replace("\n", "\n    ").join(["    ", ""]))
    for metric in ("cv_per_wau", "submits_per_wau", "opens_per_wau"):
        for grp in (ANOMALY_DISTRICT, "Other 11 districts"):
            s = rates.loc[grp, metric]
            base = s.loc[[3, 4]].mean()
            r5, r6 = s.loc[5] / base, s.loc[6] / base
            if metric == "opens_per_wau":
                check(f"{grp}: app_open/WAU stable in Week 5", 0.85 <= r5 <= 1.15, f"W5/base={r5:.2f}")
            elif grp == ANOMALY_DISTRICT:
                check(f"{grp}: {metric} drops >50% in Week 5 and recovers in Week 6",
                      r5 < 0.5 and r6 > 0.8, f"W5/base={r5:.2f}, W6/base={r6:.2f}")
            else:
                check(f"{grp}: {metric} stable in Week 5", 0.8 <= r5 <= 1.25, f"W5/base={r5:.2f}")

    # 4d. A/B test
    print("\n[4d] Experiment: Day-1 activation & guardrails")
    ab = users.groupby("experiment_variant").agg(
        users=("user_id", "size"), activated=("activated", "sum"), d1=("d1", "mean"))
    ab["activation_rate"] = ab.activated / ab.users
    sess = q("""
        SELECT u.experiment_variant AS v, AVG(s.n = 1) AS bounce_rate
        FROM (SELECT session_id, MIN(user_id) AS user_id, COUNT(*) AS n FROM events GROUP BY session_id) s
        JOIN users u USING(user_id) GROUP BY 1""").set_index("v")
    var_f = funnel("experiment_variant")
    ab["bounce_rate"] = sess.bounce_rate
    ab["apply_abandon_rate"] = 1 - var_f.start_to_submit
    print(ab.round(4).to_string().replace("\n", "\n    ").join(["    ", ""]))
    c, t = ab.loc["control"], ab.loc["treatment_vernacular_onboarding"]
    lift = t.activation_rate / c.activation_rate - 1
    pool = (c.activated + t.activated) / (c.users + t.users)
    se = math.sqrt(pool * (1 - pool) * (1 / c.users + 1 / t.users))
    z = (t.activation_rate - c.activation_rate) / se
    p_value = math.erfc(abs(z) / math.sqrt(2))
    print(f"    relative lift = {lift:+.1%} | abs = {t.activation_rate - c.activation_rate:+.4f} "
          f"| z = {z:.2f} | p = {p_value:.2e}")
    check("activation lift between +10% and +18%", 0.10 <= lift <= 0.18, f"{lift:+.1%}")
    check("lift statistically significant (p < 0.01)", p_value < 0.01, f"p={p_value:.1e}")
    for gname in ("bounce_rate", "apply_abandon_rate", "d1"):
        diff = t[gname] - c[gname]
        check(f"guardrail {gname} flat (|diff| < 1.5pp)", abs(diff) < 0.015, f"{diff * 100:+.2f}pp")

    con.close()
    print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED: {failures}"))
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--validate-only", action="store_true", help="skip generation, only run checks")
    args = parser.parse_args()
    if not args.validate_only:
        generate()
    sys.exit(1 if validate() else 0)


if __name__ == "__main__":
    main()
