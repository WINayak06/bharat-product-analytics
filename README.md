# Bharat Product Analytics

**End-to-end product analytics for a vernacular super-app serving Tier-2/Tier-3 India.** It covers funnel diagnostics, cohort retention, incident root-cause analysis and an A/B test readout. The work runs on 1,046,615 events from 25,000 users, using SQL plus Python statistics.

`Python` · `SQLite` · `SQL (CTEs, window functions)` · `pandas` · `NumPy` · `SciPy` · `matplotlib`

The app has four verticals: hyperlocal **Local News**, **Lokal Jobs**, **Matrimony** and **Astro**. Its users are first-time internet users on low-cost Android phones. The project answers four questions a product analyst would get in their first month:

| Question | Answer |
|---|---|
| Where does the job-application funnel leak? | **2GB phones:** 18.0% of job clicks become submitted applications, vs 40.8% on 3/4/6GB. 62.7% of application starts are abandoned. |
| Which acquisition channel brings users who stay? | **WhatsApp referrals:** D30 retention 18.9% vs 9.2% for Paid_Meta, 2.1x higher, and in all 8 weekly cohorts. |
| Why did engagement dip mid-period? | **A one-week, one-district incident.** In Warangal, content views fell to 31% of baseline while app opens stayed at 100%. |
| Should we ship vernacular onboarding? | **Yes.** Day-1 activation rose +13.6% (36.34% → 41.29%, p = 9.39e-16), with all 3 guardrails passing. |

> All data is synthetic. It comes from a seeded generator (`data/generate_data.py`), so every run rebuilds the same dataset exactly. The behaviour patterns were planted on purpose, and the generator checks after each build that they appear in the data.

---

## Dataset and scale

- **25,000 users**, **228,634 sessions** and **1,046,615 events**, from **2026-08-03 to 2026-10-01** (60 days, IST).
- **12 districts** (6 Tier-2, 6 Tier-3) across **4 regional languages**: Hindi, Telugu, Kannada and Marathi.
- **4 acquisition channels**: WhatsApp_Referral, Organic_PlayStore, Paid_Meta and QR_Offline. **4 RAM tiers**: 2, 3, 4 and 6GB.
- **Reproducible:** a fixed seed rebuilds the same database in about 10 seconds. A built-in validation suite then checks row counts, value sets, links between tables, timestamp order and every planted pattern.
- **Fast:** covering indexes on `events(user_id, event_name, event_ts)` and `events(session_id, event_ts, user_id, event_name)` let per-user and per-session queries read the index alone. Per-user aggregation dropped from 2.25s to 0.15s, and user-day retention scans from 3.80s to 0.42s.

| Language | Districts |
|---|---|
| Hindi | Gorakhpur (T2), Sitapur (T3), Bahraich (T3) |
| Telugu | Warangal (T2), Guntur (T2), Karimnagar (T3) |
| Kannada | Hubballi-Dharwad (T2), Raichur (T3), Kalaburagi (T3) |
| Marathi | Nashik (T2), Kolhapur (T2), Latur (T3) |

---

## Key findings

### 1. Low-RAM phones lose job applicants mid-form

![Job funnel conversion by acquisition channel and device RAM](assets/funnel_dropoff_by_segment.png)

- Of 25,000 users, 66.5% clicked a job and 47.0% submitted an application. Across all job events, click → start converts at 54.6% and start → submit at 64.8%.
- **2GB devices:** 18.0% of job clicks end in a submission, vs **40.8%** on 3/4/6GB combined (39.5–43.7% by tier).
- The leak is **mid-application**, not at the click. **62.7%** of application starts on 2GB phones are abandoned, vs **27.9%** elsewhere. **35.2%** of 2GB job sessions end mid-application, vs **15.1%** on other devices.
- **WhatsApp_Referral beats Paid_Meta:** 39.3% vs 29.5% click → submit, and 28% vs 46% abandonment. Both start applications at the same rate (about 55%); the gap is in finishing them.

### 2. Referred users retain about 2x better

![Retention curves by channel and D7 retention heatmap by weekly cohort](assets/cohort_retention_heatmap.png)

| WhatsApp_Referral vs Paid_Meta | WhatsApp | Paid_Meta |
|---|---|---|
| D1 retention | **46.1%** | 31.6% |
| D7 retention | **28.9%** | 16.0% |
| D30 retention | **18.9%** | 9.2% |
| Median gap between sessions | **24.1h** | 29.2h |
| Best streak of consecutive active days (average) | **2.69 days** | 1.98 days |

- The gap holds in **every one of the 8 weekly signup cohorts**: WhatsApp D7 ranges from 27.4% to 30.4%, Paid_Meta from 13.3% to 17.5%.
- **Stickiness (DAU/MAU)** averages **22.6%** over the 31 days with a full 30-day window, and settles at **21.6%** over the last 14 days. The earlier days run higher because the monthly active base is still growing.

### 3. Root cause: a Warangal-only content outage in Week 5

![DAU/MAU trend and Warangal Week-5 dip vs the other 11 districts](assets/dau_mau_and_rca_spike.png)

- A daily scan compares each district with the other 11 on the same day. It flags **7 of 720 district-days, all in Warangal, from 2026-08-31 to 2026-09-06.**
- Against the Week 3–4 baseline, **content views fell to 31%** and **job submits to 24%**, while **app opens held at 100%**. Week 6 recovered to **94% / 111%**.
- **The other 11 districts stayed between 93% and 111%**, and platform-wide DAU/MAU barely moved.
- **Diagnosis:** users kept opening the app, but content and applications failed. That points to a content-serving or release bug local to Warangal, not a drop in demand or acquisition. It also shows a monitoring gap: a top-line dashboard would have missed it, while a per-district alert relative to peer districts catches it on day 1.

### 4. A/B test: ship vernacular onboarding

![Day-1 activation by arm and forest plot of all metrics with 95% CIs](assets/ab_test_lift_ci.png)

- **Assignment is clean:** 12,522 control vs 12,478 treatment, SRM χ² = 0.077, p = 0.781. Channel, RAM and tier mix are balanced across arms.
- **Primary metric:** Day-1 activation rose from **36.34% to 41.29%**. That is **+4.95pp**, a **+13.6% relative lift**, 95% CI **[+3.75, +6.16]pp**, z = 8.03, p = 9.39e-16.
- **Secondary metrics:** no significant change in D7 retention (+0.38pp, p = 0.51), users who applied (+0.57pp, p = 0.37) or job click → submit (−0.08pp, p = 0.84).
- **Guardrails:** each must rule out harm larger than 1.5pp with its 95% CI.

  | Guardrail | Treatment − control | 95% CI | Result |
  |---|---|---|---|
  | `app_open_only_session_rate` (crash/bounce proxy) | −0.18pp | [−0.46, +0.10] | ✅ PASS |
  | `job_apply_abandon_rate` | −0.03pp | [−1.11, +1.04] | ✅ PASS |
  | `d1_retention` | −0.13pp | [−1.36, +1.11] | ✅ PASS |

- **Repeated rows from the same user.** Sessions, clicks and application starts are not independent: one user contributes many of each. For those metrics the CIs use **user-clustered delta-method standard errors**. Naive binomial errors would be 11–19% too narrow (design effects of 1.24–1.41).
- **Language results need care.** By language, lifts range from Telugu at +4.2% to Marathi at +21.7%. Marathi's gap from the other languages does not survive correction for testing 4 languages (p = 0.021, adjusted 0.086), so treat it as noise. Telugu's shortfall does survive (z = −2.94, adjusted p = 0.013).
  - **The incident explains little of it.** Warangal users who signed up during the incident activated at about 10% in both arms, but excluding those 308 users moves Telugu only from +4.2% to +4.8% relative.
  - **It is still a chance result.** The generator applies one uniform treatment effect, so this is a false positive: with 12 segment comparisons, one can clear a significance bar by chance. The right move is a confirmation test on Telugu, not a Telugu-specific rollout decision.

---

## Recommendations

1. **Build a lightweight, resumable job application for 2GB phones.** For example: save drafts on every step, use fewer screens, and upload documents later. 2GB users started 8,919 applications and finished only 3,330 (37.3% vs 72.1% on other devices). Closing half that gap would add about 1,550 submitted applications per 60 days, +5.6% of all 27,648. Track `job_apply_abandon_rate` on 2GB as the success metric.
2. **Shift acquisition budget from Paid_Meta toward a WhatsApp referral program.** Referred users retain 2.1x better at D30 (18.9% vs 9.2%) and finish more applications (39.3% vs 29.5% click → submit). Next step: join with cost per acquisition (not in this dataset) to compare D30-retained users per rupee, then test referral rewards.
3. **Roll vernacular onboarding out to 100%, but keep a 5–10% holdout.** The +4.95pp Day-1 activation gain is robust and all guardrails pass, but D7 (+0.38pp) and application rate (+0.57pp) are flat so far. The holdout measures whether the extra activation turns into retention. Run a confirmation test on Telugu before any language-specific changes.

---

## SQL architecture

All analysis is SQL-first. `sql/run_sql.py` splits each `.sql` file into labelled statements (`-- [3.9] …`) and runs them by label, so the notebook executes exactly the SQL in the repo, with no copied queries. The suite has 21 queries and runs with zero errors in about 14 seconds.

| File | What it answers | Techniques |
|---|---|---|
| `01_funnel_analysis.sql` | Ordered user funnel, job funnel, segment and head-to-head contrasts | CTEs, conditional aggregation (`COUNT(*) FILTER`), `FIRST_VALUE`/`LAG` step conversion, `UNION ALL` segment unpivot |
| `02_cohort_retention.sql` | D1/D7/D30 by channel, tier and weekly cohort; D1–D30 retention curve | Exact 24h windows with integer epoch math, `NULL` for users whose window hadn't closed (no right-censoring bias), recursive day series |
| `03_stickiness_and_rca.sql` | DAU, rolling 30-day MAU, session gaps, streaks, district RCA | `LEAD` interval trick for rolling MAU (linear time, matches a brute-force count on all 60 days), `LAG` session gaps, `ROW_NUMBER()` gap-and-island streaks, peer-normalized anomaly scan with `WINDOW` |
| `04_ab_test_metrics.sql` | SRM check, A/B scorecard, segment-level lifts | One metric table feeding a single stats block (pooled z, unpooled CI), non-inferiority verdicts |

`notebooks/analysis.py` runs those queries, computes the experiment statistics in SciPy and saves the four 300-DPI charts. The statistics are an SRM chi-square test, two-proportion z-tests and delta-method clustered SEs. The notebook also checks that its A/B numbers match the SQL scorecard for all 7 metrics in both arms.

---

## Reproduce

```bash
pip install pandas numpy scipy matplotlib pillow
python data/generate_data.py     # ~10s: builds data/bharat_app.db + data/samples/*.csv, runs validation
python sql/run_sql.py            # ~14s: runs all 21 labelled queries, prints results
python notebooks/analysis.py     # ~18s: stats, key findings, writes assets/*.png
```

The notebook is in Jupytext percent format, so it also runs cell by cell in VS Code or Jupyter (`jupytext --to notebook notebooks/analysis.py`). Requires SQLite 3.38+ with math functions (`sqrt`). Python's official Windows and macOS builds include it; on Linux, check `python -c "import sqlite3; sqlite3.connect(':memory:').execute('select sqrt(4)')"`.

## Project structure

```
bharat-product-analytics/
├── data/
│   ├── generate_data.py        # seeded generator + validation suite
│   ├── bharat_app.db           # SQLite DB (generated, git-ignored)
│   └── samples/                # users_sample.csv, events_sample.csv
├── sql/
│   ├── run_sql.py              # labelled-query runner (CLI + library)
│   ├── 01_funnel_analysis.sql
│   ├── 02_cohort_retention.sql
│   ├── 03_stickiness_and_rca.sql
│   └── 04_ab_test_metrics.sql
├── notebooks/
│   └── analysis.py             # stats, findings, charts
├── assets/                     # 4 charts, 300 DPI
└── README.md
```

---

## Schema

**`users`**: `user_id` (PK), `signup_ts`, `district`, `tier` (`Tier-2`/`Tier-3`), `language`, `acquisition_channel`, `device_ram_gb` (2/3/4/6), `experiment_variant` (`control` / `treatment_vernacular_onboarding`)

**`events`**: `event_id` (PK, chronological), `user_id` (FK), `event_ts`, `session_id` (each session starts with `app_open`), `vertical` (`Local_News`, `Lokal_Jobs`, `Matrimony`, `Astro`), `event_name` (`app_open`, `feed_scroll`, `content_view`, `job_click`, `job_apply_start`, `job_apply_submit`, `whatsapp_share`, `payment_initiate`, `payment_success`)

Timestamps are TEXT (`YYYY-MM-DD HH:MM:SS`, IST).

## Metric definitions

| Metric | Definition |
|---|---|
| Day-1 activation | Within 24h of signup: `content_view` ≥ 2 **or** `job_apply_submit` ≥ 1 |
| Dn retention | Any event in `[signup + n·24h, signup + (n+1)·24h)`. Only users whose window closed before the study ended are counted. |
| DAU/MAU | Daily active users ÷ users active in the trailing 30 days (reported only once the 30-day window is full) |
| Job funnel | `job_click` → `job_apply_start` → `job_apply_submit` (event counts) |
| Application abandonment | 1 − `job_apply_submit` / `job_apply_start` |
| App-open-only session rate | Share of sessions with no event other than `app_open` (crash/bounce proxy) |
| District index | District metric per active user ÷ its Week 3–4 average × 100 |

## Limitations

- The data is synthetic. Effect sizes show the methods, not real market behaviour, and there is no cost data, so channel recommendations stop short of ROI.
- Event-level funnel rates weight heavy users more. The clustered SEs fix the inference but not the weighting.
- D30 retention relies on the 29 daily signup cohorts old enough to have a closed D30 window. Later cohorts count toward D1/D7 only.
