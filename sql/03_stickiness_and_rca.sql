-- =============================================================================
-- 03_stickiness_and_rca.sql
-- Stickiness (DAU / rolling-30d MAU), behavioural window-function analyses,
-- and the district-level root-cause view of the Week-5 engagement drop.
--
-- Engine : SQLite >= 3.38 (unixepoch(), WINDOW clause, scalar MIN(a, b));
--          in PostgreSQL use EXTRACT(EPOCH FROM ts) and LEAST(a, b).
--
-- Definitions
--   day_idx / study day : 0-based day since 2026-08-03 00:00 (study start).
--   study_week          : day_idx / 7 + 1  (Week 5 = 2026-08-31 .. 2026-09-06).
--   active user         : any event in the period (day, week, 30-day window).
--   per active user     : event count / distinct active users in the same cell.
-- =============================================================================


-- [3.1] Daily DAU, rolling 30-day MAU and DAU/MAU stickiness
WITH RECURSIVE calendar(day_idx) AS (
    SELECT 0
    UNION ALL
    SELECT day_idx + 1 FROM calendar WHERE day_idx < 59
),
params AS (
    SELECT unixepoch('2026-08-03 00:00:00') AS study_start
),
user_dates AS MATERIALIZED (
    SELECT DISTINCT
        e.user_id,
        (unixepoch(e.event_ts) - p.study_start) / 86400 AS day_idx
    FROM events AS e
    CROSS JOIN params AS p
),
dau AS (
    SELECT day_idx, COUNT(*) AS dau
    FROM user_dates
    GROUP BY day_idx
),
-- A user active on day d stays in the rolling 30-day window through d + 29.
-- With LEAD() giving their next active day, each active day "covers"
-- [d, MIN(next_active_day, d + 30)). Those intervals never overlap for a user,
-- so MAU(d) = running sum of +1 at each interval start and -1 at each end.
-- This is linear time, instead of a 30x self-join with COUNT(DISTINCT).
coverage AS MATERIALIZED (
    SELECT
        user_id,
        day_idx AS cover_start,
        MIN(COALESCE(LEAD(day_idx) OVER (PARTITION BY user_id ORDER BY day_idx), day_idx + 30),
            day_idx + 30) AS cover_end
    FROM user_dates
),
deltas AS (
    SELECT day_idx, SUM(delta) AS delta
    FROM (
        SELECT cover_start AS day_idx,  1 AS delta FROM coverage
        UNION ALL
        SELECT cover_end,              -1          FROM coverage
    ) AS d
    GROUP BY day_idx
),
mau AS (
    SELECT
        c.day_idx,
        SUM(COALESCE(d.delta, 0)) OVER (ORDER BY c.day_idx ROWS UNBOUNDED PRECEDING) AS mau_30d
    FROM calendar AS c
    LEFT JOIN deltas AS d USING (day_idx)
)
SELECT
    date('2026-08-03', '+' || c.day_idx || ' days')     AS activity_date,
    c.day_idx / 7 + 1                                   AS study_week,
    dau.dau,
    mau.mau_30d,
    ROUND(100.0 * dau.dau / mau.mau_30d, 1)             AS dau_mau_pct,
    CASE WHEN c.day_idx >= 29 THEN 1 ELSE 0 END         AS full_30d_window
FROM calendar AS c
JOIN dau USING (day_idx)
JOIN mau USING (day_idx)
ORDER BY c.day_idx;


-- [3.2] Session gaps with LAG(): time between consecutive sessions, by channel
WITH sessions AS (
    SELECT
        session_id,
        MIN(user_id)  AS user_id,
        MIN(event_ts) AS session_start
    FROM events
    GROUP BY session_id                       -- idx_events_session_ts (covering)
),
session_gaps AS (
    SELECT
        u.acquisition_channel,
        (unixepoch(s.session_start)
         - unixepoch(LAG(s.session_start) OVER (PARTITION BY s.user_id ORDER BY s.session_start))
        ) / 3600.0 AS gap_hours
    FROM sessions AS s
    JOIN users AS u USING (user_id)
),
ranked AS (
    SELECT
        acquisition_channel,
        gap_hours,
        ROW_NUMBER() OVER (PARTITION BY acquisition_channel ORDER BY gap_hours) AS rn,
        COUNT(*)     OVER (PARTITION BY acquisition_channel)                    AS n
    FROM session_gaps
    WHERE gap_hours IS NOT NULL               -- first session of each user has no gap
)
SELECT
    acquisition_channel,
    MAX(n)                                                                     AS repeat_sessions,
    ROUND(AVG(CASE WHEN rn IN ((n + 1) / 2, (n + 2) / 2) THEN gap_hours END), 1) AS median_gap_hours,
    ROUND(AVG(gap_hours), 1)                                                   AS mean_gap_hours,
    ROUND(100.0 * COUNT(*) FILTER (WHERE gap_hours <   24) / COUNT(*), 1)      AS pct_within_1d,
    ROUND(100.0 * COUNT(*) FILTER (WHERE gap_hours >=  24 AND gap_hours <  72) / COUNT(*), 1) AS pct_1_to_3d,
    ROUND(100.0 * COUNT(*) FILTER (WHERE gap_hours >=  72 AND gap_hours < 168) / COUNT(*), 1) AS pct_3_to_7d,
    ROUND(100.0 * COUNT(*) FILTER (WHERE gap_hours >= 168) / COUNT(*), 1)      AS pct_over_7d
FROM ranked
GROUP BY acquisition_channel
ORDER BY median_gap_hours;


-- [3.3] Time-to-first-action from signup, by channel
WITH first_actions AS (
    SELECT
        e.user_id,
        MIN(e.event_ts) FILTER (WHERE e.event_name = 'content_view')     AS first_content_view_ts,
        MIN(e.event_ts) FILTER (WHERE e.event_name = 'job_apply_submit') AS first_apply_submit_ts
    FROM events AS e
    WHERE e.event_name IN ('content_view', 'job_apply_submit')
    GROUP BY e.user_id
),
user_ttfa AS (
    SELECT
        u.acquisition_channel,
        (unixepoch(f.first_content_view_ts) - unixepoch(u.signup_ts)) / 3600.0  AS hours_to_first_view,
        (unixepoch(f.first_apply_submit_ts) - unixepoch(u.signup_ts)) / 86400.0 AS days_to_first_apply
    FROM users AS u
    LEFT JOIN first_actions AS f USING (user_id)
)
SELECT
    acquisition_channel,
    COUNT(*)                                                                         AS users,
    ROUND(100.0 * COUNT(*) FILTER (WHERE hours_to_first_view < 24) / COUNT(*), 1)    AS pct_view_within_24h,
    ROUND(AVG(hours_to_first_view), 1)                                               AS avg_hours_to_first_view,
    ROUND(100.0 * COUNT(days_to_first_apply) / COUNT(*), 1)                          AS pct_ever_applied,
    ROUND(100.0 * COUNT(*) FILTER (WHERE days_to_first_apply < 7) / COUNT(*), 1)     AS pct_applied_within_7d,
    ROUND(AVG(days_to_first_apply), 1)                                               AS avg_days_to_first_apply
FROM user_ttfa
GROUP BY acquisition_channel
ORDER BY pct_ever_applied DESC;


-- [3.4] LEAD(): where job sessions exit the funnel (last job step per session), by RAM
WITH job_steps AS (
    SELECT
        e.session_id,
        e.user_id,
        e.event_name,
        LEAD(e.event_name) OVER (PARTITION BY e.session_id ORDER BY e.event_ts, e.event_id) AS next_job_step
    FROM events AS e
    WHERE e.event_name IN ('job_click', 'job_apply_start', 'job_apply_submit')
),
session_exit AS (                             -- last job-funnel event in each session
    SELECT session_id, user_id, event_name AS exit_step
    FROM job_steps
    WHERE next_job_step IS NULL
)
SELECT
    CASE WHEN u.device_ram_gb = 2 THEN '2GB' ELSE '3/4/6GB' END                               AS ram_bucket,
    COUNT(*)                                                                                  AS job_sessions,
    ROUND(100.0 * COUNT(*) FILTER (WHERE x.exit_step = 'job_click')        / COUNT(*), 1)     AS pct_exit_after_click,
    ROUND(100.0 * COUNT(*) FILTER (WHERE x.exit_step = 'job_apply_start')  / COUNT(*), 1)     AS pct_exit_mid_application,
    ROUND(100.0 * COUNT(*) FILTER (WHERE x.exit_step = 'job_apply_submit') / COUNT(*), 1)     AS pct_exit_after_submit
FROM session_exit AS x
JOIN users AS u USING (user_id)
GROUP BY ram_bucket
ORDER BY ram_bucket;


-- [3.5] Gap-and-island: longest consecutive active-day streak per user, by channel
WITH params AS (
    SELECT unixepoch('2026-08-03 00:00:00') AS study_start
),
user_dates AS (
    SELECT DISTINCT
        e.user_id,
        (unixepoch(e.event_ts) - p.study_start) / 86400 AS day_idx
    FROM events AS e
    CROSS JOIN params AS p
),
islands AS (                                  -- consecutive days share (day_idx - row_number)
    SELECT
        user_id,
        day_idx,
        day_idx - ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY day_idx) AS island_key
    FROM user_dates
),
streaks AS (
    SELECT user_id, island_key, COUNT(*) AS streak_days
    FROM islands
    GROUP BY user_id, island_key
),
user_best AS (
    SELECT user_id, MAX(streak_days) AS best_streak, COUNT(*) AS n_streaks
    FROM streaks
    GROUP BY user_id
)
SELECT
    u.acquisition_channel,
    COUNT(*)                                                                    AS users,
    ROUND(AVG(b.best_streak), 2)                                                AS avg_best_streak_days,
    ROUND(100.0 * COUNT(*) FILTER (WHERE b.best_streak >= 2) / COUNT(*), 1)     AS pct_streak_2plus,
    ROUND(100.0 * COUNT(*) FILTER (WHERE b.best_streak >= 3) / COUNT(*), 1)     AS pct_streak_3plus,
    ROUND(100.0 * COUNT(*) FILTER (WHERE b.best_streak >= 7) / COUNT(*), 1)     AS pct_streak_7plus,
    MAX(b.best_streak)                                                          AS max_streak_days
FROM user_best AS b
JOIN users AS u USING (user_id)
GROUP BY u.acquisition_channel
ORDER BY avg_best_streak_days DESC;


-- [3.6] District x day engagement per active user (long format, all 12 districts)
WITH params AS (
    SELECT unixepoch('2026-08-03 00:00:00') AS study_start
),
district_daily AS (
    SELECT
        u.district,
        (unixepoch(e.event_ts) - p.study_start) / 86400               AS day_idx,
        COUNT(DISTINCT e.user_id)                                     AS active_users,
        COUNT(*) FILTER (WHERE e.event_name = 'app_open')             AS app_opens,
        COUNT(*) FILTER (WHERE e.event_name = 'content_view')         AS content_views,
        COUNT(*) FILTER (WHERE e.event_name = 'job_apply_submit')     AS apply_submits
    FROM events AS e
    JOIN users AS u USING (user_id)
    CROSS JOIN params AS p
    GROUP BY u.district, day_idx
)
SELECT
    date('2026-08-03', '+' || day_idx || ' days')        AS activity_date,
    day_idx / 7 + 1                                      AS study_week,
    district,
    active_users,
    ROUND(1.0 * app_opens     / active_users, 3)         AS app_open_per_active,
    ROUND(1.0 * content_views / active_users, 3)         AS content_view_per_active,
    ROUND(1.0 * apply_submits / active_users, 3)         AS apply_submit_per_active
FROM district_daily
ORDER BY day_idx, district;


-- [3.7] Daily anomaly scan: each district vs the other 11 on the same day (flags only)
WITH params AS (
    SELECT unixepoch('2026-08-03 00:00:00') AS study_start
),
district_daily AS (
    SELECT
        u.district,
        (unixepoch(e.event_ts) - p.study_start) / 86400               AS day_idx,
        COUNT(DISTINCT e.user_id)                                     AS active_users,
        COUNT(*) FILTER (WHERE e.event_name = 'app_open')             AS app_opens,
        COUNT(*) FILTER (WHERE e.event_name = 'content_view')         AS content_views,
        COUNT(*) FILTER (WHERE e.event_name = 'job_apply_submit')     AS apply_submits
    FROM events AS e
    JOIN users AS u USING (user_id)
    CROSS JOIN params AS p
    GROUP BY u.district, day_idx
),
vs_peers AS (
    SELECT
        district,
        day_idx,
        active_users,
        (1.0 * app_opens / active_users)
          / ((SUM(app_opens) OVER w - app_opens) * 1.0 / (SUM(active_users) OVER w - active_users))
            AS app_open_index,
        (1.0 * content_views / active_users)
          / ((SUM(content_views) OVER w - content_views) * 1.0 / (SUM(active_users) OVER w - active_users))
            AS content_view_index,
        (1.0 * apply_submits / active_users)
          / ((SUM(apply_submits) OVER w - apply_submits) * 1.0 / (SUM(active_users) OVER w - active_users))
            AS apply_submit_index
    FROM district_daily
    WINDOW w AS (PARTITION BY day_idx)
)
SELECT
    date('2026-08-03', '+' || day_idx || ' days')   AS activity_date,
    day_idx / 7 + 1                                 AS study_week,
    district,
    active_users,
    ROUND(app_open_index, 2)                        AS app_open_vs_peers,
    ROUND(content_view_index, 2)                    AS content_view_vs_peers,
    ROUND(apply_submit_index, 2)                    AS apply_submit_vs_peers
FROM vs_peers
WHERE content_view_index < 0.60                     -- engagement < 60% of peer districts
  AND active_users >= 100                           -- ignore tiny launch-day samples
ORDER BY day_idx, district;


-- [3.8] District x week engagement per active user, indexed to the Week 3-4 baseline
WITH params AS (
    SELECT unixepoch('2026-08-03 00:00:00') AS study_start
),
district_weekly AS (
    SELECT
        u.district,
        (unixepoch(e.event_ts) - p.study_start) / (7 * 86400) + 1     AS study_week,
        COUNT(DISTINCT e.user_id)                                     AS active_users,
        COUNT(*) FILTER (WHERE e.event_name = 'app_open')             AS app_opens,
        COUNT(*) FILTER (WHERE e.event_name = 'content_view')         AS content_views,
        COUNT(*) FILTER (WHERE e.event_name = 'job_apply_submit')     AS apply_submits
    FROM events AS e
    JOIN users AS u USING (user_id)
    CROSS JOIN params AS p
    GROUP BY u.district, study_week
),
rates AS (
    SELECT
        district,
        study_week,
        active_users,
        1.0 * app_opens     / active_users AS app_open_per_active,
        1.0 * content_views / active_users AS content_view_per_active,
        1.0 * apply_submits / active_users AS apply_submit_per_active
    FROM district_weekly
),
baseline AS (
    SELECT
        district,
        AVG(app_open_per_active)     AS base_open,
        AVG(content_view_per_active) AS base_view,
        AVG(apply_submit_per_active) AS base_submit
    FROM rates
    WHERE study_week IN (3, 4)
    GROUP BY district
)
SELECT
    r.district,
    r.study_week,
    r.active_users,
    ROUND(r.app_open_per_active, 3)                              AS app_open_per_active,
    ROUND(r.content_view_per_active, 3)                          AS content_view_per_active,
    ROUND(r.apply_submit_per_active, 3)                          AS apply_submit_per_active,
    ROUND(100.0 * r.app_open_per_active     / b.base_open, 0)    AS app_open_idx,
    ROUND(100.0 * r.content_view_per_active / b.base_view, 0)    AS content_view_idx,
    ROUND(100.0 * r.apply_submit_per_active / b.base_submit, 0)  AS apply_submit_idx
FROM rates AS r
JOIN baseline AS b USING (district)
ORDER BY r.district, r.study_week;


-- [3.9] Week-5 RCA pivot: 12 districts, weeks 3-7, sorted by Week-5 content index
WITH params AS (
    SELECT unixepoch('2026-08-03 00:00:00') AS study_start
),
district_weekly AS (
    SELECT
        u.district,
        (unixepoch(e.event_ts) - p.study_start) / (7 * 86400) + 1     AS study_week,
        COUNT(DISTINCT e.user_id)                                     AS active_users,
        COUNT(*) FILTER (WHERE e.event_name = 'app_open')             AS app_opens,
        COUNT(*) FILTER (WHERE e.event_name = 'content_view')         AS content_views,
        COUNT(*) FILTER (WHERE e.event_name = 'job_apply_submit')     AS apply_submits
    FROM events AS e
    JOIN users AS u USING (user_id)
    CROSS JOIN params AS p
    GROUP BY u.district, study_week
),
rates AS (
    SELECT
        district,
        study_week,
        1.0 * app_opens     / active_users AS opens,
        1.0 * content_views / active_users AS views,
        1.0 * apply_submits / active_users AS submits
    FROM district_weekly
    WHERE study_week BETWEEN 3 AND 7
),
pivot AS (
    SELECT
        district,
        AVG(opens)   FILTER (WHERE study_week IN (3, 4)) AS opens_base,
        AVG(opens)   FILTER (WHERE study_week = 5)       AS opens_w5,
        AVG(views)   FILTER (WHERE study_week IN (3, 4)) AS views_base,
        AVG(views)   FILTER (WHERE study_week = 3)       AS views_w3,
        AVG(views)   FILTER (WHERE study_week = 4)       AS views_w4,
        AVG(views)   FILTER (WHERE study_week = 5)       AS views_w5,
        AVG(views)   FILTER (WHERE study_week = 6)       AS views_w6,
        AVG(views)   FILTER (WHERE study_week = 7)       AS views_w7,
        AVG(submits) FILTER (WHERE study_week IN (3, 4)) AS submits_base,
        AVG(submits) FILTER (WHERE study_week = 5)       AS submits_w5,
        AVG(submits) FILTER (WHERE study_week = 6)       AS submits_w6
    FROM rates
    GROUP BY district
)
SELECT
    district,
    ROUND(views_w3, 2)                              AS cv_pau_w3,
    ROUND(views_w4, 2)                              AS cv_pau_w4,
    ROUND(views_w5, 2)                              AS cv_pau_w5,
    ROUND(views_w6, 2)                              AS cv_pau_w6,
    ROUND(views_w7, 2)                              AS cv_pau_w7,
    ROUND(100.0 * views_w5   / views_base, 0)       AS cv_w5_idx,
    ROUND(100.0 * views_w6   / views_base, 0)       AS cv_w6_idx,
    ROUND(submits_w5, 3)                            AS submit_pau_w5,
    ROUND(100.0 * submits_w5 / submits_base, 0)     AS submit_w5_idx,
    ROUND(100.0 * submits_w6 / submits_base, 0)     AS submit_w6_idx,
    ROUND(100.0 * opens_w5   / opens_base, 0)       AS app_open_w5_idx
FROM pivot
ORDER BY cv_w5_idx;
