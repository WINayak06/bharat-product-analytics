-- =============================================================================
-- 02_cohort_retention.sql
-- Day-1 / Day-7 / Day-30 retention by acquisition channel, tier and signup
-- cohort, plus a D1..D30 retention curve per channel.
--
-- Engine : SQLite >= 3.38 (unixepoch()); in PostgreSQL use EXTRACT(EPOCH FROM ts).
--
-- Definitions
--   day_n         : whole 24h windows since signup_ts,
--                   (event_epoch - signup_epoch) / 86400 (integer division).
--   Dn retained   : any event with day_n = n, i.e. in [signup + n*24h, signup + (n+1)*24h).
--   Dn eligible   : the Dn window closed before the study ended (2026-10-02 00:00),
--                   i.e. study_end - signup >= (n+1) * 24h. Users who aren't eligible are
--                   NULL and excluded from the rate (no right-censoring bias).
-- =============================================================================


-- [2.1] D1 / D7 / D30 retention by acquisition channel
WITH params AS (
    SELECT unixepoch('2026-10-02 00:00:00') AS study_end
),
user_days AS MATERIALIZED (
    SELECT DISTINCT
        e.user_id,
        (unixepoch(e.event_ts) - unixepoch(u.signup_ts)) / 86400 AS day_n
    FROM events AS e
    JOIN users  AS u USING (user_id)
),
user_retention AS (
    SELECT
        u.user_id,
        u.acquisition_channel,
        CASE WHEN p.study_end - unixepoch(u.signup_ts) >=  2 * 86400
             THEN MAX(CASE WHEN d.day_n =  1 THEN 1 ELSE 0 END) END AS d1,
        CASE WHEN p.study_end - unixepoch(u.signup_ts) >=  8 * 86400
             THEN MAX(CASE WHEN d.day_n =  7 THEN 1 ELSE 0 END) END AS d7,
        CASE WHEN p.study_end - unixepoch(u.signup_ts) >= 31 * 86400
             THEN MAX(CASE WHEN d.day_n = 30 THEN 1 ELSE 0 END) END AS d30
    FROM users AS u
    CROSS JOIN params AS p
    JOIN user_days AS d USING (user_id)
    GROUP BY u.user_id, u.acquisition_channel, u.signup_ts, p.study_end
)
SELECT
    acquisition_channel,
    COUNT(*)                    AS users,
    COUNT(d1)                   AS d1_eligible,
    ROUND(100.0 * AVG(d1), 1)   AS d1_retention_pct,
    COUNT(d7)                   AS d7_eligible,
    ROUND(100.0 * AVG(d7), 1)   AS d7_retention_pct,
    COUNT(d30)                  AS d30_eligible,
    ROUND(100.0 * AVG(d30), 1)  AS d30_retention_pct
FROM user_retention
GROUP BY acquisition_channel
ORDER BY d7_retention_pct DESC;


-- [2.2] D1 / D7 / D30 retention by tier
WITH params AS (
    SELECT unixepoch('2026-10-02 00:00:00') AS study_end
),
user_days AS MATERIALIZED (
    SELECT DISTINCT
        e.user_id,
        (unixepoch(e.event_ts) - unixepoch(u.signup_ts)) / 86400 AS day_n
    FROM events AS e
    JOIN users  AS u USING (user_id)
),
user_retention AS (
    SELECT
        u.user_id,
        u.tier,
        CASE WHEN p.study_end - unixepoch(u.signup_ts) >=  2 * 86400
             THEN MAX(CASE WHEN d.day_n =  1 THEN 1 ELSE 0 END) END AS d1,
        CASE WHEN p.study_end - unixepoch(u.signup_ts) >=  8 * 86400
             THEN MAX(CASE WHEN d.day_n =  7 THEN 1 ELSE 0 END) END AS d7,
        CASE WHEN p.study_end - unixepoch(u.signup_ts) >= 31 * 86400
             THEN MAX(CASE WHEN d.day_n = 30 THEN 1 ELSE 0 END) END AS d30
    FROM users AS u
    CROSS JOIN params AS p
    JOIN user_days AS d USING (user_id)
    GROUP BY u.user_id, u.tier, u.signup_ts, p.study_end
)
SELECT
    tier,
    COUNT(*)                    AS users,
    ROUND(100.0 * AVG(d1), 1)   AS d1_retention_pct,
    ROUND(100.0 * AVG(d7), 1)   AS d7_retention_pct,
    ROUND(100.0 * AVG(d30), 1)  AS d30_retention_pct
FROM user_retention
GROUP BY tier
ORDER BY tier;


-- [2.3] Retention by acquisition channel x tier
WITH params AS (
    SELECT unixepoch('2026-10-02 00:00:00') AS study_end
),
user_days AS MATERIALIZED (
    SELECT DISTINCT
        e.user_id,
        (unixepoch(e.event_ts) - unixepoch(u.signup_ts)) / 86400 AS day_n
    FROM events AS e
    JOIN users  AS u USING (user_id)
),
user_retention AS (
    SELECT
        u.user_id,
        u.acquisition_channel,
        u.tier,
        CASE WHEN p.study_end - unixepoch(u.signup_ts) >=  2 * 86400
             THEN MAX(CASE WHEN d.day_n =  1 THEN 1 ELSE 0 END) END AS d1,
        CASE WHEN p.study_end - unixepoch(u.signup_ts) >=  8 * 86400
             THEN MAX(CASE WHEN d.day_n =  7 THEN 1 ELSE 0 END) END AS d7,
        CASE WHEN p.study_end - unixepoch(u.signup_ts) >= 31 * 86400
             THEN MAX(CASE WHEN d.day_n = 30 THEN 1 ELSE 0 END) END AS d30
    FROM users AS u
    CROSS JOIN params AS p
    JOIN user_days AS d USING (user_id)
    GROUP BY u.user_id, u.acquisition_channel, u.tier, u.signup_ts, p.study_end
)
SELECT
    acquisition_channel,
    tier,
    COUNT(*)                    AS users,
    ROUND(100.0 * AVG(d1), 1)   AS d1_retention_pct,
    ROUND(100.0 * AVG(d7), 1)   AS d7_retention_pct,
    ROUND(100.0 * AVG(d30), 1)  AS d30_retention_pct
FROM user_retention
GROUP BY acquisition_channel, tier
ORDER BY acquisition_channel, tier;


-- [2.4] Weekly signup cohorts x channel (NULL = cohort not yet mature for that day)
WITH params AS (
    SELECT
        unixepoch('2026-08-03 00:00:00') AS study_start,
        unixepoch('2026-10-02 00:00:00') AS study_end
),
user_days AS MATERIALIZED (
    SELECT DISTINCT
        e.user_id,
        (unixepoch(e.event_ts) - unixepoch(u.signup_ts)) / 86400 AS day_n
    FROM events AS e
    JOIN users  AS u USING (user_id)
),
user_retention AS (
    SELECT
        u.user_id,
        u.acquisition_channel,
        (unixepoch(u.signup_ts) - p.study_start) / (7 * 86400) + 1 AS cohort_week,
        CASE WHEN p.study_end - unixepoch(u.signup_ts) >=  2 * 86400
             THEN MAX(CASE WHEN d.day_n =  1 THEN 1 ELSE 0 END) END AS d1,
        CASE WHEN p.study_end - unixepoch(u.signup_ts) >=  8 * 86400
             THEN MAX(CASE WHEN d.day_n =  7 THEN 1 ELSE 0 END) END AS d7,
        CASE WHEN p.study_end - unixepoch(u.signup_ts) >= 31 * 86400
             THEN MAX(CASE WHEN d.day_n = 30 THEN 1 ELSE 0 END) END AS d30
    FROM users AS u
    CROSS JOIN params AS p
    JOIN user_days AS d USING (user_id)
    GROUP BY u.user_id, u.acquisition_channel, u.signup_ts, p.study_start, p.study_end
)
SELECT
    cohort_week,
    date('2026-08-03', '+' || ((cohort_week - 1) * 7) || ' days')  AS cohort_start,
    acquisition_channel,
    COUNT(*)                    AS cohort_users,
    ROUND(100.0 * AVG(d1), 1)   AS d1_retention_pct,
    COUNT(d7)                   AS d7_eligible,
    ROUND(100.0 * AVG(d7), 1)   AS d7_retention_pct,
    COUNT(d30)                  AS d30_eligible,
    ROUND(100.0 * AVG(d30), 1)  AS d30_retention_pct
FROM user_retention
GROUP BY cohort_week, acquisition_channel
ORDER BY cohort_week, acquisition_channel;


-- [2.5] Retention curve D1..D30 by channel (eligible users only), pivoted for charting
WITH RECURSIVE day_series(day_n) AS (
    SELECT 1
    UNION ALL
    SELECT day_n + 1 FROM day_series WHERE day_n < 30
),
params AS (
    SELECT unixepoch('2026-10-02 00:00:00') AS study_end
),
user_days AS MATERIALIZED (
    SELECT DISTINCT
        e.user_id,
        (unixepoch(e.event_ts) - unixepoch(u.signup_ts)) / 86400 AS day_n
    FROM events AS e
    JOIN users  AS u USING (user_id)
),
eligible AS (            -- one row per (user, day_n) whose window has fully closed
    SELECT u.user_id, u.acquisition_channel, s.day_n
    FROM users AS u
    CROSS JOIN params AS p
    JOIN day_series AS s
      ON p.study_end - unixepoch(u.signup_ts) >= (s.day_n + 1) * 86400
),
curve AS (
    SELECT
        el.day_n,
        el.acquisition_channel,
        1.0 * COUNT(ud.user_id) / COUNT(*) AS retention
    FROM eligible AS el
    LEFT JOIN user_days AS ud
           ON ud.user_id = el.user_id
          AND ud.day_n   = el.day_n
    GROUP BY el.day_n, el.acquisition_channel
)
SELECT
    day_n,
    ROUND(100 * MAX(CASE WHEN acquisition_channel = 'WhatsApp_Referral' THEN retention END), 1) AS whatsapp_referral_pct,
    ROUND(100 * MAX(CASE WHEN acquisition_channel = 'Organic_PlayStore' THEN retention END), 1) AS organic_playstore_pct,
    ROUND(100 * MAX(CASE WHEN acquisition_channel = 'QR_Offline'        THEN retention END), 1) AS qr_offline_pct,
    ROUND(100 * MAX(CASE WHEN acquisition_channel = 'Paid_Meta'         THEN retention END), 1) AS paid_meta_pct
FROM curve
GROUP BY day_n
ORDER BY day_n;
