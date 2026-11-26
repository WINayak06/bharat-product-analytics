-- =============================================================================
-- 04_ab_test_metrics.sql
-- Experiment readout: control vs treatment_vernacular_onboarding.
--
-- Engine : SQLite >= 3.38 with math functions (sqrt, abs); PostgreSQL-style CTEs.
--          In PostgreSQL use EXTRACT(EPOCH FROM ts) in place of unixepoch().
--
-- Metrics (all proportions; diff = treatment - control)
--   primary   day1_activation             content_view >= 2 OR job_apply_submit >= 1
--                                         within 24h of signup        (unit: user)
--   secondary d7_retention                any event in [7d, 8d) after signup, mature users only
--             job_applicant_rate          users with >= 1 job_apply_submit (unit: user)
--             job_click_to_submit         submits / clicks            (unit: job_click)
--   guardrail app_open_only_session_rate  sessions with only app_open = crash/bounce proxy
--             job_apply_abandon_rate      1 - submits / starts        (unit: apply start)
--             d1_retention                any event in [1d, 2d), mature users only
--
-- Stats: two-proportion z-test (pooled SE) and 95% CI on the difference
-- (unpooled SE). Session- and event-level metrics treat units as independent,
-- so their CIs are slightly optimistic: units cluster within users.
-- A guardrail PASSes when its 95% CI rules out harm larger than 1.5pp.
-- =============================================================================


-- [4.1] Sample-ratio mismatch (SRM) check and covariate balance
WITH variant_counts AS (
    SELECT
        experiment_variant,
        COUNT(*)                                                                    AS users,
        100.0 * COUNT(*) FILTER (WHERE acquisition_channel = 'WhatsApp_Referral') / COUNT(*) AS pct_whatsapp,
        100.0 * COUNT(*) FILTER (WHERE acquisition_channel = 'Paid_Meta') / COUNT(*)         AS pct_paid_meta,
        100.0 * COUNT(*) FILTER (WHERE device_ram_gb = 2) / COUNT(*)                         AS pct_2gb,
        100.0 * COUNT(*) FILTER (WHERE tier = 'Tier-3') / COUNT(*)                           AS pct_tier3,
        100.0 * COUNT(*) FILTER (WHERE language = 'Hindi') / COUNT(*)                        AS pct_hindi
    FROM users
    GROUP BY experiment_variant
),
srm AS (
    SELECT
        *,
        SUM(users) OVER () AS total_users
    FROM variant_counts
)
SELECT
    experiment_variant,
    users,
    ROUND(100.0 * users / total_users, 2)                                         AS pct_of_users,
    ROUND(SUM((users - total_users / 2.0) * (users - total_users / 2.0) / (total_users / 2.0)) OVER (), 3)
                                                                                  AS srm_chi_sq,
    CASE WHEN SUM((users - total_users / 2.0) * (users - total_users / 2.0) / (total_users / 2.0)) OVER () < 3.841
         THEN 'PASS (p > 0.05)' ELSE 'FAIL: investigate assignment' END          AS srm_check,
    ROUND(pct_whatsapp, 1)  AS pct_whatsapp,
    ROUND(pct_paid_meta, 1) AS pct_paid_meta,
    ROUND(pct_2gb, 1)       AS pct_2gb,
    ROUND(pct_tier3, 1)     AS pct_tier3,
    ROUND(pct_hindi, 1)     AS pct_hindi
FROM srm
ORDER BY experiment_variant;


-- [4.2] Experiment scorecard: primary, secondary and guardrail metrics
WITH params AS (
    SELECT unixepoch('2026-10-02 00:00:00') AS study_end
),
user_event_days AS (
    SELECT
        e.user_id,
        e.event_name,
        (unixepoch(e.event_ts) - unixepoch(u.signup_ts)) / 86400 AS day_n
    FROM events AS e
    JOIN users  AS u USING (user_id)
),
user_metrics AS MATERIALIZED (
    SELECT
        user_id,
        COUNT(*) FILTER (WHERE day_n = 0 AND event_name = 'content_view')     AS views_24h,
        COUNT(*) FILTER (WHERE day_n = 0 AND event_name = 'job_apply_submit') AS submits_24h,
        MAX(CASE WHEN day_n = 1 THEN 1 ELSE 0 END)                            AS active_d1,
        MAX(CASE WHEN day_n = 7 THEN 1 ELSE 0 END)                            AS active_d7,
        COUNT(*) FILTER (WHERE event_name = 'job_click')                      AS clicks,
        COUNT(*) FILTER (WHERE event_name = 'job_apply_start')                AS starts,
        COUNT(*) FILTER (WHERE event_name = 'job_apply_submit')               AS submits
    FROM user_event_days
    GROUP BY user_id
),
user_level AS MATERIALIZED (
    SELECT
        u.user_id,
        u.experiment_variant                                                           AS variant,
        CASE WHEN m.views_24h >= 2 OR m.submits_24h >= 1 THEN 1 ELSE 0 END             AS activated,
        CASE WHEN p.study_end - unixepoch(u.signup_ts) >= 2 * 86400 THEN m.active_d1 END AS d1,
        CASE WHEN p.study_end - unixepoch(u.signup_ts) >= 8 * 86400 THEN m.active_d7 END AS d7,
        CASE WHEN m.submits > 0 THEN 1 ELSE 0 END                                      AS applied,
        m.clicks,
        m.starts,
        m.submits
    FROM users AS u
    CROSS JOIN params AS p
    JOIN user_metrics AS m USING (user_id)
),
session_level AS (
    SELECT
        u.experiment_variant AS variant,
        s.non_open_events
    FROM (
        SELECT
            session_id,
            MIN(user_id)                                       AS user_id,
            COUNT(*) FILTER (WHERE event_name <> 'app_open')   AS non_open_events
        FROM events
        GROUP BY session_id
    ) AS s
    JOIN users AS u USING (user_id)
),
metric_rows AS (
    SELECT 1 AS metric_order, 'day1_activation' AS metric, 'primary' AS metric_type,
           'higher' AS better, variant, SUM(activated) AS successes, COUNT(*) AS trials
    FROM user_level GROUP BY variant
    UNION ALL
    SELECT 2, 'd7_retention', 'secondary', 'higher', variant, SUM(d7), COUNT(d7)
    FROM user_level GROUP BY variant
    UNION ALL
    SELECT 3, 'job_applicant_rate', 'secondary', 'higher', variant, SUM(applied), COUNT(*)
    FROM user_level GROUP BY variant
    UNION ALL
    SELECT 4, 'job_click_to_submit', 'secondary', 'higher', variant, SUM(submits), SUM(clicks)
    FROM user_level GROUP BY variant
    UNION ALL
    SELECT 5, 'app_open_only_session_rate', 'guardrail', 'lower', variant,
           COUNT(*) FILTER (WHERE non_open_events = 0), COUNT(*)
    FROM session_level GROUP BY variant
    UNION ALL
    SELECT 6, 'job_apply_abandon_rate', 'guardrail', 'lower', variant, SUM(starts) - SUM(submits), SUM(starts)
    FROM user_level GROUP BY variant
    UNION ALL
    SELECT 7, 'd1_retention', 'guardrail', 'higher', variant, SUM(d1), COUNT(d1)
    FROM user_level GROUP BY variant
),
paired AS (
    SELECT
        c.metric_order,
        c.metric,
        c.metric_type,
        c.better,
        c.trials                                             AS c_n,
        1.0 * c.successes / c.trials                         AS c_p,
        t.trials                                             AS t_n,
        1.0 * t.successes / t.trials                         AS t_p,
        1.0 * (c.successes + t.successes) / (c.trials + t.trials) AS pooled_p
    FROM metric_rows AS c
    JOIN metric_rows AS t
      ON t.metric  = c.metric
     AND c.variant = 'control'
     AND t.variant = 'treatment_vernacular_onboarding'
),
stats AS (
    SELECT
        *,
        t_p - c_p                                                        AS diff,
        sqrt(c_p * (1 - c_p) / c_n + t_p * (1 - t_p) / t_n)              AS se_unpooled,
        (t_p - c_p) / sqrt(pooled_p * (1 - pooled_p) * (1.0 / c_n + 1.0 / t_n)) AS z
    FROM paired
)
SELECT
    metric,
    metric_type,
    c_n                                                   AS control_n,
    ROUND(100 * c_p, 2)                                   AS control_pct,
    t_n                                                   AS treatment_n,
    ROUND(100 * t_p, 2)                                   AS treatment_pct,
    ROUND(100 * diff, 2)                                  AS diff_pp,
    ROUND(100 * (t_p / c_p - 1), 1)                       AS relative_lift_pct,
    ROUND(100 * (diff - 1.96 * se_unpooled), 2)           AS ci95_low_pp,
    ROUND(100 * (diff + 1.96 * se_unpooled), 2)           AS ci95_high_pp,
    ROUND(z, 2)                                           AS z_score,
    CASE
        WHEN metric_type = 'guardrail' THEN
            CASE WHEN (better = 'lower'  AND diff + 1.96 * se_unpooled <  0.015)
                   OR (better = 'higher' AND diff - 1.96 * se_unpooled > -0.015)
                 THEN 'PASS: harm < 1.5pp ruled out' ELSE 'REVIEW: possible harm' END
        WHEN abs(z) >= 2.576 THEN 'significant (p < 0.01)'
        WHEN abs(z) >= 1.960 THEN 'significant (p < 0.05)'
        ELSE 'not significant'
    END                                                   AS verdict
FROM stats
ORDER BY metric_order;


-- [4.3] Heterogeneous effects: Day-1 activation lift by language, channel, RAM, tier
WITH day0 AS (
    SELECT
        e.user_id,
        COUNT(*) FILTER (WHERE e.event_name = 'content_view')     AS views_24h,
        COUNT(*) FILTER (WHERE e.event_name = 'job_apply_submit') AS submits_24h
    FROM events AS e
    JOIN users  AS u USING (user_id)
    WHERE e.event_name IN ('content_view', 'job_apply_submit')
      AND unixepoch(e.event_ts) - unixepoch(u.signup_ts) < 86400
    GROUP BY e.user_id
),
user_level AS (
    SELECT
        u.*,
        CASE WHEN d.views_24h >= 2 OR d.submits_24h >= 1 THEN 1 ELSE 0 END AS activated
    FROM users AS u
    LEFT JOIN day0 AS d USING (user_id)
),
segment_map AS (
    SELECT 1 AS dim_order, 'language' AS dimension, language AS segment, experiment_variant, activated FROM user_level
    UNION ALL
    SELECT 2, 'acquisition_channel', acquisition_channel, experiment_variant, activated FROM user_level
    UNION ALL
    SELECT 3, 'ram_bucket', CASE WHEN device_ram_gb = 2 THEN '2GB' ELSE '3/4/6GB' END,
           experiment_variant, activated FROM user_level
    UNION ALL
    SELECT 4, 'tier', tier, experiment_variant, activated FROM user_level
),
segment_stats AS (
    SELECT
        dim_order,
        dimension,
        segment,
        COUNT(*)      FILTER (WHERE experiment_variant = 'control')                     AS c_n,
        AVG(activated) FILTER (WHERE experiment_variant = 'control')                    AS c_p,
        COUNT(*)      FILTER (WHERE experiment_variant = 'treatment_vernacular_onboarding') AS t_n,
        AVG(activated) FILTER (WHERE experiment_variant = 'treatment_vernacular_onboarding') AS t_p,
        AVG(activated)                                                                  AS pooled_p
    FROM segment_map
    GROUP BY dim_order, dimension, segment
)
SELECT
    dimension,
    segment,
    c_n + t_n                                                              AS users,
    ROUND(100 * c_p, 1)                                                    AS control_activation_pct,
    ROUND(100 * t_p, 1)                                                    AS treatment_activation_pct,
    ROUND(100 * (t_p - c_p), 1)                                            AS diff_pp,
    ROUND(100 * (t_p / c_p - 1), 1)                                        AS relative_lift_pct,
    ROUND((t_p - c_p) / sqrt(pooled_p * (1 - pooled_p) * (1.0 / c_n + 1.0 / t_n)), 2) AS z_score
FROM segment_stats
ORDER BY dim_order, relative_lift_pct DESC;
