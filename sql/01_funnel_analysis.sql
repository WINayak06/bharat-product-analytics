-- =============================================================================
-- 01_funnel_analysis.sql
-- Engagement funnel + job-application funnel, overall and by segment.
--
-- Engine : SQLite >= 3.35 (CTEs, FILTER, AS MATERIALIZED), PostgreSQL-style.
-- Source : data/bharat_app.db  (users 25K rows, events ~1.05M rows)
--
-- Definitions
--   Ordered user funnel : a user counts at step k only if they performed every
--                         step 1..k at least once in the 60-day window.
--   Job funnel (events) : job_click -> job_apply_start -> job_apply_submit;
--                         conversion = next-step events / previous-step events.
--   Apply abandonment   : 1 - submits / starts.
-- =============================================================================


-- [1.1] Overall ordered user funnel: reach, step conversion, drop-off
WITH user_events AS MATERIALIZED (
    SELECT
        user_id,
        COUNT(*) FILTER (WHERE event_name = 'app_open')         AS n_app_open,
        COUNT(*) FILTER (WHERE event_name = 'feed_scroll')      AS n_feed_scroll,
        COUNT(*) FILTER (WHERE event_name = 'content_view')     AS n_content_view,
        COUNT(*) FILTER (WHERE event_name = 'job_click')        AS n_job_click,
        COUNT(*) FILTER (WHERE event_name = 'job_apply_start')  AS n_apply_start,
        COUNT(*) FILTER (WHERE event_name = 'job_apply_submit') AS n_apply_submit
    FROM events
    GROUP BY user_id
),
ordered_reach AS (
    SELECT
        user_id,
        n_app_open > 0                       AS r1_app_open,
        n_app_open > 0 AND n_feed_scroll > 0 AS r2_feed_scroll,
        n_app_open > 0 AND n_feed_scroll > 0 AND n_content_view > 0 AS r3_content_view,
        n_app_open > 0 AND n_feed_scroll > 0 AND n_content_view > 0
            AND n_job_click > 0              AS r4_job_click,
        n_app_open > 0 AND n_feed_scroll > 0 AND n_content_view > 0
            AND n_job_click > 0 AND n_apply_start > 0 AS r5_apply_start,
        n_app_open > 0 AND n_feed_scroll > 0 AND n_content_view > 0
            AND n_job_click > 0 AND n_apply_start > 0 AND n_apply_submit > 0 AS r6_apply_submit
    FROM user_events
),
funnel AS (
    SELECT 1 AS step_order, 'app_open' AS step, COUNT(*) FILTER (WHERE r1_app_open) AS users FROM ordered_reach
    UNION ALL SELECT 2, 'feed_scroll',      COUNT(*) FILTER (WHERE r2_feed_scroll)  FROM ordered_reach
    UNION ALL SELECT 3, 'content_view',     COUNT(*) FILTER (WHERE r3_content_view) FROM ordered_reach
    UNION ALL SELECT 4, 'job_click',        COUNT(*) FILTER (WHERE r4_job_click)    FROM ordered_reach
    UNION ALL SELECT 5, 'job_apply_start',  COUNT(*) FILTER (WHERE r5_apply_start)  FROM ordered_reach
    UNION ALL SELECT 6, 'job_apply_submit', COUNT(*) FILTER (WHERE r6_apply_submit) FROM ordered_reach
)
SELECT
    step_order,
    step,
    users,
    ROUND(100.0 * users / FIRST_VALUE(users) OVER (ORDER BY step_order), 1)   AS pct_of_top,
    ROUND(100.0 * users / LAG(users) OVER (ORDER BY step_order), 1)           AS step_conversion_pct,
    ROUND(100.0 - 100.0 * users / LAG(users) OVER (ORDER BY step_order), 1)   AS step_drop_off_pct
FROM funnel
ORDER BY step_order;


-- [1.2] Job funnel (event level): click -> apply_start -> apply_submit
WITH job_events AS (
    SELECT
        COUNT(*) FILTER (WHERE event_name = 'job_click')        AS clicks,
        COUNT(*) FILTER (WHERE event_name = 'job_apply_start')  AS starts,
        COUNT(*) FILTER (WHERE event_name = 'job_apply_submit') AS submits
    FROM events
    WHERE event_name IN ('job_click', 'job_apply_start', 'job_apply_submit')  -- idx_events_name
)
SELECT
    clicks,
    starts,
    submits,
    ROUND(100.0 * starts  / clicks, 1)              AS click_to_start_pct,
    ROUND(100.0 * submits / starts, 1)              AS start_to_submit_pct,
    ROUND(100.0 * submits / clicks, 1)              AS click_to_submit_pct,
    ROUND(100.0 * (clicks - starts)  / clicks, 1)   AS click_drop_off_pct,
    ROUND(100.0 * (starts - submits) / starts, 1)   AS apply_abandon_pct
FROM job_events;


-- [1.3] Segmented funnel: channel, RAM (bucket + level), tier, language
WITH user_events AS MATERIALIZED (
    SELECT
        user_id,
        COUNT(*) FILTER (WHERE event_name = 'content_view')     AS n_content_view,
        COUNT(*) FILTER (WHERE event_name = 'job_click')        AS n_job_click,
        COUNT(*) FILTER (WHERE event_name = 'job_apply_start')  AS n_apply_start,
        COUNT(*) FILTER (WHERE event_name = 'job_apply_submit') AS n_apply_submit
    FROM events
    GROUP BY user_id
),
segment_map AS (
    SELECT user_id, 1 AS dim_order, 'acquisition_channel' AS dimension, acquisition_channel AS segment FROM users
    UNION ALL
    SELECT user_id, 2, 'ram_bucket', CASE WHEN device_ram_gb = 2 THEN '2GB' ELSE '3/4/6GB' END FROM users
    UNION ALL
    SELECT user_id, 3, 'device_ram_gb', device_ram_gb || 'GB' FROM users
    UNION ALL
    SELECT user_id, 4, 'tier', tier FROM users
    UNION ALL
    SELECT user_id, 5, 'language', language FROM users
),
segment_funnel AS (
    SELECT
        m.dim_order,
        m.dimension,
        m.segment,
        COUNT(*)                                            AS users,
        COUNT(*) FILTER (WHERE ue.n_content_view > 0)       AS users_content_view,
        COUNT(*) FILTER (WHERE ue.n_job_click > 0)          AS users_job_click,
        COUNT(*) FILTER (WHERE ue.n_apply_submit > 0)       AS users_apply_submit,
        SUM(ue.n_job_click)                                 AS clicks,
        SUM(ue.n_apply_start)                               AS starts,
        SUM(ue.n_apply_submit)                              AS submits
    FROM segment_map AS m
    JOIN user_events AS ue USING (user_id)
    GROUP BY m.dim_order, m.dimension, m.segment
)
SELECT
    dimension,
    segment,
    users,
    ROUND(100.0 * users_content_view / users, 1)    AS pct_users_content_view,
    ROUND(100.0 * users_job_click    / users, 1)    AS pct_users_job_click,
    ROUND(100.0 * users_apply_submit / users, 1)    AS pct_users_apply_submit,
    clicks,
    ROUND(100.0 * starts  / clicks, 1)              AS click_to_start_pct,
    ROUND(100.0 * submits / starts, 1)              AS start_to_submit_pct,
    ROUND(100.0 * submits / clicks, 1)              AS click_to_submit_pct,
    ROUND(100.0 * (starts - submits) / starts, 1)   AS apply_abandon_pct
FROM segment_funnel
ORDER BY dim_order, click_to_submit_pct DESC;


-- [1.4] Head-to-head contrasts: WhatsApp_Referral vs Paid_Meta, 2GB vs 3/4/6GB
WITH job_events AS (
    SELECT
        e.user_id,
        COUNT(*) FILTER (WHERE e.event_name = 'job_click')        AS clicks,
        COUNT(*) FILTER (WHERE e.event_name = 'job_apply_start')  AS starts,
        COUNT(*) FILTER (WHERE e.event_name = 'job_apply_submit') AS submits
    FROM events AS e
    WHERE e.event_name IN ('job_click', 'job_apply_start', 'job_apply_submit')
    GROUP BY e.user_id
),
arms AS (
    SELECT
        CASE WHEN u.acquisition_channel IN ('WhatsApp_Referral', 'Paid_Meta')
             THEN 'channel' END                                        AS channel_contrast,
        u.acquisition_channel                                          AS channel_arm,
        CASE WHEN u.device_ram_gb = 2 THEN '2GB' ELSE '3/4/6GB' END    AS ram_arm,
        COALESCE(j.clicks, 0)  AS clicks,
        COALESCE(j.starts, 0)  AS starts,
        COALESCE(j.submits, 0) AS submits
    FROM users AS u
    LEFT JOIN job_events AS j USING (user_id)
),
arm_stats AS (
    SELECT 'WhatsApp_Referral vs Paid_Meta' AS contrast, channel_arm AS arm,
           COUNT(*) AS users, COUNT(*) FILTER (WHERE submits > 0) AS appliers,
           SUM(clicks) AS clicks, SUM(starts) AS starts, SUM(submits) AS submits
    FROM arms WHERE channel_contrast IS NOT NULL
    GROUP BY channel_arm
    UNION ALL
    SELECT '2GB vs 3/4/6GB', ram_arm,
           COUNT(*), COUNT(*) FILTER (WHERE submits > 0),
           SUM(clicks), SUM(starts), SUM(submits)
    FROM arms
    GROUP BY ram_arm
),
metrics AS (
    SELECT
        contrast,
        arm,
        100.0 * appliers / users AS pct_users_applied,
        100.0 * starts  / clicks AS click_to_start_pct,
        100.0 * submits / starts AS start_to_submit_pct,
        100.0 * submits / clicks AS click_to_submit_pct
    FROM arm_stats
)
SELECT
    a.contrast,
    a.arm                                                   AS arm_a,
    b.arm                                                   AS arm_b,
    ROUND(a.pct_users_applied, 1)                           AS a_pct_users_applied,
    ROUND(b.pct_users_applied, 1)                           AS b_pct_users_applied,
    ROUND(a.click_to_start_pct, 1)                          AS a_click_to_start_pct,
    ROUND(b.click_to_start_pct, 1)                          AS b_click_to_start_pct,
    ROUND(a.start_to_submit_pct, 1)                         AS a_start_to_submit_pct,
    ROUND(b.start_to_submit_pct, 1)                         AS b_start_to_submit_pct,
    ROUND(a.click_to_submit_pct, 1)                         AS a_click_to_submit_pct,
    ROUND(b.click_to_submit_pct, 1)                         AS b_click_to_submit_pct,
    ROUND(a.click_to_submit_pct / b.click_to_submit_pct, 2) AS click_to_submit_ratio_a_vs_b
FROM metrics AS a
JOIN metrics AS b
  ON a.contrast = b.contrast
 AND (   (a.arm = 'WhatsApp_Referral' AND b.arm = 'Paid_Meta')
      OR (a.arm = '2GB'               AND b.arm = '3/4/6GB'))
ORDER BY a.contrast DESC;
