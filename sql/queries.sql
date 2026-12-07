-- Q1: revenue by plan (successful recharges only)
SELECT p.plan_name,
       SUM(r.amount_inr)                 AS revenue_inr,
       ROUND(AVG(r.amount_inr), 2)       AS avg_amount_inr,
       COUNT(DISTINCT r.subscriber_id)   AS n_subscribers
FROM recharges r
INNER JOIN subscribers s ON s.subscriber_id = r.subscriber_id
INNER JOIN plans p       ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue_inr DESC;

-- Q2: subscribers who never successfully recharged
SELECT s.subscriber_id, s.tenure_months
FROM subscribers s
LEFT JOIN (SELECT * FROM recharges WHERE status = 'success') r
       ON r.subscriber_id = s.subscriber_id
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3: ranking within a city by total successful recharge amount
WITH totals AS (
    SELECT s.subscriber_id, s.city, SUM(r.amount_inr) AS total
    FROM subscribers s
    INNER JOIN recharges r ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT subscriber_id, city, total,
       RANK()       OVER (PARTITION BY city ORDER BY total DESC)                    AS rnk,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC)                    AS dense_rnk,
       ROW_NUMBER() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id)     AS row_num
FROM totals
ORDER BY city, row_num;

-- Q4: running total for subscriber TP00010
SELECT recharge_id, recharge_date, amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;
