-- 03_features.sql: one row of model inputs per transaction.
-- History windows use EXCLUDE GROUP, so they never see the current
-- transaction (or others at the same second), and never the future.

BEGIN;

TRUNCATE features.txn_features;

INSERT INTO features.txn_features
  (trans_num, log_amt, hour, day_of_week, age, secs_since_last,
   txn_count_1h, txn_count_24h, spend_24h, amt_vs_30d_avg)
SELECT
  t.trans_num,
  LN(t.amt + 1),
  EXTRACT(HOUR FROM t.ts),
  EXTRACT(DOW  FROM t.ts),
  EXTRACT(YEAR FROM AGE(t.ts, c.dob)),
  EXTRACT(EPOCH FROM t.ts - LAG(t.ts) OVER
    (PARTITION BY t.customer_id ORDER BY t.ts, t.trans_num)),
  COUNT(*) OVER w1h,
  COUNT(*) OVER w24h,
  COALESCE(SUM(t.amt) OVER w24h, 0),
  t.amt / AVG(t.amt) OVER w30d
FROM core.transactions t
JOIN core.customers c USING (customer_id)
WINDOW
  w1h  AS (PARTITION BY t.customer_id ORDER BY t.ts
           RANGE BETWEEN INTERVAL '1 hour'   PRECEDING AND CURRENT ROW EXCLUDE GROUP),
  w24h AS (PARTITION BY t.customer_id ORDER BY t.ts
           RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND CURRENT ROW EXCLUDE GROUP),
  w30d AS (PARTITION BY t.customer_id ORDER BY t.ts
           RANGE BETWEEN INTERVAL '30 days'  PRECEDING AND CURRENT ROW EXCLUDE GROUP);

-- The one thing Python reads. customer_id and ts are for ordering and
-- splitting, is_fraud is the label: none of the three is a model input.
CREATE OR REPLACE VIEW features.model_input AS
SELECT t.customer_id, t.ts, t.source_file, t.is_fraud,
       m.category, f.*
FROM features.txn_features f
JOIN core.transactions t USING (trans_num)
JOIN core.merchants m USING (merchant_id);

COMMIT;

ANALYZE features.txn_features;