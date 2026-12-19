-- 02_clean.sql: raw text -> typed, tidy tables.
-- WARNING: rerunning also empties txn_features and ml.predictions,
-- because both point at core.transactions.

BEGIN;

TRUNCATE core.customers, core.merchants, core.transactions,
         features.txn_features, ml.predictions RESTART IDENTITY;

-- One row per card, keeping its most recent details.
INSERT INTO core.customers
  (cc_num, gender, dob, job, city, state, lat, long, city_pop)
SELECT DISTINCT ON (cc_num)
  cc_num, gender, dob::date, job, city, state,
  lat::float8, long::float8, city_pop::int
FROM raw.transactions
ORDER BY cc_num, trans_date_trans_time::timestamp DESC, trans_num;

-- Every merchant name starts with 'fraud_', so strip it.
INSERT INTO core.merchants (name, category)
SELECT DISTINCT regexp_replace(merchant, '^fraud_', ''), category
FROM raw.transactions;

-- DISTINCT ON drops any repeated trans_num.
INSERT INTO core.transactions
  (trans_num, customer_id, merchant_id, ts, amt,
   merch_lat, merch_long, is_fraud, source_file)
SELECT DISTINCT ON (r.trans_num)
  r.trans_num, c.customer_id, m.merchant_id,
  r.trans_date_trans_time::timestamp, r.amt::numeric(10,2),
  r.merch_lat::float8, r.merch_long::float8,
  r.is_fraud = '1', r.source_file
FROM raw.transactions r
JOIN core.customers c ON c.cc_num = r.cc_num
JOIN core.merchants m ON m.name = regexp_replace(r.merchant, '^fraud_', '')
                     AND m.category = r.category
ORDER BY r.trans_num, r.source_file DESC;

COMMIT;

ANALYZE core.customers, core.merchants, core.transactions;

-- Check: raw_rows and clean_rows should match unless there were duplicates.
SELECT (SELECT COUNT(*) FROM raw.transactions)  AS raw_rows,
       (SELECT COUNT(*) FROM core.transactions) AS clean_rows,
       (SELECT ROUND(100 * AVG(is_fraud::int), 3)
          FROM core.transactions)               AS fraud_pct;