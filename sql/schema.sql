-- 01_schema.sql: creates empty tables. Safe to rerun; never deletes data.

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS core;
CREATE SCHEMA IF NOT EXISTS features;
CREATE SCHEMA IF NOT EXISTS ml;

-- Exact copy of the CSV, same column order, all text.
CREATE TABLE IF NOT EXISTS raw.transactions (
  row_idx TEXT, trans_date_trans_time TEXT, cc_num TEXT, merchant TEXT,
  category TEXT, amt TEXT, first TEXT, last TEXT, gender TEXT, street TEXT,
  city TEXT, state TEXT, zip TEXT, lat TEXT, long TEXT, city_pop TEXT,
  job TEXT, dob TEXT, trans_num TEXT, unix_time TEXT, merch_lat TEXT,
  merch_long TEXT, is_fraud TEXT,
  source_file TEXT                       -- 'train' or 'test', set while loading
);

CREATE TABLE IF NOT EXISTS core.customers (
  customer_id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  cc_num      TEXT NOT NULL UNIQUE,      -- an identifier, not a number to add up
  gender      TEXT,
  dob         DATE,
  job         TEXT,
  city        TEXT,
  state       TEXT,
  lat         DOUBLE PRECISION,
  long        DOUBLE PRECISION,
  city_pop    INT
);

CREATE TABLE IF NOT EXISTS core.merchants (
  merchant_id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  name        TEXT NOT NULL,
  category    TEXT NOT NULL,
  UNIQUE (name, category)                -- a name can appear in two categories
);

CREATE TABLE IF NOT EXISTS core.transactions (
  trans_num   TEXT PRIMARY KEY,
  customer_id INT NOT NULL REFERENCES core.customers,
  merchant_id INT NOT NULL REFERENCES core.merchants,
  ts          TIMESTAMP NOT NULL,
  amt         NUMERIC(10,2) NOT NULL CHECK (amt > 0),
  merch_lat   DOUBLE PRECISION,
  merch_long  DOUBLE PRECISION,
  is_fraud    BOOLEAN NOT NULL,
  source_file TEXT NOT NULL CHECK (source_file IN ('train', 'test'))
);

CREATE INDEX IF NOT EXISTS idx_txn_customer_ts
  ON core.transactions (customer_id, ts);

CREATE TABLE IF NOT EXISTS features.txn_features (
  trans_num       TEXT PRIMARY KEY REFERENCES core.transactions,
  log_amt         DOUBLE PRECISION NOT NULL,
  hour            SMALLINT NOT NULL,
  day_of_week     SMALLINT NOT NULL,     -- 0 = Sunday
  age             SMALLINT,
  secs_since_last DOUBLE PRECISION,      -- NULL on a card's first transaction
  txn_count_1h    INT NOT NULL,
  txn_count_24h   INT NOT NULL,
  spend_24h       DOUBLE PRECISION NOT NULL,
  amt_vs_30d_avg  DOUBLE PRECISION       -- NULL if nothing in the past 30 days
);

CREATE TABLE IF NOT EXISTS ml.model_runs (
  run_id     INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  model      TEXT NOT NULL,
  params     JSONB,
  pr_auc     DOUBLE PRECISION,
  threshold  DOUBLE PRECISION,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS ml.predictions (
  run_id    INT  NOT NULL REFERENCES ml.model_runs,
  trans_num TEXT NOT NULL REFERENCES core.transactions,
  score     DOUBLE PRECISION NOT NULL CHECK (score BETWEEN 0 AND 1),
  flagged   BOOLEAN NOT NULL,
  PRIMARY KEY (run_id, trans_num)
);