-- load_raw.sql: copies the two Kaggle CSVs into raw.transactions.
-- Run with psql from the folder that holds the CSVs, after 01 and before 02.

TRUNCATE raw.transactions;
ALTER TABLE raw.transactions ALTER COLUMN source_file SET DEFAULT 'train';
\copy raw.transactions (row_idx,trans_date_trans_time,cc_num,merchant,category,amt,first,last,gender,street,city,state,zip,lat,long,city_pop,job,dob,trans_num,unix_time,merch_lat,merch_long,is_fraud) FROM 'fraudTrain.csv' CSV HEADER
ALTER TABLE raw.transactions ALTER COLUMN source_file SET DEFAULT 'test';
\copy raw.transactions (row_idx,trans_date_trans_time,cc_num,merchant,category,amt,first,last,gender,street,city,state,zip,lat,long,city_pop,job,dob,trans_num,unix_time,merch_lat,merch_long,is_fraud) FROM 'fraudTest.csv' CSV HEADER