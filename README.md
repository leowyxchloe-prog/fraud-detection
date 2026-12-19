# Card Fraud Detection: PostgreSQL, LightGBM, LSTM and an LLM case-note agent

An end-to-end fraud detection project on 1.85 million card transactions. PostgreSQL stores the data and builds behavioural features with SQL window functions. Gradient-boosted trees and an LSTM are compared, then combined into an ensemble. A Streamlit dashboard shows the results. A FastAPI service explains each alert with SHAP and runs a LangGraph agent that writes analyst-style case notes with Claude.

> **The data is simulated.** The [Sparkov dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) is generated, so its fraud follows the simulator's rules and is easier to catch than real fraud. Expect real-world results to be lower.

<!-- Add screenshots: Overview page, Model comparison page, a case note -->

## Results

All models were tested once on 555,719 unseen transactions (22 Jun to 28 Dec 2020), with each alert threshold chosen on validation data for 80% precision.

| | LightGBM | LSTM | Ensemble |
|---|---|---|---|
| Test PR-AUC | 0.970 | 0.966 | **0.987** |
| Recall (fraud caught) | 96.6% | 95.7% | **98.5%** |
| Precision (alerts that are fraud) | 72.8% | **75.9%** | 75.8% |
| Frauds missed, of 2,145 | 74 | 92 | **33** |
| Alerts raised | 2,844 | 2,706 | 2,786 |
| Fraud value caught | 98.6% | 98.2% | **99.7%** |

- **The ensemble halved missed frauds** compared with LightGBM, and raised fewer false alarms. The two models catch different frauds: LightGBM sees summary features for the current purchase, while the LSTM sees the order of the card's last 20 purchases.
- **Precision fell below the 80% target** because fraud was rarer in the test period (about 0.39% of purchases, against 0.58% in validation). Thresholds would need reviewing as fraud rates change.
- **The ensemble was tested after the main comparison**, as an extra experiment. Its weight and threshold were chosen on validation data only.

### Model development (validation data)

| Model | PR-AUC | Recall at 80% precision |
|---|---|---|
| XGBoost | 0.985 | 97.6% |
| LightGBM | 0.984 | 97.8% |
| LSTM | 0.980 | 97.2% |
| LSTM + Conv1D + attention | 0.977 | 96.8% |
| LSTM + Conv1D | 0.971 | 95.9% |

Adding Conv1D and attention layers did not improve the LSTM, so the plain version was kept. LightGBM and XGBoost were effectively tied; LightGBM was kept because it trained about four times faster.

## How it works

```
fraudTrain.csv / fraudTest.csv
      │  COPY
      ▼
raw.transactions            exact copy of the CSVs, all text
      │  SQL: types, de-duplication, split into tables
      ▼
core.customers / merchants / transactions
      │  SQL window functions, past data only
      ▼
features.txn_features       one row of model inputs per purchase
      │  Python
      ▼
LightGBM · XGBoost · LSTM  →  ensemble
      │
      ▼
ml.model_runs / ml.predictions  →  Streamlit dashboard
                                →  FastAPI → SHAP, LangGraph agent → Claude
```

### Features (SQL)

Each card's history is summarised with window functions that only look backwards, so no feature uses future information:

- Amount (log), hour, day of week, cardholder age, merchant category
- Time since the card's previous purchase
- Purchases in the previous 1 and 24 hours, and spend in the previous 24 hours
- Amount compared with the card's average over the previous 30 days

```sql
COUNT(*) OVER w24h,
COALESCE(SUM(t.amt) OVER w24h, 0),
t.amt / AVG(t.amt) OVER w30d
...
w24h AS (PARTITION BY t.customer_id ORDER BY t.ts
         RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND CURRENT ROW EXCLUDE GROUP)
```

### Splitting by time

| Set | Source | Dates | Use |
|---|---|---|---|
| Train | `fraudTrain.csv` | Jan 2019 – Mar 2020 | Training |
| Validation | `fraudTrain.csv` | Apr – 21 Jun 2020 | Tuning, thresholds, ensemble weight |
| Test | `fraudTest.csv` | 22 Jun – Dec 2020 | Final results, used once |

A random split would let models learn from later transactions, so the data is split by date. Scaling statistics come from the training rows only.

### LSTM

Each example is a card's current purchase plus its 19 previous ones, built on the fly to save memory. Short histories are padded and flagged. Training used every fraud case plus 10% of normal purchases so it could run on a laptop CPU; validation and test use all the data. Fraud is weighted more heavily in the loss, softened with a square root for stability.

### Ensemble
The ensemble was created because the two models had different strengths. On the
test set, LightGBM caught more fraud (2,071 of 2,145, against 2,053 for the LSTM),
while the LSTM raised fewer false alarms (653, against 773 for LightGBM). This
suggested they were catching different cases: LightGBM sees summary features for
the current purchase, while the LSTM sees the order of the card's last 20 purchases.

The ensemble is a weighted average of the two models in log-odds:

```
ensemble = w × logit(LightGBM) + (1 − w) × logit(LSTM), 
the model uses w = 0.5 after validation 
```

Log-odds are used because the LSTM, trained on a sample, scores on a different scale. The weight was chosen on validation data from 0% to 100% LightGBM in steps of 10%.

## Case-note agent

When a purchase is flagged, an analyst can ask for a case note. A LangGraph agent gathers the facts, and Claude writes the note.

```
load purchase and scores → check 30 days of card history
   → models disagree, or under 10 purchases? → check 180 days instead
→ Claude writes the note → check every number against the facts
```

- **SQL does the checking; Claude only writes.** Each tool is a fixed, parameterised query.
- **Claude never sees the true label** or past fraud labels.
- **Structured output.** Each note has a summary, evidence for and against fraud, one recommendation from a fixed list, and a confidence level.
- **Number check.** Any number in the note that doesn't appear in the facts is flagged in the dashboard.
- **Human in the loop.** The agent only recommends; the analyst records the decision.
- **SHAP.** Each alert shows the top reasons for LightGBM's score, using LightGBM's built-in SHAP values.

**Known limitation:** the number check catches invented numbers, but not a correct number described wrongly. In testing, the agent once described 24-hour spending as including the current purchase when it didn't, which led to clearer names for the facts. Notes still need a human read.

## Dashboard

| Page | Shows |
|---|---|
| Overview | Threshold slider updating frauds caught, missed, false alarms and money saved |
| Model comparison | All three models' test results, precision–recall curves and mistakes |
| Fraud patterns | Fraud by hour, category and amount, and one card's attack in detail |
| Alerts | Riskiest alerts, card history, SHAP reasons, case notes and analyst decisions |

## Running it

**Requirements:** Docker Desktop, Python 3.13+, and a Claude API key for case notes.

```bash
git clone https://github.com/leowyxchloe-prog/fraud-detection.git
cd fraud-detection
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-api.txt
echo "ANTHROPIC_API_KEY=your-key" > .env
```

Download `fraudTrain.csv` and `fraudTest.csv` from Kaggle into `data/`.

**1. Load the data into PostgreSQL**

```bash
docker compose up -d --wait db
docker compose exec -w /work/data db psql -U postgres -d fraud -v ON_ERROR_STOP=1 \
  -f ../sql/schema.sql -f ../sql/load.sql -f ../sql/clean.sql -f ../sql/features.sql
python3 src/dataset.py          # saves a local copy for training
```

**2. Train and evaluate**

```bash
python3 src/baselines.py        # LightGBM and XGBoost
python3 src/lstm.py             # add --conv / --attention for the variants
python3 src/evaluate.py         # final test, run once
python3 src/score.py            # saves scores and results for the dashboard
```

**3. Run the API and dashboard**

```bash
uvicorn api.main:app --env-file .env       # http://localhost:8000/docs
streamlit run app.py                        # http://localhost:8501
```

Or run everything in Docker with `docker compose up -d --build`.

## Project structure

```
├── sql/
│   ├── schema.sql        schemas, tables and indexes
│   ├── load.sql          copies the CSVs into raw.transactions
│   ├── clean.sql         typed, de-duplicated core tables
│   └── features.sql      behavioural features
├── src/
│   ├── dataset.py        loading and time-based split
│   ├── sequences.py      scaling and LSTM sequences
│   ├── baselines.py      LightGBM and XGBoost
│   ├── lstm.py           LSTM, with optional Conv1D and attention
│   ├── evaluate.py       final test of all models and the ensemble
│   └── score.py          saves scores and results to PostgreSQL
├── api/
│   ├── core.py           database, model and SHAP
│   ├── agent.py          LangGraph case-note agent
│   └── main.py           FastAPI endpoints
├── app.py                Streamlit dashboard
├── docker-compose.yml
├── Dockerfile            dashboard image
└── Dockerfile.api        API image
```

## Limitations

- **Simulated data.** Scores near 1.0 partly reflect how regular the simulator's fraud is. Merchant locations are random in Sparkov, so distance features were not used.
- **Historical data.** The dashboard and API use scores calculated in advance; nothing is scored in real time.
- **The LSTM is not explained.** SHAP covers only LightGBM's part of the ensemble.
- **The LSTM trained on a sample** of normal purchases, while the trees used all of them due to full training run require gpu for efficiency.

## Related work

Khosravi et al. (2026), *An enhanced LSTM architecture for financial fraud detection with temporal attention, intermediary memory, and camouflage detection*, Scientific Reports, report that a gated LSTM outperforms a standard LSTM on a 100,000-row sample of Sparkov. Using the full dataset, intact card histories and SQL features, a standard LSTM here reached 97% recall at 80% precision on validation data, and simpler gradient-boosted trees performed slightly better on their own.