# Tata Play Subscriber Retention & Support Copilot

## Overview
Synthetic data project in four parts: A data foundation, B churn model, C segments and revenue at risk, D support copilot. All numbers below come from the committed code; every script is deterministic (fixed random seeds, offline mock language model). The heavy steps were run in Google Colab.

## Reproduce
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_data.py     # last line: generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
python part_a.py            # audit, clean, data/clean/*.csv, data/tataplay.db, runs sql/queries.sql
python part_b.py            # churn model -> outputs/churn_model.joblib, outputs/test_scores.csv
python part_c.py            # segments, spend model, outputs/segments.csv, outputs/retention_priority.csv
python part_d1_client_demo.py
python part_d2_classify.py  # outputs/ticket_classification.csv
python part_d3_extract.py   # outputs/ticket_extractions.jsonl
python part_d4_rag.py       # outputs/rag_eval.csv (needs chromadb, sentence-transformers)
python copilot.py           # outputs/retention_briefs.jsonl
```

## Part A
### Audit (raw)
| Table | Shape | Key findings |
|---|---|---|
| subscribers | 2,415 x 17 | 15 exact duplicate rows, 2,400 distinct subscriber_id, 99 blank age (4.10%), 6 ages outside 10-100, 116 blank payment_mode (4.80%), 22 raw city spellings, 6 raw auto_renew spellings, 516 blank next_cycle_recharge_inr (21.37%) |
| recharges | 13,055 x 6 | 60 exact duplicate rows, 12,995 distinct recharge_id, 366 amount_inr values that are not plain numbers, 6 raw status spellings, 10 rows with a subscriber_id not in subscribers |

No other column has missing values. Data types: age and next_cycle_recharge_inr are float (they hold blanks); amount_inr is read as text because of values such as "INR 498".

### Cleaning rules and how much each changed
| Rule | Changed |
|---|---|
| subscribers: remove exact duplicate rows | 15 rows (2,400 remain) |
| city: trim, ignore case, map Bangalore, Bombay, Madras, Calcutta, New Delhi, Hyd to the seven standard cities | 892 values |
| auto_renew: Y/yes/Yes to Yes, N/no/No to No | 695 values |
| age outside 10-100 set to missing | 6 values |
| recharges: remove exact duplicate rows | 60 rows |
| recharges: remove rows whose subscriber does not exist | 10 rows (12,985 remain) |
| status: lower-case | 5,099 values |
| amount_inr: convert to number; where not convertible rebuild as the subscriber's monthly_recharge_inr | 364 values |
| recharge_date: parsed as a date | all rows |

Result: cities Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156; auto_renew No 1,355 / Yes 1,045; 104 missing age and 114 missing payment_mode remain; 514 churned (21.42%). Recharges: success 11,442, failed 1,422, pending 121; total successful amount INR 6,457,573.

**No missing value was filled in Part A.** Imputation belongs inside the Part B pipeline, fitted on training rows only after the split, so that no test row can influence the filled values. The 366 vs 364 difference is the 2 unconvertible amounts that sat in removed duplicate or orphan rows.

Clean files: `data/clean/subscribers.csv`, `recharges.csv`, `plans.csv` (copied unchanged); database `data/tataplay.db` (tables subscribers, recharges, plans, written with `DataFrame.to_sql`). The four queries are in `sql/queries.sql` and are run from `part_a.py`.

### Q1 revenue by plan (successful recharges)
| plan_name | revenue INR | avg INR | subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Confirmed with a pandas groupby: Premium 1,471,199 / 860.35 / 339.

### Q2 subscribers who never successfully recharged
76 subscribers, of whom 68 have tenure_months = 0. An INNER JOIN keeps only subscribers that have at least one matching successful recharge, so these 76 would simply have no row and vanish without any warning. A LEFT JOIN keeps every subscriber and leaves the recharge columns NULL for them, which is what lets us find them.

### Q3 ranking within a city
Subscribers with RANK() = 1: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4; ROW_NUMBER() = 1 is exactly 1 per city.

| subscriber_id | total | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" I would use ROW_NUMBER() = 1 (with a tie-break on subscriber_id), because RANK() and DENSE_RANK() both give every tied subscriber rank 1 and so return more than one top spender in a city.

### Q4 running total, TP00010
5 rows: 498, 996, 1,494, 1,992, 2,490 (running total ends at 2,490).

## Part B
Run `python part_b.py` (needs `scikit-learn`, `joblib`). Shared feature code is in `features.py`.

### Framing
| Question | Answer |
|---|---|
| Decision driven | Which subscribers get a retention offer before they cancel in April 2026 |
| Who acts, what differently | The retention desk contacts flagged subscribers and offers a deal instead of waiting for a closure request |
| Target column | `churned` (0/1) |
| Target type | Category (binary classification) |
| Cost of a wrong prediction | Missing a subscriber who leaves: INR 1,200. Needless offer to one who would stay: INR 300 |

Class balance: 514 of 2,400 churned (21.42%).

### Modelling table, split and leakage
Features added from clean recharges as of 2026-03-31: n_success_6m, n_failed_6m, recency_days (missing for 76 subscribers with no successful recharge; subscribers with no recharge rows get 0 for both counts). Twelve numeric and four categorical features as in the brief.

Split: 1,440 train / 480 validation / 480 test, with 308 / 103 / 103 churners (test_size=0.2 then 0.25, stratified, random_state=42). The training set fits the models, the validation set is for choosing settings and the alert threshold, and the test set is used once at the very end for the final figures.

Leakage columns (not known at prediction time): `closure_request_logged` (logged while a subscriber is leaving) and `next_cycle_recharge_inr` (blank for churners, known only after the next cycle). Both are excluded from every model.

| Random forest (100 trees), validation | Accuracy | Churn F1 |
|---|---|---|
| With the two leaky columns | 0.983 | 0.961 |
| Without | 0.823 | 0.514 |

The leaky score is not shippable because the two columns only exist after the subscriber has already decided to leave, so at prediction time they are not available and the model would be reading the answer. The honest score is the second row.

### Preprocessing (fitted on training rows only)
31 output columns; no missing values remain after the transform (checked in code). Learned median age 38.0. Scaler mean tenure 22.65 versus full-data mean 22.46: they differ because the scaler sees only the 1,440 training rows, not the validation and test rows, which is exactly what stops information leaking from them.

### Baseline, simple models, overfitting (validation)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Always "stays" | 0.785 | 0 | 0 | 0 |
| Logistic regression | 0.833 | 0.646 | 0.495 | 0.560 |

Unrestricted decision tree: train accuracy 1.000, validation F1 0.459. Default random forest: train accuracy 1.000, validation F1 0.514.

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| Validation F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | 0.545 | 0.488 | 0.489 | 0.468 | 0.440 |

Validation F1 is best at depth 6 (0.545). The widening gap between rising training accuracy and falling validation F1 shows the tree is memorising training rows instead of learning patterns that carry over. A greedy tree always takes the split that best fits the training rows right now, so given enough depth it keeps carving out small groups, including noise, until it fits every row.

### Cross-validated tuning (StratifiedKFold 5, shuffle, random_state=42, scoring F1, training rows only)
| Model | Combinations | Fits | Best parameters | CV F1 | Std |
|---|---|---|---|---|---|
| Logistic regression | 5 | 25 | C=100 | 0.507 | 0.035 |
| Random forest | 45 | 225 | max_depth=8, max_features=5, n_estimators=100 | 0.439 | 0.061 |

Every C of 0.1 or more is within 0.01 of the best. The logistic regression is more consistent across folds (lower std), which matters because a model whose score swings between folds will also swing on new data.

### Threshold by cost, then the test set
Cost = 1,200 x missed churners + 300 x needless offers, thresholds 0.10 to 0.90 step 0.05, chosen on the validation set only.

| Model | Threshold | Validation cost INR |
|---|---|---|
| Random forest | 0.30 | 53,100 |
| Logistic regression | 0.20 | 56,400 |

Test set (used once, after the thresholds were fixed). Reference policies: no action INR 123,600; offer everybody INR 113,100.

| Model | TN | FP | FN | TP | Precision | Recall | F1 | Cost INR |
|---|---|---|---|---|---|---|---|---|
| Random forest | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| Logistic regression | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |

**Selected model: random forest**, because it had the lower validation cost (53,100 against 56,400), which is the rule we fixed before looking at the test set. It also has the higher precision and F1, so fewer needless offers. Its cost on the test set is 44% of the no-action cost, with recall 0.718 and F1 0.607, which clears all three bars (cost at most 74,160, recall at least 0.55, F1 at least 0.50). The trade-off is explainability: logistic regression gives one signed coefficient per feature that the retention desk can read, while the forest needs importances and is harder to explain case by case. The logistic regression was slightly cheaper on the test set, but that is a difference of INR 3,900 on 480 subscribers and we do not choose on the test result.

### Explanation, persistence and order of use
Top 5 random-forest importances: support_calls_90d 0.196, recency_days 0.091, tenure_months 0.082, n_success_6m 0.079, hd_hours_per_week 0.067.

| Logistic regression feature | Coefficient | Business reading |
|---|---|---|
| support_calls_90d | +1.07 | More support calls means more frustration and higher churn risk |
| tenure_months | -0.51 | Long-standing subscribers are more loyal |
| n_failed_6m | +0.21 | Failed payments mean friction and a higher chance of leaving |

Saved: `outputs/churn_model.joblib` (reloaded with joblib.load and reproduces the test predictions exactly) and `outputs/test_scores.csv` (480 rows: subscriber_id, churn_probability, churned).

**No imputer, scaler, encoder or threshold search saw test rows.** Order of use: (1) train: preprocessing fit, all model fitting and cross-validation; (2) validation: model comparison and threshold choice; (3) test: scored once at the end with the chosen thresholds.
## Part C
Run `python part_c.py` after Part B (reads `data/clean/subscribers.csv` and `outputs/test_scores.csv`).

### K-means (tenure_months, hours_watched_per_week, monthly_recharge_inr, standardised, all 2,400 subscribers)
| K | Inertia | Silhouette |
|---|---|---|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

The elbow is at K=3 to 4: inertia drops steeply up to 4 and flattens after that. **Chosen K = 4**, because it sits at the elbow, its silhouette (0.340) is almost the same as K=3 and K=5, and four groups give clean business stories (premium, engaged, light viewers, new and at risk). K=8 always has lower inertia than K=2 because more centroids can only sit closer to the points, so inertia falls with K whatever the data look like. K=2 has the best silhouette here because the data split cleanly into two broad blobs, but two groups are too coarse to act on. Neither number alone picks K: inertia always rewards bigger K, and silhouette favours the coarsest split, so we weigh both with interpretability.

### Segment profiles (K=4; cluster numbers are only labels with no order)
| Segment id | Name | Size | Mean tenure (months) | Mean hours/week | Mean monthly recharge INR | Churn rate | Recommended action |
|---|---|---|---|---|---|---|---|
| 3 | At-Risk Newcomers (**At-Risk**) | 784 | 6.32 | 14.85 | 513.51 | 33% | Early-life onboarding calls, auto-renew setup, first retention offer when risk is High |
| 2 | Premium Loyalists (**Premium**) | 480 | 34.20 | 33.64 | 942.32 | 11% | Protect with loyalty perks and priority technician visits |
| 1 | Engaged Mainstream | 543 | 34.16 | 22.24 | 559.73 | 13% | Upsell HD or sports packs |
| 0 | Budget Light Viewers | 593 | 23.58 | 7.08 | 301.33 | 22% | Low-cost value packs and nudges to watch more |

The churn label was used only to describe the segments, never to build them. Premium is the segment with the highest mean monthly recharge and At-Risk the one with the highest churn rate.

**New subscriber by hand** (tenure 4, 15 hours/week, monthly recharge INR 520): scaled with the fitted scaler, Euclidean distances to the four centroids are 1.708 (segment 0), 2.094 (1), 3.117 (2) and **0.153 (segment 3, At-Risk Newcomers)**. The nearest centroid is segment 3, and `kmeans.predict` also returns 3, so they agree. Output: `outputs/segments.csv` (2,400 rows: subscriber_id, segment_id, segment_name).

### Collinearity
Pairs with absolute correlation above 0.9: hours-HD 0.979, hours-sports 0.947, hours-channels 0.938, HD-sports 0.927, HD-channels 0.921 (sports-channels 0.891 is below the line).

### Spend model (churned = 0 subscribers, 1,508 train / 378 test rows, StandardScaler then model)
| Model | Best alpha | CV R2 | Test R2 | MAE INR | RMSE INR |
|---|---|---|---|---|---|
| Linear regression | n/a | 0.9941 | 0.9930 | 20.2 | 24.7 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.2 | 24.7 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.1 | 24.6 |

Lasso coefficients that are exactly zero: tenure_months, hours_watched_per_week, channels_watched. When features are strongly correlated and carry the same information (hours with HD hours, sports hours and channels), the L1 penalty gets nearly the same fit from one of them, so keeping the others only adds penalty and Lasso sets the redundant ones to zero. Which of the correlated features it keeps is somewhat arbitrary.

**Stability experiment** (coefficient of hours_watched_per_week across five 80% subsamples, population std, ddof=0): linear regression 1.95, Ridge (alpha=30) 0.90. With the sample std (ddof=1): 2.17 versus 1.00. Ridge is clearly more stable. With correlated features, the model can trade weight between them without changing its predictions, so an individual coefficient can swing from sample to sample even when accuracy is fine. We should not read a single coefficient as "the effect of hours watched" when its neighbours move together with it.

### Revenue at risk
For the 480 test subscribers, revenue_at_risk_inr = churn_probability x Ridge-predicted next recharge. The top 15 are in `outputs/retention_priority.csv`: their revenue at risk sums to INR 8,716.53 and **12 of the 15 actually churned** (base rate 21%). This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.
## Part D
### 1. Reliable client (`llm_client.py`, demos in `part_d1_client_demo.py`)
`call_llm(messages, temperature=0.0, max_tokens=300)` builds the `Authorization: Bearer ...` and `Content-Type` headers and the payload (model `openai/gpt-4o-mini`), calls `mock_llm.post` by default and returns the text only on status 200. It retries on 429 only, at most 3 times, waiting `BASE_DELAY * 2**n` seconds (BASE_DELAY = 0.05) before retry n (n = 0, 1, 2). It raises `LLMError` at once for 400, 401 and 404 without retrying, and prints a note and counts it when `finish_reason` is "length". Every function has a docstring.

**Live mode.** Set the environment variable `LLM_MODE=live` and the same function uses `requests.post` against the real URL (`https://openrouter.ai/api/v1/chat/completions`), with the key read from the environment variable `OPENROUTER_API_KEY`. No key is ever written in the code, and no live call is made in this project. Example (PowerShell): `$env:LLM_MODE="live"; $env:OPENROUTER_API_KEY="..."`.

Demonstrations (`mock_llm.reset()` before each):
| Check | Result |
|---|---|
| (a) request with no Authorization header | 401 |
| (a) request to a wrong URL | 404 |
| (b) `max_tokens=3` | finish_reason "length" (reply "I am") |
| (c) "What is my name?" alone | "I do not know your name." |
| (c) with "My name is Asha." and an assistant reply in the same list | "Your name is Asha." (the model has no memory: it only knows what is in the messages list) |
| (d) 30 simple calls after a reset | exactly 3 rate-limited responses recovered, 33 calls to `post` in total |

### 2. Prompt design and few-shot classification (`part_d2_classify.py`)
The classifier is `ChatPromptTemplate.from_messages(...) | run_llm | StrOutputParser()`, where `run_llm` is a plain function that turns the prompt value into messages (`system`/`human`/`ai` to `system`/`user`/`assistant`) and calls `call_llm`. It ran on the 146 readable tickets (the four `...` tickets dropped), with `mock_llm.reset()` before each run.

| Prompt | Valid labels | Correct | Accuracy | Rate limits recovered |
|---|---|---|---|---|
| Weak ("TICKET CLASSIFIER. Classify the ticket.") | 0 of 146 | 0 | 0% | 18 |
| Strong zero-shot (role, task, four labels, "Respond with only the label", no new labels) | 146 | 123 | 84.25% | 18 |
| Few-shot (strong prompt + the 13 examples as `Ticket:` / `Label:` lines) | 146 | 142 | 97.26% | 18 |

The weak prompt gives sentences instead of labels, so none is a valid label. Output: `outputs/ticket_classification.csv`.

The four tickets few-shot still gets wrong: T0041 (plan_change predicted billing), T0094 (cancellation predicted signal), T0110 and T0136 (signal predicted cancellation). Each mentions **two intents** (for example "I do not want to cancel, but there is no signal" or "my last recharge went through fine, now I want to move to the Premium plan"), so the keyword-style mock picks the wrong one. Fix: tell the model to label the ticket by the customer's main request (the thing they want done) and not by words that merely appear, and add a few examples of mixed tickets with the correct main label; for production, allow a second label or route such tickets to a human.

Chain-of-thought prompting is worth its extra token cost when the answer needs several reasoning steps (arithmetic, multi-condition rules, deciding between conflicting signals), because writing the steps out improves accuracy on such tasks. It is not needed here because the task is a one-step choice among four labels, and the few-shot examples already give 97% at a fraction of the tokens.

### 3. Validated structured extraction (`part_d3_extract.py`)
`TicketRecord` has `subscriber_id` (optional string), `category` (Literal of billing, signal, plan_change, cancellation, other), `urgency` (int, `Field(ge=1, le=5)`) and `wants_refund` (bool).

| Hand-made input | What Pydantic did |
|---|---|
| urgency = "3" | converted to the integer 3 |
| urgency = 9 | ValidationError on field `urgency`, type `less_than_equal` |
| category = "refund" | ValidationError on field `category`, type `literal_error` |

The prompt is a system message starting with `TICKET EXTRACTOR` that embeds `parser.get_format_instructions()` (inserted with `.partial`), and a human message that is exactly the ticket text. The reply is parsed with `PydanticOutputParser`. If parsing fails, the bad reply is appended as an assistant message followed by a user message starting `VALIDATION ERROR:` plus the error text, for up to 2 retries. A ticket that still fails gets status `manual_review` and the run carries on. Output: `outputs/ticket_extractions.jsonl` (ticket_id, status, attempts, record or null).

| Outcome (150 tickets) | Count |
|---|---|
| Valid on the first attempt | 118 |
| Valid after one retry | 28 |
| manual_review (the four `...` tickets) | 4 |

First-attempt failures: 32 in total. 16 were not valid JSON (12 chatty prose around the record, 4 unreadable tickets) and 16 were valid JSON that broke the schema (6 with urgency 7, 10 with a category outside the list). 23 rate-limited responses were recovered (209 calls to `post`). Among the 146 valid records, 31 have wants_refund true and 75 have a null subscriber_id.

In production, `manual_review` tickets would go to a human queue (with the ticket text, the model's last reply and the error) instead of being dropped or guessed at, and the share of such tickets would be monitored as a quality signal.

### 4. Retrieval-augmented policy assistant (`rag.py`, `part_d4_rag.py`)
**Chunking.** `chunk_text(text, size=400, overlap=60)` starts chunks at 0, 340, 680, ... and uses a start only while `start + overlap < len(text)`. Result: 13 chunks (cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2).

**Embedding and storage.** Embedder used: `SentenceTransformerEmbeddingFunction(all-MiniLM-L6-v2)` (PyTorch, not the ONNX fallback). In-memory `chromadb.Client()`, cosine distance set explicitly, similarity reported as 1 minus distance, unique chunk ids, metadata `{source, chunk}`. `retrieve(query, k=3)` returns source, similarity and text.

**Retrieval evaluation (16 questions of `policy_eval.csv`).**
| Measure | Result |
|---|---|
| Correct file in the top 3 (12 answerable) | 12 of 12 |
| Top-1 file correct | 12 of 12 |
| Top-1 similarity, answerable | 0.334 to 0.637 (mean 0.514) |
| Top-1 similarity, 4 unanswerable | 0.069, -0.047, 0.295, 0.304 |
| Keyword baseline top-1 correct | 9 of 12 |

Meaning-based search beats keyword matching here because the questions use different words from the policies ("top-up money ... get it back" versus "recharge ... returned", "picture keeps breaking up" versus "pixelation", "cheaper pack" versus "downgrade"), and embeddings place such paraphrases close together, while a word count needs exact shared words and is easily pulled toward a file that shares common words. The unanswerable question closest to being mistaken for an answerable one is "Is international roaming available on the mobile app?" (0.304): it is about a service feature of a subscription product, so its wording sits near the app and service topics in the policies, whereas the cricket and recipe questions are about unrelated things.

**Calibration and grounding.** Rejection threshold = midpoint of the lowest answerable (0.334) and the highest unanswerable (0.304) top-1 similarity = **0.319**. The margin is thin: the window between the two ranges is only 0.030 wide, so a different embedding build could move a borderline question across the line (none flipped in this run). `answer(question)` returns exactly "I don't have enough information to answer that." below the threshold without calling the model; otherwise it sends a system message starting `POLICY ASSISTANT` (answer using only the context, say so if it is not there) and a user message `CONTEXT:` + the three chunks each preceded by `[file name]` + `QUESTION:` + the question.

| Prompt (16 questions) | Result |
|---|---|
| Grounded | 12 of 12 answers contain the expected fact; 4 of 4 unanswerable questions get the fallback |
| Ungrounded (`POLICY ASSISTANT. Answer the question.`, no threshold) | every question gets the same confident invented answer (1 distinct answer) |

Because a chunk boundary can cut a sentence, some answers are fragments with stray line breaks (for example the cash-refund answer), so the check is that the expected fact is present, not that the sentence is clean. Output: `outputs/rag_eval.csv`.

**Chunk size matters (size=200, overlap=30).**
| Setting | Chunks | Expected fact in top-3 chunks | Grounded answers containing the fact |
|---|---|---|---|
| 400 / 60 | 13 | 12 of 12 | 12 of 12 |
| 200 / 30 | 25 | 11 of 12 | 8 of 12 (no rejection threshold) |

With a rejection threshold built the same way (midpoint) the 200/30 setting gets 7 of 12 and 3 of 4 fallbacks, because its similarity ranges overlap (lowest answerable 0.417, highest unanswerable 0.425), so one threshold can no longer separate the two groups. Smaller chunks lost information because the policy sentences that carry each fact are long, so a 200-character window often cuts the sentence in two and the fact ends up in a different chunk from the words that matched the question; the model then only sees a fragment that does not contain the fact.

### 5. Retention Copilot (`copilot.py`, uses `features.py`)
For each of the 15 subscribers in `outputs/retention_priority.csv`, `build_brief(subscriber_id)`:
1. reads tenure_months and the number of failed recharges (2025-10-01 to 2026-03-31) from SQLite with SQL, and builds the full feature row with `features.build_features` (the same function as Part B; counts and recency computed from `recharges`, missing values read from SQLite converted from None to NaN);
2. takes churn_probability from the file and re-scores the subscriber with `outputs/churn_model.joblib`, asserting the two agree to 4 decimals (they did for all 15); risk_band = High at 0.40 or more, Medium at 0.20 or more, otherwise Low;
3. reads the segment name from `outputs/segments.csv`;
4. retrieves the top 3 chunks for `retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges`;
5. calls the model with a system message starting `RETENTION BRIEF` (one JSON object only, policy context only) and a user message `FACTS:` (subscriber_id, risk_band, tenure_months, failed_recharges_6m as integers, segment) then `POLICY CONTEXT:` with the three chunks each preceded by `[file name]`;
6. validates with the Pydantic model `RetentionBrief` (subscriber_id, risk_band Literal High/Medium/Low, recommended_action, policy_source) using the same parse-and-retry loop as task 3, plus consistency checks (returned subscriber_id and risk_band equal what was sent; policy_source is a real policy file).

Output: `outputs/retention_briefs.jsonl`. Results: **15 of 15 briefs valid and consistent**, all follow the rule and carry `retention_offers_policy.txt` as source.

| risk_band | Count |
|---|---|
| High | 14 |
| Medium | 1 |

| Recommended action | Count |
|---|---|
| Auto-renew setup call and 7 day grace extension | 4 |
| Loyalty discount of 15 percent on the next three recharges | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer applies | 1 |

These counts depend on my own saved model: TP01015 has probability 0.4021, right on the High cut-off, so on another library build it can flip to Medium and the offer counts shift with it. Rule check (High with 3 or more failed recharges: setup call and grace extension; otherwise High with tenure of 12 months or more: 15 percent loyalty discount; otherwise High: free add-on pack for 2 months; Medium and Low: no offer):

| Subscriber | Probability | Band | Tenure | Failed 6m | Offer in the brief (matches the rule) |
|---|---|---|---|---|---|
| TP00798 | 0.8176 | High | 13 | 3 | Setup call |
| TP02346 | 0.7270 | High | 52 | 4 | Setup call |
| TP02228 | 0.5828 | High | 22 | 1 | 15% discount |
| TP00923 | 0.5319 | High | 46 | 1 | 15% discount |
| TP00986 | 0.7046 | High | 0 | 0 | Free add-on |
| TP00453 | 0.5758 | High | 6 | 1 | Free add-on |
| TP00061 | 0.6887 | High | 0 | 0 | Free add-on |
| TP01620 | 0.6533 | High | 5 | 1 | Free add-on |
| TP00188 | 0.6572 | High | 38 | 3 | Setup call |
| TP02317 | 0.4429 | High | 34 | 2 | 15% discount |
| TP01548 | 0.3662 | Medium | 34 | 2 | No offer |
| TP01015 | 0.4021 | High | 16 | 2 | 15% discount |
| TP00834 | 0.6513 | High | 10 | 2 | Free add-on |
| TP00447 | 0.4435 | High | 1 | 0 | Free add-on |
| TP02113 | 0.7454 | High | 50 | 3 | Setup call |
## Limitations and Next Steps
**Limitations**
1. **Synthetic data.** All data is generated by `generate_data.py`; real subscribers behave less cleanly, and the strong signals (support calls, failed recharges, tenure) were put there by the generator.
2. **A single time window.** Features are as of 2026-03-31 and churn is April 2026 only, so there is no check across periods and no test of drift or seasonality.
3. **A deterministic mock instead of a real model.** The classifier, extraction and RAG answers come from `mock_llm.py`, which follows simple rules, so accuracy and retry counts say little about a real language model. The `LLM_MODE=live` switch exists but was never run against a real endpoint.
4. **The priority list uses test-set subscribers whose outcome is already known.** It illustrates the method (12 of 15 churned) and is not a forward-looking evaluation.
5. **The retrieval threshold has a thin margin.** The window between the answerable and unanswerable similarities is only about 0.03 wide, and at chunk size 200 the ranges overlap, so a different embedding build could flip a borderline question.
6. **The cost-optimal alert threshold is flat.** The validation cost curve changes little between neighbouring thresholds, and the INR 1,200 and INR 300 costs are assumptions from the brief; the offer is assumed to work if sent.

**Next steps.** Validate on a later period (train on earlier months, test on the following one); calibrate the churn probabilities; run a controlled trial of the retention offers to measure real uplift; evaluate the copilot with a real language model through the live switch and a larger question set; monitor the `manual_review` rate and the retrieval similarity in production.
