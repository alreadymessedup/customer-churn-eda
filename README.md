# Customer Churn: Data Quality Audit & Exploratory Analysis

**Dataset:** `customer_churn_sample.csv` (synthetic; 15 customers × 11 columns)
**Tools:** Python (pandas, matplotlib). Reproduce everything with `python analysis.py`.

## Files in this folder
| File | Purpose |
|---|---|
| `raw_customer_churn_sample.csv` | Original, untouched data |
| `analysis.py` | Full pipeline: profile → clean → validate → EDA → charts |
| `clean_customer_churn.csv` | Cleaned dataset (+ 3 derived columns) |
| `data_dictionary.csv` | Column definitions, types, validation rules |
| `validation_checks.csv` | Results of the 11 validation checks |
| `outlier_report.csv`, `segment_churn_rates.md`, `numeric_by_churn.csv` | Supporting tables |
| `charts/` | 5 charts referenced below |

---

## 1. Data profile

| Column | Type | Missing | Notes |
|---|---|---|---|
| CustomerID | string | 0 | 15 unique IDs, format `CUST-####` |
| Gender | category | 0 | Female 8, Male 7 |
| Age | int | 0 | 23–60, mean 39.1 |
| TenureMonths | int | 0 | 2–48, mean 18.8 |
| SubscriptionType | category | 0 | Basic 7, Pro 4, Enterprise 4 |
| MonthlyCharges | float | 0 | 49.99 / 79.99 / 149.99 (one fixed price per tier) |
| TotalCharges | float | 0 | 99.98–7,199.52 |
| ContractType | category | 0 | Month-to-Month 7, One Year 4, Two Year 4 |
| SupportTickets | int | 0 | 0–6, mean 2.5 |
| PaymentMethod | category | 0 | Credit Card 6, UPI 4, Bank Transfer 3, Debit Card 2 |
| Churn | category | 0 | Yes 7 (46.7%), No 8 |

- **Missing values:** none in any column.
- **Duplicates:** 0 duplicate rows, 0 duplicate CustomerIDs.
- **Outliers:** IQR (1.5×) check on all 5 numeric columns found **none**. The widest spreads (TotalCharges, MonthlyCharges) are legitimate, explained by tenure and subscription tier.

## 2. Cleaning decisions & assumptions

The data was already in good shape, so cleaning was mostly **defensive** (standardising and verifying), not repair:

1. **Trimmed whitespace** and standardised casing on text columns (`Gender`, `Churn`). No values changed, but this protects against dirty future loads.
2. **Dropped exact duplicate rows**: 0 removed.
3. **No imputation**: nothing was missing, so no values were invented.
4. **No outliers removed**: none detected, and high-value Enterprise customers are real, not errors.
5. **Added derived columns:** `ChurnFlag` (0/1), `AgeGroup`, `TenureBand` to make analysis easier.
6. **Assumption:** `TotalCharges` should equal `TenureMonths × MonthlyCharges` (no discounts/price changes). This held for every row.

### Validation checks (all 11 passed)
No missing values · unique IDs · ID format · Age 18–100 · Tenure > 0 · charges > 0 · tickets ≥ 0 · TotalCharges = Tenure × Monthly (max diff 0.00) · Churn is only Yes/No · one price per tier · categories within expected sets.

## 3. Summary statistics

| Metric | Mean | Median | Min | Max |
|---|---|---|---|---|
| Age | 39.1 | 38 | 23 | 60 |
| TenureMonths | 18.8 | 15 | 2 | 48 |
| MonthlyCharges | 84.66 | 79.99 | 49.99 | 149.99 |
| TotalCharges | 2,088.48 | 1,099.78 | 99.98 | 7,199.52 |
| SupportTickets | 2.53 | 2 | 0 | 6 |

**Overall churn rate: 46.7% (7 of 15).**

Churned vs retained (means):

| | Age | Tenure | Monthly | Total | Tickets |
|---|---|---|---|---|---|
| Retained | 46.6 | 29.1 | 107.49 | 3,527 | 1.0 |
| Churned | 30.4 | 7.0 | 58.56 | 444 | 4.3 |

## 4. Distributions & patterns

![Distributions](charts/01_distributions.png)
![By churn](charts/02_boxplots_by_churn.png)
![Churn by category](charts/03_churn_by_category.png)
![Tickets](charts/04_churn_by_tickets.png)
![Correlation](charts/05_correlation.png)

Key observations:
- **Contract type is the sharpest divider:** all 7 Month-to-Month customers churned; none of the 8 on One/Two Year contracts did.
- **Support tickets:** every customer with 3+ tickets churned; every customer with ≤2 stayed (correlation with churn +0.88, the strongest).
- **Tenure:** all customers with ≤12 months churned; none with 25+ months did (correlation −0.80).
- **Plan:** Basic churned 71%, Pro 50%, Enterprise 0%.
- **Age:** all four customers under 30 churned; no one 45+ did.
- **Payment:** UPI (75%) and Debit Card (100%, n=2) churn more than Bank Transfer (0%).
- **Gender:** little difference (F 50% vs M 43%).

## 5. Caveats (important)

- **Tiny sample (n = 15).** Percentages like "100%" or "0%" can swing massively with one customer. These are *patterns worth testing*, not conclusions.
- **Variables overlap.** Month-to-Month, Basic plan, short tenure, and high tickets tend to occur together, so we cannot tell which one *drives* churn. Correlation ≠ causation.
- **The data looks synthetic and unusually clean/separable**, so real-world data would need more cleaning and show messier relationships.
- Tenure and TotalCharges are mechanically linked (TotalCharges = Tenure × Monthly), so they carry redundant information.

## 6. Suggested next steps
Test on a larger dataset; build a simple model (e.g. logistic regression) to separate overlapping effects; investigate why high ticket volume precedes churn; target Month-to-Month and early-tenure customers with retention offers.
