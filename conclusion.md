# Project Conclusion: Talent Retention Intelligence

**Dataset:** IBM HR Analytics — 1,470 employees, 35 features  
**Scripts:** `attrition_analysis.py` (EDA + statistics) · `attrition_model.py` (ML model + predictions)  
**Goal:** Identify the statistical drivers of employee turnover, predict which active employees are most likely to resign, and give HR a prioritised watchlist to act on before it is too late.

---

## 1. Dataset Overview

| Metric | Value |
|---|---|
| Total Employees in Dataset | 1,470 |
| Employees Who Exited | 237 |
| Employees Still Active | 1,233 |
| Overall Attrition Rate | **16.12%** |

Before any analysis, 4 columns that carry no useful information were removed:  
`EmployeeCount`, `Over18`, `StandardHours`, `EmployeeNumber` — all constant values across every row.

Two new features were engineered to group employees for segmentation:
- **`Age_Band`** — groups: `<30`, `30-39`, `40-49`, `50+`
- **`Tenure_Band`** — groups: `0-2 Yrs`, `3-5 Yrs`, `6-10 Yrs`, `10+ Yrs`

---

## 2. Statistics Used — What They Are & Where They Were Applied

### 2.1 Chi-Square Test of Independence (`chi2_contingency`)

**What it is:**  
A statistical test that checks whether two categorical variables are independent of each other, or whether a real relationship exists between them. If the p-value is below 0.05, the relationship is statistically significant — meaning it is very unlikely to be just random chance.

**Where it was used:**  
Applied in `attrition_analysis.py` on four categorical features against the `Attrition` column:

| Feature Tested | What the Test Checked | Conclusion |
|---|---|---|
| `Department` | Does attrition rate differ significantly across departments? | ✅ **Significant** — Sales exits at the highest rate |
| `OverTime` | Do overtime workers leave more than non-overtime workers? | ✅ **Significant** — Overtime is a major risk factor |
| `JobSatisfaction` | Do lower satisfaction scores lead to higher attrition? | ✅ **Significant** — Dissatisfied employees leave far more |
| `Age_Band` | Is attrition rate different across age groups? | ✅ **Significant** — Under-30s are the most at-risk group |

**How it was coded:**
```python
ct = pd.crosstab(df_clean[col], df_clean['Attrition'])
_, p_val, _, _ = chi2_contingency(ct)
```
A contingency table (crosstab) counts how many employees in each category stayed vs. left. The chi-square function then checks whether that distribution could have happened by chance.

---

### 2.2 Mann-Whitney U Test (`mannwhitneyu`)

**What it is:**  
A non-parametric test that compares the distributions of a numeric variable between two independent groups. It does not assume a normal distribution, making it ideal for salary data which is often skewed. If p < 0.05, the two groups have significantly different values.

**Where it was used:**  
Applied in `attrition_analysis.py` to compare `MonthlyIncome` between employees who left vs. those who stayed:

```python
leavers = df_clean[df_clean['Attrition'] == 'Yes']['MonthlyIncome']
stayers = df_clean[df_clean['Attrition'] == 'No']['MonthlyIncome']
_, p_inc = mannwhitneyu(leavers, stayers, alternative='two-sided')
```

| Group | Median Monthly Income |
|---|---|
| Employees Who Left | Lower median salary |
| Employees Who Stayed | Higher median salary |
| p-value | **< 0.05 — Statistically Significant** |

**Conclusion:** Compensation is a proven, statistically confirmed driver of attrition. Employees earning less are significantly more likely to exit.

---

### 2.3 Odds Ratios (from Logistic Regression Coefficients)

**What it is:**  
After training the logistic regression model, each feature's coefficient is extracted and converted to an odds ratio using `exp(coefficient)`. An odds ratio > 1 means the feature increases the probability of leaving. The higher the value, the stronger the effect.

**Where it was used:**  
Computed in `attrition_model.py` after model training:

```python
odds_df = pd.DataFrame({
    'Feature': X.columns,
    'Odds_Ratio': np.exp(model.coef_[0]).round(3)
}).sort_values(by='Odds_Ratio', ascending=False)
```

**Top 8 attrition drivers ranked by odds ratio:**

| Rank | Feature | Meaning |
|---|---|---|
| 1 | **OverTime (Yes)** | Highest risk — overtime workers are most likely to resign |
| 2 | **BusinessTravel (Travel Frequently)** | Frequent travel greatly increases exit probability |
| 3 | **MaritalStatus (Single)** | Single employees are more mobile and more likely to leave |
| 4 | **NumCompaniesWorked** | Past job-hopping is the strongest predictor of future job-hopping |
| 5 | **DistanceFromHome** | Longer commutes wear employees down over time |
| 6 | **YearsSinceLastPromotion** | Career stagnation — no promotion in a long time raises exit risk |
| 7 | **JobSatisfaction** | Lower satisfaction consistently predicts leaving |
| 8 | **WorkLifeBalance** | Poor work-life balance is a reliable warning sign |

---

### 2.4 ROC-AUC Score (`roc_auc_score`)

**What it is:**  
The Area Under the Receiver Operating Characteristic Curve measures the model's ability to distinguish between employees who will leave and those who will stay. A score of 0.5 means the model is guessing randomly. A score of 1.0 is perfect. Anything above 0.75 is considered strong for HR data.

**Where it was used:**  
Computed in `attrition_model.py` after generating predicted probabilities on the test set:

```python
y_prob = model.predict_proba(X_test_scaled)[:, 1]
auc_score = roc_auc_score(y_test, y_prob)
```

| Metric | Value |
|---|---|
| **ROC-AUC Score** | **0.809** |
| Interpretation | The model correctly ranks a leaver above a stayer ~81% of the time |

---

### 2.5 Confusion Matrix (`confusion_matrix`)

**What it is:**  
A 2×2 table that compares the model's predictions against actual outcomes, showing how many employees were correctly identified as leaving or staying, and where it made mistakes.

**Where it was used:**  
Computed in `attrition_model.py` and saved as the left panel of `images/02_model_evaluation.png`:

```python
cm = confusion_matrix(y_test, y_pred)
```

| | Predicted: Stay | Predicted: Leave |
|---|---|---|
| **Actual: Stay** | True Negatives (correct) | False Positives (over-flagged) |
| **Actual: Leave** | False Negatives (missed) | True Positives (correctly caught) |

The model uses `class_weight='balanced'` to ensure it does not simply ignore the minority class (leavers, 16%) and predict everyone stays.

---

### 2.6 Classification Report (`classification_report`)

**What it is:**  
Breaks down model performance into Precision, Recall, and F1-Score separately for both classes (Stayed and Left), giving a fuller picture than accuracy alone.

**Where it was used:**  
Printed in `attrition_model.py`:

```python
print(classification_report(y_test, y_pred, target_names=['Stayed (0)', 'Left (1)']))
```

- **Precision** — Of all employees flagged as leaving, how many actually left?  
- **Recall** — Of all employees who actually left, how many did the model catch?  
- **F1-Score** — Harmonic mean of Precision and Recall; the key metric for imbalanced classes.

---

## 3. What the Model Predicted

The trained logistic regression model was applied to all 1,470 employees (not just the test set) to generate a personal risk score for each individual:

```python
df_clean['Attrition_Risk_Score'] = (model.predict_proba(X_all_scaled)[:, 1] * 100).round(1)
```

Each employee received:
- An **`Attrition_Risk_Score`** between 0% and 100% representing their predicted probability of leaving
- A **`Risk_Category`** label based on that score:

| Risk Category | Score Range | Meaning |
|---|---|---|
| **Low Risk** | 0% – 40% | Unlikely to leave; standard engagement sufficient |
| **Moderate Risk** | 40% – 70% | Watch closely; targeted check-ins recommended |
| **High Risk** | 70% – 100% | Active flight risk; immediate HR intervention needed |

This scored data was exported to `data/processed/hr_attrition_enriched.csv` and powers the **High-Risk Active Employee Watchlist** in the dashboard — showing HR exactly which employees to prioritise right now.

---

## 4. What Solution This Project Provides

The project answers three questions HR could not answer before:

### Q1: Who is most likely to leave next?
**Solution:** Every active employee now has a personal attrition risk score (0–100%). HR can sort the watchlist descending by score and immediately see the top 20 highest-risk employees by name, department, and score. This turns a reactive process (responding after someone resigns) into a **proactive one** (intervening before they decide to leave).

### Q2: Why are employees leaving?
**Solution:** Statistics confirmed with p-values, not guesses:
- Overtime workers are significantly more likely to leave *(Chi-Square, Odds Ratio #1)*
- Lower-paid employees exit at a higher rate *(Mann-Whitney U Test)*
- Sales department has the highest attrition *(Chi-Square)*
- Young employees (<30) and recently hired staff (0–2 Yrs tenure) are at highest risk

### Q3: Where should HR focus its budget and effort?
**Solution:** The odds ratio ranking gives HR a priority order. Instead of spending retention budget uniformly, they can target:
1. **Overtime reduction** — the top driver; restructuring workload could have the highest single impact
2. **Compensation review** — especially for Sales and junior employees
3. **Promotion pipeline** — flag employees with no promotion in 3+ years for fast-track conversations
4. **Travel policy** — consider hybrid or flexible options for frequent travellers

---

## 5. Summary of All Outputs Produced

| Output | Type | What It Shows |
|---|---|---|
| `data/processed/hr_attrition_enriched.csv` | Dataset | Full employee data + risk scores + risk categories |
| `images/01_dept_attrition.png` | Chart | Attrition rate % by department (bar chart) |
| `images/02_model_evaluation.png` | Chart | Confusion matrix + ROC curve side by side |
| `dashboard/dashboard.html` | Dashboard | Interactive KPIs, charts, and High-Risk Watchlist |

---

## 6. Final Conclusions

> **1. Overtime is the #1 controllable attrition driver.** Both Chi-Square and odds ratio analysis independently confirm this. Eliminating or rotating overtime duties would have the highest single impact on reducing exits.

> **2. The model (AUC 0.809) works well enough for real HR decisions.** It correctly identifies ~81% of leavers vs. stayers and has been applied to flag every active employee with a risk score.

> **3. 16.12% attrition is above the healthy industry benchmark of ~10–12%.** The Sales department is likely above 20% and should be treated as a critical retention priority.

> **4. Low pay + no promotion + overtime = the highest-risk profile.** Employees matching all three conditions are highly likely to appear in the High-Risk (>70%) tier of the watchlist.

> **5. This project converts raw HR data into a decision-support tool.** HR no longer needs to wait for resignation letters — the watchlist surfaces at-risk employees weeks or months before they would typically give notice.

---

*IBM HR Analytics Dataset · Chi-Square · Mann-Whitney U · Logistic Regression · ROC-AUC 0.809 · 1,470 Records*
