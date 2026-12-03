# Employee Attrition & Workforce Analytics

## Problem Statement

High employee attrition (**16.12% baseline turnover**, or **237 out of 1,470 employees**) creates significant hiring costs, workflow disruptions, and institutional knowledge loss. The core challenge is a reactive HR process — the organization only finds out an employee is unhappy *after* they hand in their resignation letter, forcing the company to spend heavily on recruiting, onboarding, and lost productivity. Currently, HR lacks visibility into which workforce segments are driving departures and cannot identify active employees at high risk of leaving before they resign.

## Project Objective

Build an end-to-end **Workforce Analytics and Predictive Retention** pipeline that:

- **Diagnoses Root Causes:** Uses statistical testing (Chi-Square & Mann-Whitney U) to pinpoint high-risk departments, overtime burnout, and compensation gaps.
- **Predicts Flight Risk:** Uses a Logistic Regression model (**0.809 ROC-AUC**) to score every active employee's probability of leaving.
- **Enables Proactive Action:** Delivers an interactive Power BI dashboard with a **High-Risk Active Employee Watchlist** so HR can intervene with targeted retention strategies before resignations occur.

## Dataset

- **Source:** IBM HR Analytics Employee Attrition & Performance (`1,470` employees, `35` features)
- **Baseline KPIs:** `1,233` Active Employees | `237` Exited Employees | `16.12%` Attrition Rate

## Key Statistical & Predictive Findings

- **OverTime (`p = 8.16e-21`, Odds Ratio = `1.99x`):** Employees working overtime are nearly twice as likely to leave.
- **Frequent Business Travel (Odds Ratio = `1.95x`):** High travel frequency strongly increases voluntary turnover.
- **Compensation Gap (`p = 2.95e-14`):** Median monthly income for leavers (`$3,202`) is significantly lower than stayers (`$5,204`).
- **Model Performance:** Balanced Logistic Regression achieved an **ROC-AUC score of `0.809`** and generated employee-level risk scores in `hr_attrition_enriched.csv`.

## Repository Contents

- `attrition_analysis.py` — Data cleaning, feature engineering, Chi-Square & Mann-Whitney U tests, and department EDA chart (`01_dept_attrition.png`).
- `attrition_model.py` — Stratified train/test split, balanced Logistic Regression, Odds Ratio extraction, ROC curve (`02_model_evaluation.png`), and risk scoring export.
- `hr_attrition_enriched.csv` — Cleaned dataset enriched with `Age_Band`, `Tenure_Band`, `Attrition_Risk_Score`, and `Risk_Category`.
