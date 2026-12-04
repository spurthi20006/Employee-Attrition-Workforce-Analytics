# Project Plan: Employee Attrition & Workforce Analytics

## 1. Objective
Identify statistical drivers of employee turnover and predict active flight-risk employees using the IBM HR Analytics dataset (`1,470` records, `35` features) to guide proactive HR retention strategies.

## 2. Architecture & Workflow
- **Phase 1 — Data Cleaning & Statistical Analysis (`attrition_analysis.py`):**
  - Remove zero-variance columns (`EmployeeCount`, `Over18`, `StandardHours`, `EmployeeNumber`).
  - Engineer `Age_Band` and `Tenure_Band` features; export `hr_attrition_enriched.csv`.
  - Validate key drivers via Chi-Square and Mann-Whitney U tests (`OverTime`, `MonthlyIncome`, `BusinessTravel`, `Department`).
- **Phase 2 — Predictive Modeling (`attrition_model.py`):**
  - Train a class-balanced Logistic Regression classifier on a stratified 80/20 split (`0.809` ROC-AUC).
  - Generate `Attrition_Risk_Score` and `Risk_Category` for every employee.
- **Phase 3 — Interactive Visualization (`dashboard.html` & Power BI):**
  - Build KPI cards (`1,470` Total, `1,233` Active, `237` Exited, `16.12%` Attrition Rate), departmental/overtime breakdowns, and a High-Risk Active Employee Watchlist (`>70%` risk).
- **Phase 4 — Documentation & Reporting:**
  - Document findings in `Analysis.md` and `README.md`, publish code to GitHub, and deliver a 7-slide executive PowerPoint presentation.