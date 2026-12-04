import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu

# 1. Load & Clean Data
df = pd.read_csv('../data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv')
cols_to_drop = ['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber']
df_clean = df.drop(columns=cols_to_drop).copy()
df_clean['Attrition_Flag'] = df_clean['Attrition'].map({'Yes': 1, 'No': 0})

# 2. Feature Engineering (Bands for Dashboard)
df_clean['Age_Band'] = pd.cut(df_clean['Age'], bins=[17, 29, 39, 49, 65], labels=['<30', '30-39', '40-49', '50+'])
df_clean['Tenure_Band'] = pd.cut(df_clean['YearsAtCompany'], bins=[-1, 2, 5, 10, 45], labels=['0-2 Yrs', '3-5 Yrs', '6-10 Yrs', '10+ Yrs'])

print(f"Total Employees: {len(df_clean)} | Exited: {df_clean['Attrition_Flag'].sum()} | Rate: {df_clean['Attrition_Flag'].mean():.2%}")

# 3. Statistical Hypothesis Tests
for col in ['Department', 'OverTime', 'JobSatisfaction', 'Age_Band']:
    ct = pd.crosstab(df_clean[col], df_clean['Attrition'])
    _, p_val, _, _ = chi2_contingency(ct)
    print(f"Chi-Square {col:16s} -> p-value: {p_val:.4e}")

leavers = df_clean[df_clean['Attrition'] == 'Yes']['MonthlyIncome']
stayers = df_clean[df_clean['Attrition'] == 'No']['MonthlyIncome']
_, p_inc = mannwhitneyu(leavers, stayers, alternative='two-sided')
print(f"Mann-Whitney MonthlyIncome -> p-value: {p_inc:.4e} (Leaver Median: ${leavers.median():,.0f} vs Stayer: ${stayers.median():,.0f})")

# 4. Generate EDA Chart
plt.figure(figsize=(8, 5))
dept_rate = df_clean.groupby('Department')['Attrition_Flag'].mean().sort_values(ascending=False) * 100
sns.barplot(x=dept_rate.index, y=dept_rate.values,
            hue=dept_rate.index, palette='Blues_r', legend=False)
plt.title('Employee Attrition Rate (%) by Department', fontweight='bold')
plt.ylabel('Attrition Rate (%)')
plt.savefig('../images/01_dept_attrition.png', dpi=300, bbox_inches='tight')
print("Saved images/01_dept_attrition.png successfully.")