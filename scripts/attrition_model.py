import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

# 1. Load & Clean Data
df = pd.read_csv('../data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv')
cols_to_drop = ['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber']
df_clean = df.drop(columns=cols_to_drop).copy()
df_clean['Attrition_Flag'] = df_clean['Attrition'].map({'Yes': 1, 'No': 0})

# Feature Engineering for Dashboard Bands
df_clean['Age_Band'] = pd.cut(df_clean['Age'], bins=[17, 29, 39, 49, 65], labels=['<30', '30-39', '40-49', '50+'])
df_clean['Tenure_Band'] = pd.cut(df_clean['YearsAtCompany'], bins=[-1, 2, 5, 10, 45], labels=['0-2 Yrs', '3-5 Yrs', '6-10 Yrs', '10+ Yrs'])

# 2. Select Key Predictors
features = [
    'Age', 'MonthlyIncome', 'YearsAtCompany', 'YearsSinceLastPromotion',
    'DistanceFromHome', 'JobSatisfaction', 'EnvironmentSatisfaction',
    'RelationshipSatisfaction', 'WorkLifeBalance', 'NumCompaniesWorked',
    'OverTime', 'Department', 'BusinessTravel', 'MaritalStatus'
]

X = pd.get_dummies(df_clean[features], drop_first=True, dtype=int)
y = df_clean['Attrition_Flag']

# 3. Stratified 80/20 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 4. Scale Numeric Features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train Balanced Logistic Regression
model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

# 6. Evaluate Model
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]
auc_score = roc_auc_score(y_test, y_prob)

print("--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred, target_names=['Stayed (0)', 'Left (1)']))
print(f"ROC-AUC Score: {auc_score:.3f}")

# 7. Extract Top Odds Ratios
odds_df = pd.DataFrame({
    'Feature': X.columns,
    'Odds_Ratio': np.exp(model.coef_[0]).round(3)
}).sort_values(by='Odds_Ratio', ascending=False)
print("\n--- TOP ATTRITION DRIVERS (ODDS RATIOS) ---")
print(odds_df.head(8).to_string(index=False))

# 8. Plot Confusion Matrix & ROC Curve
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Pred Stay', 'Pred Leave'], yticklabels=['Actual Stay', 'Actual Leave'])
axes[0].set_title('Confusion Matrix', fontweight='bold')

fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[1].plot(fpr, tpr, color='#dd8452', lw=2.5, label=f'Logistic Regression (AUC = {auc_score:.3f})')
axes[1].plot([0, 1], [0, 1], color='navy', lw=1.2, linestyle='--')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('ROC Curve', fontweight='bold')
axes[1].legend(loc='lower right')

plt.tight_layout()
plt.savefig('../images/02_model_evaluation.png', dpi=300)
print("Saved images/02_model_evaluation.png successfully.")

# 9. Score All Employees & Export Enriched CSV for Dashboard
X_all_scaled = scaler.transform(X)
df_clean['Attrition_Risk_Score'] = (model.predict_proba(X_all_scaled)[:, 1] * 100).round(1)
df_clean['Risk_Category'] = pd.cut(
    df_clean['Attrition_Risk_Score'],
    bins=[-1, 40, 70, 100],
    labels=['Low Risk (<40%)', 'Moderate Risk (40-70%)', 'High Risk (>70%)']
)
df_clean.to_csv('../data/processed/hr_attrition_enriched.csv', index=False)
print("Exported data/processed/hr_attrition_enriched.csv successfully.")