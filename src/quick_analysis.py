"""Quick analysis script to extract real numbers for the notebook."""
import sys
sys.path.insert(0, 'src')

import numpy as np
import pandas as pd
from datetime import date
from analytics import (
    compute_dau, compute_mau, compute_retention_cohorts,
    compute_arpu, compute_arpdau, whale_analysis,
    label_churned, build_churn_features, train_churn_model,
    simulate_ab_test
)

np.random.seed(42)

# Load data
users     = pd.read_csv('data/users.csv',       parse_dates=['signup_date'])
sessions  = pd.read_csv('data/sessions.csv',    parse_dates=['session_date'])
purchases = pd.read_csv('data/purchases.csv',   parse_dates=['purchase_date'])
levels    = pd.read_csv('data/level_events.csv',parse_dates=['event_date'])

print("=== DATASET STATS ===")
print(f"Users:     {len(users):,}")
print(f"Sessions:  {len(sessions):,}")
print(f"Purchases: {len(purchases):,}")
print(f"Level events: {len(levels):,}")

print("\n=== DAU/MAU ===")
dau = compute_dau(sessions)
mau = compute_mau(sessions)
print(f"Avg DAU: {dau.mean():.0f}")
print(f"Avg MAU: {mau.mean():.0f}")
print(f"Peak DAU: {dau.max():.0f} on {dau.idxmax()}")
stickiness = (dau / mau).mean()
print(f"Avg Stickiness (DAU/MAU): {stickiness:.3f}")

print("\n=== RETENTION ===")
retention = compute_retention_cohorts(users, sessions)
print(retention[['D1','D7','D30']].to_string())
print(f"\nOverall D1:  {retention['D1'].mean():.1%}")
print(f"Overall D7:  {retention['D7'].mean():.1%}")
print(f"Overall D30: {retention['D30'].mean():.1%}")

# platform split D7
ios_users = users[users['platform']=='iOS']['user_id']
and_users = users[users['platform']=='Android']['user_id']
ios_sess  = sessions[sessions['user_id'].isin(ios_users)]
and_sess  = sessions[sessions['user_id'].isin(and_users)]
ios_ret   = compute_retention_cohorts(users[users['platform']=='iOS'], ios_sess)
and_ret   = compute_retention_cohorts(users[users['platform']=='Android'], and_sess)
print(f"\niOS D7:     {ios_ret['D7'].mean():.1%}")
print(f"Android D7: {and_ret['D7'].mean():.1%}")

print("\n=== MONETISATION ===")
arpu   = compute_arpu(users, purchases)
arpdau = compute_arpdau(sessions, purchases)
paying = purchases['user_id'].nunique()
pct_paying = paying / len(users) * 100
total_rev  = purchases['amount'].sum()
print(f"Total Revenue:  ${total_rev:,.2f}")
print(f"ARPU:           ${arpu:.2f}")
print(f"ARPDAU:         ${arpdau:.4f}")
print(f"% Paying Users: {pct_paying:.1f}%")

whales = whale_analysis(users, purchases, 0.95)
print(f"\nWhale stats:")
for k,v in whales.items():
    print(f"  {k}: {v}")

print("\n=== CHURN ===")
users_labeled = label_churned(users, sessions, date(2024,3,31))
print(f"Churn rate: {users_labeled['churned'].mean():.1%}")
print(f"N labeled:  {len(users_labeled):,}")

features = build_churn_features(users_labeled, sessions, purchases)
print(f"Features shape: {features.shape}")
model, scaler, X_test, y_test, feat_cols, auc, report = train_churn_model(features)
print(f"AUC: {auc:.3f}")
print(f"Accuracy: {report['accuracy']:.3f}")
coefs = dict(zip(feat_cols, model.coef_[0]))
print("Coefficients:", coefs)
top_feat = max(coefs, key=lambda k: abs(coefs[k]))
print(f"Top feature: {top_feat} (coef={coefs[top_feat]:.3f})")

print("\n=== A/B TEST ===")
ab = simulate_ab_test(users, sessions, lift=0.08)
for k,v in ab.items():
    if isinstance(v, float):
        print(f"  {k}: {v:.4f}")
    else:
        print(f"  {k}: {v}")
