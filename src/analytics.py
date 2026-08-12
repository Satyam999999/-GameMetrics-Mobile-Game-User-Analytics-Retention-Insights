"""
analytics.py
------------
Reusable analytics functions used by the main notebook.
Keeping logic here keeps the notebook clean and each function individually testable.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler


# ─── DAU / MAU ──────────────────────────────────────────────────────────────

def compute_dau(sessions: pd.DataFrame) -> pd.Series:
    """Daily Active Users: unique user_ids per calendar date."""
    return sessions.groupby("session_date")["user_id"].nunique().rename("DAU")


def compute_mau(sessions: pd.DataFrame) -> pd.Series:
    """
    Monthly Active Users: for each date, count unique users who were active
    in the trailing 28-day window (industry standard definition).
    """
    sessions = sessions.copy()
    sessions["session_date"] = pd.to_datetime(sessions["session_date"])
    dates = sorted(sessions["session_date"].unique())
    mau = {}
    for d in dates:
        window_start = d - pd.Timedelta(days=27)
        mask = (sessions["session_date"] >= window_start) & (sessions["session_date"] <= d)
        mau[d] = sessions.loc[mask, "user_id"].nunique()
    return pd.Series(mau, name="MAU")


# ─── RETENTION ──────────────────────────────────────────────────────────────

def compute_retention_cohorts(
    users: pd.DataFrame,
    sessions: pd.DataFrame,
    day_targets: list = [1, 7, 30],
) -> pd.DataFrame:
    """
    Cohort-based retention.

    For each signup-week cohort, compute how many users returned on
    exactly day N after signup (±1 day tolerance for day 1, ±3 for day 7,
    ±5 for day 30 to match industry measurement conventions).

    Returns a DataFrame indexed by cohort_week with columns D1, D7, D30
    expressed as retention rates (0–1).
    """
    users  = users.copy()
    users["signup_date"] = pd.to_datetime(users["signup_date"])
    users["cohort_week"] = users["signup_date"].dt.to_period("W")

    sessions = sessions.copy()
    sessions["session_date"] = pd.to_datetime(sessions["session_date"])

    # merge so each session knows the user's signup date & cohort
    merged = sessions.merge(users[["user_id", "signup_date", "cohort_week"]],
                            on="user_id")
    merged["days_since_signup"] = (
        merged["session_date"] - merged["signup_date"]
    ).dt.days

    tolerances = {1: 1, 7: 3, 30: 5}

    results = []
    for cohort, grp in merged.groupby("cohort_week"):
        cohort_users = users[users["cohort_week"] == cohort]["user_id"].nunique()
        row = {"cohort_week": str(cohort), "cohort_size": cohort_users}
        for d in day_targets:
            tol  = tolerances.get(d, 3)
            mask = grp["days_since_signup"].between(d - tol, d + tol)
            retained = grp.loc[mask, "user_id"].nunique()
            row[f"D{d}"] = retained / cohort_users if cohort_users else np.nan
        results.append(row)

    return pd.DataFrame(results).set_index("cohort_week")


# ─── MONETISATION ───────────────────────────────────────────────────────────

def compute_arpu(users: pd.DataFrame, purchases: pd.DataFrame) -> float:
    """Average Revenue Per User (all users, paying or not)."""
    total_rev = purchases["amount"].sum()
    return total_rev / len(users)


def compute_arpdau(sessions: pd.DataFrame, purchases: pd.DataFrame) -> float:
    """
    Average Revenue Per Daily Active User.
    Revenue / total DAU-days (sum of unique user-day pairs).
    """
    total_rev  = purchases["amount"].sum()
    dau_days   = sessions.groupby(["session_date", "user_id"]).ngroups
    return total_rev / dau_days if dau_days else 0.0


def whale_analysis(users: pd.DataFrame, purchases: pd.DataFrame,
                   whale_percentile: float = 0.95) -> dict:
    """
    Identify 'whale' users (top X % by total spend) and compute their
    share of total revenue — the Pareto check.
    """
    user_rev = purchases.groupby("user_id")["amount"].sum().reset_index()
    user_rev = user_rev.rename(columns={"amount": "total_spend"})
    user_rev = user_rev.sort_values("total_spend", ascending=False)

    threshold = user_rev["total_spend"].quantile(whale_percentile)
    whales    = user_rev[user_rev["total_spend"] >= threshold]
    total_rev = user_rev["total_spend"].sum()

    return {
        "whale_user_count":    len(whales),
        "whale_pct_of_payers": len(whales) / len(user_rev) * 100,
        "whale_revenue":       whales["total_spend"].sum(),
        "whale_revenue_pct":   whales["total_spend"].sum() / total_rev * 100,
        "total_revenue":       total_rev,
        "threshold_spend":     threshold,
    }


# ─── CHURN ──────────────────────────────────────────────────────────────────

def label_churned(users: pd.DataFrame, sessions: pd.DataFrame,
                  sim_end: "date", churn_window_days: int = 14) -> pd.DataFrame:
    """
    Mark a user as churned=1 if they had NO session in the last
    `churn_window_days` of the simulation, AND they signed up at least
    `churn_window_days + 7` days before sim_end (so they had time to churn).
    """
    sim_end = pd.Timestamp(sim_end)
    churn_cutoff = sim_end - pd.Timedelta(days=churn_window_days)
    min_signup   = sim_end - pd.Timedelta(days=churn_window_days + 7)

    sessions = sessions.copy()
    sessions["session_date"] = pd.to_datetime(sessions["session_date"])

    last_seen = sessions.groupby("user_id")["session_date"].max().reset_index()
    last_seen.columns = ["user_id", "last_session"]

    users = users.copy()
    users["signup_date"] = pd.to_datetime(users["signup_date"])
    users = users[users["signup_date"] <= min_signup]

    users = users.merge(last_seen, on="user_id", how="left")
    users["churned"] = (
        (users["last_session"].isna()) |
        (users["last_session"] < churn_cutoff)
    ).astype(int)
    return users


def build_churn_features(users_labeled: pd.DataFrame,
                         sessions: pd.DataFrame,
                         purchases: pd.DataFrame) -> pd.DataFrame:
    """
    Early-behaviour features (first 3 days post-signup):
      - sessions_d3   : sessions in first 3 days
      - avg_len_d3    : avg session length in first 3 days
      - purchased_d3  : 1 if made any purchase in first 3 days
      - platform_ios  : 1 if iOS
    """
    sessions  = sessions.copy()
    sessions["session_date"] = pd.to_datetime(sessions["session_date"])
    purchases = purchases.copy()
    purchases["purchase_date"] = pd.to_datetime(purchases["purchase_date"])
    users_labeled = users_labeled.copy()
    users_labeled["signup_date"] = pd.to_datetime(users_labeled["signup_date"])

    feat_rows = []
    for _, u in users_labeled.iterrows():
        uid     = u["user_id"]
        d3_end  = u["signup_date"] + pd.Timedelta(days=3)

        s_mask  = (sessions["user_id"] == uid) & (sessions["session_date"] <= d3_end)
        p_mask  = (purchases["user_id"] == uid) & (purchases["purchase_date"] <= d3_end)

        s3   = sessions[s_mask]
        feat_rows.append({
            "user_id":       uid,
            "sessions_d3":   len(s3),
            "avg_len_d3":    s3["session_length_min"].mean() if len(s3) else 0.0,
            "purchased_d3":  int(purchases[p_mask]["purchase_id"].count() > 0)
                             if "purchase_id" in purchases.columns else 0,
            "platform_ios":  int(u["platform"] == "iOS"),
            "churned":       u["churned"],
        })

    return pd.DataFrame(feat_rows)


def train_churn_model(features_df: pd.DataFrame, model_type: str = "logistic"):
    """
    Train a logistic regression or decision tree churn model.
    Returns (model, scaler, X_test, y_test, feature_names, report_dict).
    """
    feature_cols = ["sessions_d3", "avg_len_d3", "purchased_d3", "platform_ios"]
    X = features_df[feature_cols].values
    y = features_df["churned"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    if model_type == "logistic":
        model = LogisticRegression(random_state=42, max_iter=1000)
    else:
        model = DecisionTreeClassifier(max_depth=4, random_state=42)

    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc     = roc_auc_score(y_test, y_proba)

    report = classification_report(y_test, y_pred, output_dict=True)

    return model, scaler, X_test, y_test, feature_cols, auc, report


# ─── A/B TEST ────────────────────────────────────────────────────────────────

def simulate_ab_test(users: pd.DataFrame,
                     sessions: pd.DataFrame,
                     lift: float = 0.08,
                     seed: int = 42) -> dict:
    """
    Split eligible users (signed up early enough to have D7 measurable)
    50/50 into control vs treatment.

    Treatment group receives a simulated lift in D7 retention.
    Run a two-proportion z-test and return results.

    Parameters
    ----------
    lift : float
        Multiplicative lift applied to the treatment group's D7 retention,
        e.g. 0.08 = 8 % relative lift.
    """
    np.random.seed(seed)

    sessions = sessions.copy()
    sessions["session_date"] = pd.to_datetime(sessions["session_date"])
    users    = users.copy()
    users["signup_date"] = pd.to_datetime(users["signup_date"])

    # Eligible: signed up early enough that day 7 falls within simulation window
    sim_end    = sessions["session_date"].max()
    eligible   = users[users["signup_date"] <= sim_end - pd.Timedelta(days=7)].copy()

    np.random.shuffle(eligible.index.to_numpy())
    half       = len(eligible) // 2
    ctrl_ids   = set(eligible.iloc[:half]["user_id"])
    treat_ids  = set(eligible.iloc[half:]["user_id"])

    def d7_retained(user_ids):
        """Users who had a session between day 6 and day 9 after signup."""
        user_sub = eligible[eligible["user_id"].isin(user_ids)]
        merged   = sessions.merge(
            user_sub[["user_id", "signup_date"]], on="user_id"
        )
        merged["days_since"] = (
            merged["session_date"] - merged["signup_date"]
        ).dt.days
        return merged[merged["days_since"].between(6, 9)]["user_id"].nunique()

    ctrl_n       = len(ctrl_ids)
    treat_n      = len(treat_ids)
    ctrl_ret     = d7_retained(ctrl_ids)
    # Simulate lift: retain additional floor(treat_n * lift) users in treatment
    extra        = int(treat_n * lift)
    treat_ret    = min(d7_retained(treat_ids) + extra, treat_n)

    ctrl_rate    = ctrl_ret  / ctrl_n
    treat_rate   = treat_ret / treat_n

    # Two-proportion z-test (one-tailed: treatment > control)
    from statsmodels.stats.proportion import proportions_ztest, proportion_confint
    count   = np.array([treat_ret, ctrl_ret])
    nobs    = np.array([treat_n,   ctrl_n])
    z_stat, p_value = proportions_ztest(count, nobs, alternative="larger")

    # 95 % CI for the difference (treat − ctrl)
    diff    = treat_rate - ctrl_rate
    se_diff = np.sqrt(
        ctrl_rate * (1 - ctrl_rate) / ctrl_n +
        treat_rate * (1 - treat_rate) / treat_n
    )
    ci_low  = diff - 1.96 * se_diff
    ci_high = diff + 1.96 * se_diff

    return {
        "ctrl_n":      ctrl_n,
        "treat_n":     treat_n,
        "ctrl_ret_n":  ctrl_ret,
        "treat_ret_n": treat_ret,
        "ctrl_rate":   ctrl_rate,
        "treat_rate":  treat_rate,
        "relative_lift": (treat_rate - ctrl_rate) / ctrl_rate * 100,
        "z_stat":      z_stat,
        "p_value":     p_value,
        "ci_low":      ci_low,
        "ci_high":     ci_high,
    }
