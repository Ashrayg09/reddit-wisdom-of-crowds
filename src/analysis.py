"""
analysis.py
────────────
Full statistical analysis:
  A. OLS Regression (controls for confounders)
  B. Survival Analysis (Kaplan-Meier + Cox PH)
  C. Cross-domain significance tests
  D. Robustness checks

Usage:
    python src/analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf
from lifelines import KaplanMeierFitter, CoxPHFitter
import os, warnings
warnings.filterwarnings("ignore")

os.makedirs("data/analysis", exist_ok=True)
os.makedirs("data/plots",    exist_ok=True)

SUBREDDITS = {
    "science":  "AskScience",
    "law":      "AskALawyer",
    "finance":  "personalfinance",
    "medicine": "AskDocs",
}

COLORS = {
    "science":  "#4C72B0",
    "law":      "#DD8452",
    "finance":  "#55A868",
    "medicine": "#C44E52",
}

TIME_ORDER = ["0-1h", "1-6h", "6-24h", "1-3d", "3-7d", "7d+"]
sns.set_theme(style="whitegrid", font_scale=1.1)


# ── Load data ─────────────────────────────────────────────────

def load_all():
    all_features = {}
    for domain in SUBREDDITS:
        try:
            all_features[domain] = pd.read_csv(
                f"data/analysis/{domain}_features.csv"
            )
        except FileNotFoundError:
            print(f"  [!] {domain}_features.csv not found — run feature_engineering.py first")
    combined = pd.read_csv("data/analysis/combined_path_dependence.csv")
    return all_features, combined


# ══════════════════════════════════════════════════════════════
# A · OLS REGRESSION
# ══════════════════════════════════════════════════════════════

def run_regression(all_features):
    print("\n" + "="*55)
    print("  A · OLS REGRESSION")
    print("="*55)

    frames = []
    for domain, feat in all_features.items():
        df = feat.copy()
        df["log_post_score"]  = np.log1p(df["post_score"].clip(lower=0))
        df["log_n_comments"]  = np.log1p(df["post_n_comments"].clip(lower=0))
        df["is_expert_int"]   = df["is_expert"].astype(int)
        df["depth"]           = df["depth"].fillna(0)
        frames.append(df)

    reg_df = pd.concat(frames, ignore_index=True).dropna(subset=[
        "score_rank", "posting_rank", "is_expert_int",
        "depth", "log_post_score", "log_n_comments", "domain"
    ])

    print(f"\n  Observations: {len(reg_df):,}")

    model1 = smf.ols("score_rank ~ posting_rank", data=reg_df).fit()
    model2 = smf.ols(
        "score_rank ~ posting_rank + is_expert_int + depth"
        " + log_post_score + log_n_comments",
        data=reg_df
    ).fit()
    model3 = smf.ols(
        "score_rank ~ posting_rank + is_expert_int + depth"
        " + log_post_score + log_n_comments + C(domain)",
        data=reg_df
    ).fit()

    for name, model in [("Baseline", model1),
                        ("+ Controls", model2),
                        ("+ Domain FE", model3)]:
        coef = model.params.get("posting_rank", np.nan)
        pval = model.pvalues.get("posting_rank", np.nan)
        print(f"\n  {name}: coef={coef:.4f}, p={pval:.4f}, R²={model.rsquared:.4f}")

    with open("data/analysis/regression_summary.txt", "w") as f:
        f.write(model3.summary().as_text())

    # Plot coefficients
    fig, ax = plt.subplots(figsize=(9, 5))
    coefs  = model3.params.drop("Intercept")
    coefs  = coefs[~coefs.index.str.startswith("C(domain)")]
    errs   = model3.bse[coefs.index]
    colors = ["#e74c3c" if p < 0.05 else "#95a5a6"
              for p in model3.pvalues[coefs.index]]
    ax.barh(coefs.index, coefs.values, xerr=errs.values,
            color=colors, capsize=4)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("OLS Coefficients (red = p<.05)", fontsize=13)
    ax.set_xlabel("Effect on score_rank")
    plt.tight_layout()
    plt.savefig("data/plots/regression_coefficients.png", dpi=150)
    plt.close()
    print("\n  ✓ regression_coefficients.png saved")
    return model3


# ══════════════════════════════════════════════════════════════
# B · SURVIVAL ANALYSIS
# ══════════════════════════════════════════════════════════════

def run_survival(all_features):
    print("\n" + "="*55)
    print("  B · SURVIVAL ANALYSIS")
    print("="*55)

    records = []
    for domain, feat in all_features.items():
        for post_id, group in feat.groupby("post_id"):
            group = group.sort_values("hours_since_post").reset_index(drop=True)
            if len(group) < 3:
                continue

            # Treat the first chronological comment as the initial leader and
            # record the first later comment that exceeds its final score.
            initial_leader = group.iloc[0]
            displacement = group.iloc[1:][
                group.iloc[1:]["score"] > initial_leader["score"]
            ]
            displacement = displacement.iloc[0] if not displacement.empty else None

            max_hours = group["hours_since_post"].max()
            records.append({
                "post_id":          post_id,
                "domain":           domain,
                "leading_comment_id": initial_leader["comment_id"],
                "displacing_comment_id": (
                    displacement["comment_id"] if displacement is not None else np.nan
                ),
                "duration": (
                    displacement["hours_since_post"]
                    if displacement is not None else max_hours
                ),
                "event":            int(displacement is not None),
                "leader_is_expert": int(initial_leader["is_expert"]),
                "log_n_comments":   np.log1p(len(group)),
            })

    surv_df = pd.DataFrame(records)
    surv_df.to_csv("data/analysis/survival_data.csv", index=False)
    if surv_df.empty:
        print("\n  [!] No posts with at least 3 comments; skipping survival models")
        return surv_df
    print(f"\n  Posts: {len(surv_df):,}, displacement rate: {surv_df['event'].mean()*100:.1f}%")

    # Kaplan-Meier by domain
    fig, ax = plt.subplots(figsize=(11, 6))
    kmf = KaplanMeierFitter()
    for domain in surv_df["domain"].unique():
        mask = surv_df["domain"] == domain
        kmf.fit(surv_df.loc[mask, "duration"],
                surv_df.loc[mask, "event"],
                label=f"r/{SUBREDDITS[domain]}")
        kmf.plot_survival_function(ax=ax, color=COLORS[domain], ci_show=True)
    ax.set_title("Kaplan-Meier: Rank Stability by Domain", fontsize=13)
    ax.set_xlabel("Hours Since Post Creation")
    ax.set_ylabel("P(Early Leader Still #1)")
    ax.set_xlim(0, 168)
    plt.tight_layout()
    plt.savefig("data/plots/kaplan_meier_domain.png", dpi=150)
    plt.close()

    # Kaplan-Meier by expert status
    fig, ax = plt.subplots(figsize=(10, 6))
    for is_exp, label, color in [(1, "Expert Leader", "#2ecc71"),
                                  (0, "Non-Expert Leader", "#e74c3c")]:
        mask = surv_df["leader_is_expert"] == is_exp
        if mask.sum() < 5:
            continue
        kmf.fit(surv_df.loc[mask, "duration"],
                surv_df.loc[mask, "event"], label=label)
        kmf.plot_survival_function(ax=ax, color=color, ci_show=True)
    ax.set_title("Kaplan-Meier: Expert vs Non-Expert Leader Stability", fontsize=13)
    ax.set_xlabel("Hours Since Post Creation")
    ax.set_ylabel("P(Leader Still #1)")
    ax.set_xlim(0, 168)
    plt.tight_layout()
    plt.savefig("data/plots/kaplan_meier_expert.png", dpi=150)
    plt.close()

    # Cox PH
    cox_df = pd.get_dummies(
        surv_df[["duration","event","leader_is_expert","log_n_comments","domain"]],
        columns=["domain"], drop_first=True
    ).dropna()
    if len(cox_df) >= 10 and cox_df["event"].sum() > 0:
        cph = CoxPHFitter()
        cph.fit(cox_df, duration_col="duration", event_col="event")
        cph.print_summary()
        cph.summary.to_csv("data/analysis/cox_summary.csv")
        print("  ✓ Survival plots + Cox summary saved")
    else:
        print("  [!] Not enough observations or events for Cox model")
    return surv_df


# ══════════════════════════════════════════════════════════════
# C · CROSS-DOMAIN TESTS
# ══════════════════════════════════════════════════════════════

def run_domain_tests(combined):
    print("\n" + "="*55)
    print("  C · CROSS-DOMAIN SIGNIFICANCE TESTS")
    print("="*55)

    domains = list(SUBREDDITS)
    groups_by_domain = {
        domain: combined.loc[
            combined["domain"] == domain, "spearman_rho"
        ].dropna()
        for domain in domains
    }
    groups = [groups_by_domain[domain] for domain in domains]
    groups = [group for group in groups if len(group) > 0]
    if len(groups) < 2:
        print("  [!] Not enough non-empty domains for cross-domain tests")
        return
    stat, pval = stats.kruskal(*groups)
    print(f"\n  Kruskal-Wallis: H={stat:.4f}, p={pval:.4f}")
    print(f"  {'✓ Domains differ significantly' if pval < 0.05 else '✗ No significant difference'}")

    n_comp = len(domains) * (len(domains) - 1) / 2
    rows    = []
    for i, d1 in enumerate(domains):
        for d2 in domains[i+1:]:
            g1, g2 = groups_by_domain[d1], groups_by_domain[d2]
            if g1.empty or g2.empty:
                print(f"  {d1} vs {d2}: skipped (missing observations)")
                continue
            u, p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
            p_corr = min(p * n_comp, 1.0)
            rows.append({"d1": d1, "d2": d2, "U": u,
                         "p_raw": p, "p_bonferroni": p_corr,
                         "sig": p_corr < 0.05})
            print(f"  {d1} vs {d2}: p={p:.4f}, p_corrected={p_corr:.4f} "
                  f"{'✓' if p_corr < 0.05 else '✗'}")

    pd.DataFrame(rows).to_csv("data/analysis/pairwise_tests.csv", index=False)

    # Violin plot
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.violinplot(data=combined, x="domain", y="spearman_rho",
                   palette=[COLORS[d] for d in combined["domain"].unique()],
                   inner="box", ax=ax)
    ax.axhline(0, color="red", linestyle="--", alpha=0.5)
    ax.set_title(f"Spearman ρ by Domain\nKruskal-Wallis H={stat:.2f}, p={pval:.4f}",
                 fontsize=13)
    ax.set_ylabel("Spearman ρ")
    ax.set_xlabel("Domain")
    plt.tight_layout()
    plt.savefig("data/plots/domain_comparison.png", dpi=150)
    plt.close()
    print("  ✓ domain_comparison.png saved")


# ══════════════════════════════════════════════════════════════
# D · ROBUSTNESS CHECKS
# ══════════════════════════════════════════════════════════════

def run_robustness(all_features):
    print("\n" + "="*55)
    print("  D · ROBUSTNESS CHECKS")
    print("="*55)

    results = []
    for threshold in [3, 5, 10, 20]:
        rhos, first_wins = [], []
        eligible_posts = 0
        for domain, feat in all_features.items():
            for post_id, group in feat.groupby("post_id"):
                group = group[~group["body"].isin(["[deleted]", "[removed]"])]
                if len(group) < threshold:
                    continue
                eligible_posts += 1
                first = group.sort_values("posting_rank").iloc[0]
                top   = group.loc[group["score"].idxmax()]
                first_wins.append(first["comment_id"] == top["comment_id"])
                if group["score_rank"].nunique() >= 2:
                    rho, _ = stats.spearmanr(
                        group["posting_rank"], group["score_rank"]
                    )
                    if np.isfinite(rho):
                        rhos.append(rho)

        results.append({
            "min_comments":  threshold,
            "posts":         eligible_posts,
            "rho_observations": len(rhos),
            "median_rho":    round(np.median(rhos), 3) if rhos else np.nan,
            "first_win_pct": round(np.mean(first_wins) * 100, 1) if first_wins else np.nan,
        })
        print(f"  threshold={threshold}: {eligible_posts} posts, "
              f"ρ={results[-1]['median_rho']}, "
              f"first-win={results[-1]['first_win_pct']}%")

    robust_df = pd.DataFrame(results)
    robust_df.to_csv("data/analysis/robustness_checks.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(robust_df["min_comments"], robust_df["median_rho"],
                 marker="o", color="#4C72B0", linewidth=2)
    axes[0].axhline(0, color="red", linestyle="--", alpha=0.4)
    axes[0].set_title("Median Spearman ρ by\nMin Comment Threshold")
    axes[0].set_xlabel("Min Comments per Post")
    axes[0].set_ylabel("Median ρ")

    axes[1].plot(robust_df["min_comments"], robust_df["first_win_pct"],
                 marker="o", color="#DD8452", linewidth=2)
    axes[1].set_title("First-Post Win Rate by\nMin Comment Threshold")
    axes[1].set_xlabel("Min Comments per Post")
    axes[1].set_ylabel("First-Post Win Rate (%)")

    plt.tight_layout()
    plt.savefig("data/plots/robustness_checks.png", dpi=150)
    plt.close()
    print("  ✓ robustness_checks.png saved")
    return robust_df


def write_final_summary(combined):
    summary = combined.groupby("domain").agg(
        posts=("post_id", "count"),
        first_win_pct=("first_wins", lambda values: f"{values.mean() * 100:.1f}%"),
        median_rho=("spearman_rho", lambda values: f"{values.median():.3f}"),
        pct_sig=("significant", lambda values: f"{values.mean() * 100:.1f}%"),
        non_expert_wins_pct=(
            "non_expert_first_wins",
            lambda values: f"{values.mean() * 100:.1f}%",
        ),
    ).reindex(SUBREDDITS).reset_index()
    summary.columns = [
        "Domain", "Posts", "First-Win %", "Median ρ", "% Sig", "Non-Expert Win %"
    ]
    summary.to_csv("data/analysis/final_summary.csv", index=False)
    print("\n  Final summary:")
    print(summary.to_string(index=False))
    print("  ✓ final_summary.csv saved")
    return summary


# ── Main ──────────────────────────────────────────────────────

if __name__ == "__main__":
    print("📈 Full Statistical Analysis")
    all_features, combined = load_all()

    run_regression(all_features)
    run_survival(all_features)
    run_domain_tests(combined)
    run_robustness(all_features)
    write_final_summary(combined)

    print("\n\n✅ Analysis complete!")
    print("  Outputs in data/analysis/ and data/plots/")
