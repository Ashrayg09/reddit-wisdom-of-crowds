#Computes Spearman  and first-post win rates per domain.

import pandas as pd
import numpy as np
from scipy import stats
import os

os.makedirs("data/analysis", exist_ok=True)

SUBREDDITS = {
    "science":  "explainlikeimfive",
    "law":      "AskALawyer",
    "finance":  "personalfinance",
    "medicine": "AskDocs",
}


def analyze(domain, top_level_only=False):
    suffix = "_top_level" if top_level_only else ""
    feat = pd.read_csv(f"data/analysis/{domain}{suffix}_features.csv")
    results = []

    for post_id, group in feat.groupby("post_id"):
        group = group.sort_values("posting_rank").copy()
        if len(group) < 3:
            continue

        if group["score_rank"].nunique() < 2:
            rho, pval = np.nan, np.nan
        else:
            rho, pval = stats.spearmanr(group["posting_rank"], group["score_rank"])

        first = group.iloc[0]
        top   = group.loc[group["score"].idxmax()]

        first_wins     = first["comment_id"] == top["comment_id"]
        top3_early_ids = set(group.nsmallest(3, "posting_rank")["comment_id"])
        top3_score_ids = set(group.nsmallest(3, "score_rank")["comment_id"])

        results.append({
            "post_id":               post_id,
            "domain":                domain,
            "n_comments":            len(group),
            "spearman_rho":          rho,
            "spearman_pval":         pval,
            "significant":           pval < 0.05,
            "first_wins":            first_wins,
            "top3_overlap":          len(top3_early_ids & top3_score_ids),
            "first_is_expert":       first["is_expert"],
            "top_is_expert":         top["is_expert"],
            "non_expert_first_wins": first_wins and not first["is_expert"],
            "first_comment_hours":   first["hours_since_post"],
            "top_comment_hours":     top["hours_since_post"],
        })

    df = pd.DataFrame(results)
    df.to_csv(
        f"data/analysis/{domain}_path_dependence{suffix}.csv", index=False
    )

    print(f"\n── {domain} " + "─"*35)
    print(f"  Posts analyzed     : {len(df)}")
    print(f"  First-post win rate: {df['first_wins'].mean()*100:.1f}%")
    print(f"  Median Spearman ρ  : {df['spearman_rho'].median():.3f}")
    print(f"  % posts sig (p<.05): {df['significant'].mean()*100:.1f}%")
    print(f"  Non-expert 1st wins: {df['non_expert_first_wins'].mean()*100:.1f}%")
    return df


if __name__ == "__main__":
    print("📊 Path Dependence Analysis")
    all_pd = [analyze(domain) for domain in SUBREDDITS]
    combined = pd.concat(all_pd, ignore_index=True)
    combined.to_csv("data/analysis/combined_path_dependence.csv", index=False)
    print("\nPath dependence analysis done")
