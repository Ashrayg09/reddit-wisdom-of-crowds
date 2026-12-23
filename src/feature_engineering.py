import pandas as pd
import numpy as np
import os

os.makedirs("data/analysis", exist_ok=True)

SUBREDDITS = {
    "science":  "explainlikeimfive",
    "law":      "AskALawyer",
    "finance":  "personalfinance",
    "medicine": "AskDocs",
}

TIME_ORDER = ["0-1h", "1-6h", "6-24h", "1-3d", "3-7d", "7d+"]


def compute_features(domain, top_level_only=False):
    posts    = pd.read_csv(f"data/raw/{domain}_posts.csv",
                           parse_dates=["created_dt"])
    comments = pd.read_csv(f"data/raw/{domain}_comments.csv",
                           parse_dates=["created_dt"])

    posts["created_dt"]    = pd.to_datetime(posts["created_dt"],    utc=True)
    comments["created_dt"] = pd.to_datetime(comments["created_dt"], utc=True)
    suffix = "_top_level" if top_level_only else ""

    failed_posts_path = "data/analysis/refetch_failures.csv"
    if os.path.exists(failed_posts_path):
        failed_posts = pd.read_csv(
            failed_posts_path, dtype={"post_id": str}
        )
        failed_posts = set(
            failed_posts.loc[failed_posts["domain"] == domain, "post_id"]
        )
    else:
        failed_posts = set()

    records = []
    for _, post in posts.iterrows():
        if str(post["post_id"]) in failed_posts:
            continue
        pc = comments[comments["post_id"] == post["post_id"]].copy()
        pc["is_reply"] = (
            pc["parent_id"].fillna("").astype(str).str.startswith("t1_")
        )
        if top_level_only:
            pc = pc[
                pc["parent_id"].fillna("").astype(str).str.startswith("t3_")
            ]

        # Remove deleted/removed
        pc = pc[~pc["body"].isin(["[deleted]", "[removed]"])]
        if len(pc) < 3:
            continue

        pc["hours_since_post"] = (
            pc["created_dt"] - post["created_dt"]
        ).dt.total_seconds() / 3600

        pc = pc[pc["hours_since_post"] >= 0]
        if len(pc) < 3:
            continue

        # Posting rank (Option A proxy for early vote exposure)
        pc = pc.sort_values("hours_since_post").reset_index(drop=True)
        pc["posting_rank"] = range(1, len(pc) + 1)

        # Final score rank
        pc["score_rank"] = pc["score"].rank(ascending=False, method="min")

        # Normalized score within post
        s_max, s_min = pc["score"].max(), pc["score"].min()
        pc["normalized_score"] = (
            (pc["score"] - s_min) / (s_max - s_min)
            if s_max != s_min else 1.0
        )

        # Time bin
        pc["time_bin"] = pd.cut(
            pc["hours_since_post"],
            bins=[0, 1, 6, 24, 72, 168, float("inf")],
            labels=TIME_ORDER,
        )

        pc["post_title"]      = post["title"]
        pc["post_score"]      = post["score"]
        pc["post_n_comments"] = post["num_comments"]
        records.append(pc)

    if not records:
        print(f"  [!] No usable features for {domain}")
        return pd.DataFrame()

    feat = pd.concat(records, ignore_index=True)
    feat.to_csv(f"data/analysis/{domain}{suffix}_features.csv", index=False)
    print(f"  {domain}: {len(feat)} comment-rows engineered")
    return feat


if __name__ == "__main__":
    print("⚙️  Feature Engineering")
    all_features = {}
    for domain in SUBREDDITS:
        all_features[domain] = compute_features(domain)
    print("\nFeature engineering done")
