"""
collect_data.py
───────────────
Pulls posts and comments from Reddit archive (Arctic Shift API)
for four expert-moderated subreddits.

Usage:
    python src/collect_data.py
"""

import requests
import pandas as pd
import time
import os
from datetime import datetime, timezone

# ── Config ────────────────────────────────────────────────────

SUBREDDITS = {
    "science":  "AskScience",
    "law":      "AskALawyer",
    "finance":  "personalfinance",
    "medicine": "AskDocs",
}

POSTS_PER_SUB = 500  # set to 20 for a quick test

ARCTIC_BASE = "https://arctic-shift.photon-reddit.com/api"
HEADERS     = {"User-Agent": "WisdomOfCrowds-Research/1.0 (academic study)"}

EXPERT_KEYWORDS = [
    "phd", "md", "jd", "cpa", "cfa", "professor", "researcher",
    "attorney", "lawyer", "physician", "scientist", "engineer",
    "verified", "expert", "moderator", "faculty",
]

os.makedirs("data/raw", exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────

def is_expert(flair):
    if not flair:
        return False
    return any(kw in flair.lower() for kw in EXPERT_KEYWORDS)


def fetch_posts(subreddit, limit=100, before=None):
    params = {"subreddit": subreddit, "limit": min(limit, 100)}
    if before:
        params["before"] = before
    for attempt in range(3):
        try:
            r = requests.get(
                f"{ARCTIC_BASE}/posts/search",
                params=params, headers=HEADERS, timeout=30
            )
            if r.status_code == 200:
                return r.json().get("data", [])
            print(f"  [!] Posts HTTP {r.status_code}: {r.text[:200]}")
            return []
        except Exception as e:
            print(f"  [!] Posts error (attempt {attempt+1}): {e}")
            time.sleep(5)
    return []


def fetch_comments(post_id, subreddit):
    params = {
        "link_id":   f"t3_{post_id}",
        "subreddit": subreddit,
        "limit":     100,
    }
    for attempt in range(3):
        try:
            r = requests.get(
                f"{ARCTIC_BASE}/comments/search",
                params=params, headers=HEADERS, timeout=30
            )
            if r.status_code == 200:
                return r.json().get("data", [])
            elif r.status_code == 422:
                print(f"  [retry {attempt+1}/3] 422 timeout, sleeping 5s...")
                time.sleep(5)
            else:
                print(f"  [!] Comments HTTP {r.status_code}: {r.text[:200]}")
                return []
        except Exception as e:
            print(f"  [!] Comments error (attempt {attempt+1}): {e}")
            time.sleep(5)
    print(f"  [!] Giving up on post {post_id} after 3 attempts")
    return []


def collect_subreddit(domain, subreddit):
    print(f"\n{'='*55}")
    print(f"  r/{subreddit}  ({domain})")
    print(f"{'='*55}")

    all_posts, all_comments = [], []
    before    = None
    collected = 0

    while collected < POSTS_PER_SUB:
        batch = min(100, POSTS_PER_SUB - collected)
        print(f"  Fetching posts {collected+1}–{collected+batch}...", end=" ")
        posts = fetch_posts(subreddit, limit=batch, before=before)
        if not posts:
            print("none returned.")
            break
        print(f"got {len(posts)}")

        for post in posts:
            created = post.get("created_utc", 0)
            all_posts.append({
                "post_id":      post.get("id"),
                "domain":       domain,
                "subreddit":    post.get("subreddit"),
                "title":        post.get("title"),
                "score":        post.get("score", 0),
                "num_comments": post.get("num_comments", 0),
                "created_utc":  created,
                "created_dt":   datetime.fromtimestamp(
                                    created, tz=timezone.utc
                                ).isoformat(),
                "author":       post.get("author"),
            })

            comments = fetch_comments(post["id"], subreddit)
            for c in comments:
                c_created = c.get("created_utc", 0)
                all_comments.append({
                    "comment_id":   c.get("id"),
                    "post_id":      post["id"],
                    "domain":       domain,
                    "body":         c.get("body", ""),
                    "score":        c.get("score", 0),
                    "author":       c.get("author"),
                    "author_flair": c.get("author_flair_text", ""),
                    "is_expert":    is_expert(c.get("author_flair_text", "")),
                    "created_utc":  c_created,
                    "created_dt":   datetime.fromtimestamp(
                                        c_created, tz=timezone.utc
                                    ).isoformat(),
                    "parent_id":    c.get("parent_id"),
                    "depth":        c.get("depth", 0),
                })
            time.sleep(1.5)

        before    = posts[-1].get("created_utc")
        collected += len(posts)
        if len(posts) < batch:
            break
        time.sleep(1)

    posts_df    = pd.DataFrame(all_posts)
    comments_df = pd.DataFrame(all_comments)

    if not posts_df.empty:
        posts_df.to_csv(f"data/raw/{domain}_posts.csv",       index=False)
        comments_df.to_csv(f"data/raw/{domain}_comments.csv", index=False)

    print(f"  ✓ {len(posts_df)} posts, {len(comments_df)} comments saved")
    return posts_df, comments_df


# ── Main ──────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🔍 Reddit Wisdom of Crowds — Data Collection")
    print(f"   Subreddits : {list(SUBREDDITS.values())}")
    print(f"   Posts/sub  : {POSTS_PER_SUB}")

    for domain, subreddit in SUBREDDITS.items():
        collect_subreddit(domain, subreddit)
        time.sleep(10)

    print("\n✅ Collection complete")
