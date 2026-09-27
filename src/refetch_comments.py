"""
Refetch comments for science posts missing comment rows.

Usage:
    python src/refetch_comments.py
"""

import time
from datetime import datetime, timezone

import pandas as pd
import requests

ARCTIC_BASE = "https://arctic-shift.photon-reddit.com/api"
SUBREDDIT = "AskScience"
HEADERS = {"User-Agent": "WisdomOfCrowds-Research/1.0 (academic study)"}
REQUEST_DELAY_SECONDS = 3
MAX_422_RETRIES = 3
COMMENTS_PATH = "data/raw/science_comments.csv"
POSTS_PATH = "data/raw/science_posts.csv"

EXPERT_KEYWORDS = [
    "phd", "md", "jd", "cpa", "cfa", "professor", "researcher",
    "attorney", "lawyer", "physician", "scientist", "engineer",
    "verified", "expert", "moderator", "faculty",
]


def is_expert(flair):
    if not flair:
        return False
    return any(keyword in flair.lower() for keyword in EXPERT_KEYWORDS)


def fetch_comments(post_id):
    params = {
        "link_id": f"t3_{post_id}",
        "subreddit": SUBREDDIT,
        "limit": 100,
    }
    retries_422 = 0

    while True:
        try:
            response = requests.get(
                f"{ARCTIC_BASE}/comments/search",
                params=params,
                headers=HEADERS,
                timeout=30,
            )
        except requests.RequestException as error:
            print(f"  [!] Request error for {post_id}: {error}")
            return []

        if response.status_code == 200:
            return response.json().get("data", [])

        if response.status_code == 422 and retries_422 < MAX_422_RETRIES:
            retries_422 += 1
            print(
                f"  [retry {retries_422}/{MAX_422_RETRIES}] "
                f"422 for {post_id}"
            )
        else:
            print(
                f"  [!] Comments HTTP {response.status_code} for "
                f"{post_id}: {response.text[:200]}"
            )
            return []

        time.sleep(REQUEST_DELAY_SECONDS)


def comment_record(comment, post_id):
    created_utc = comment.get("created_utc", 0)
    return {
        "comment_id": comment.get("id"),
        "post_id": post_id,
        "domain": "science",
        "body": comment.get("body", ""),
        "score": comment.get("score", 0),
        "author": comment.get("author"),
        "author_flair": comment.get("author_flair_text", ""),
        "is_expert": is_expert(comment.get("author_flair_text", "")),
        "created_utc": created_utc,
        "created_dt": datetime.fromtimestamp(
            created_utc, tz=timezone.utc
        ).isoformat(),
        "parent_id": comment.get("parent_id"),
        "depth": comment.get("depth", 0),
    }


def main():
    posts = pd.read_csv(POSTS_PATH)
    comments = pd.read_csv(COMMENTS_PATH)
    commented_post_ids = set(comments["post_id"].dropna())
    missing_posts = posts[~posts["post_id"].isin(commented_post_ids)]

    print(f"Found {len(missing_posts)} science posts without comments")
    new_comments = []

    for index, post_id in enumerate(missing_posts["post_id"], start=1):
        print(f"[{index}/{len(missing_posts)}] Fetching {post_id}")
        fetched = fetch_comments(post_id)
        new_comments.extend(
            comment_record(comment, post_id) for comment in fetched
        )
        if index < len(missing_posts):
            time.sleep(REQUEST_DELAY_SECONDS)

    if new_comments:
        pd.DataFrame(new_comments, columns=comments.columns).to_csv(
            COMMENTS_PATH,
            mode="a",
            header=False,
            index=False,
        )

    print(f"Fetched {len(new_comments)} new comments")
    print(f"Appended to {COMMENTS_PATH}: {bool(new_comments)}")


if __name__ == "__main__":
    main()
