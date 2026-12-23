"""Generate publication-ready figures from the finalized analysis tables."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import KaplanMeierFitter


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = ROOT / "data" / "analysis"
OUTPUT_DIR = ROOT / "data" / "plots" / "final"

SUBREDDITS = {
    "science": "explainlikeimfive",
    "law": "AskALawyer",
    "finance": "personalfinance",
    "medicine": "AskDocs",
}
COLORS = {
    "science": "#4C72B0",
    "law": "#DD8452",
    "finance": "#55A868",
    "medicine": "#C44E52",
}
BOOTSTRAP_ITERATIONS = 10_000
RANDOM_SEED = 20261222
TIME_LIMIT_HOURS = 48


def configure_style():
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlepad": 8,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def save_figure(fig, stem):
    fig.savefig(OUTPUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def load_final_data():
    posts = pd.read_csv(ANALYSIS_DIR / "combined_path_dependence.csv")
    targets = pd.read_csv(ANALYSIS_DIR / "refetch_targets.csv")
    summary = pd.read_csv(ANALYSIS_DIR / "final_summary.csv")
    survival = pd.read_csv(ANALYSIS_DIR / "survival_data.csv")
    models = pd.read_csv(ANALYSIS_DIR / "normalized_rank_regression.csv")

    if not targets["status"].eq("complete").all():
        raise ValueError("Not all refetch targets are complete.")
    if len(posts) != int(summary["posts"].sum()):
        raise ValueError("Final summary and per-post analysis counts disagree.")
    if set(posts["domain"]) != set(SUBREDDITS):
        raise ValueError("Per-post data does not contain all expected subreddits.")
    if not {"All comments", "Top-level only"} <= set(models["sample"]):
        raise ValueError("Normalized regression table is missing a sample.")
    if models.groupby("sample")["model"].nunique().min() != 4:
        raise ValueError("Expected four normalized OLS models per sample.")

    return posts, summary, survival, models


def bootstrap_mean_ci(values, rng):
    values = np.asarray(values, dtype=float)
    draws = rng.choice(values, size=(BOOTSTRAP_ITERATIONS, len(values)), replace=True)
    lower, upper = np.quantile(draws.mean(axis=1), [0.025, 0.975])
    return lower, upper


def plot_win_rates(posts):
    domains = list(SUBREDDITS)
    rng = np.random.default_rng(RANDOM_SEED)
    groups = []
    for domain in domains:
        group = posts.loc[posts["domain"] == domain]
        lower, upper = bootstrap_mean_ci(group["first_wins"].astype(float), rng)
        groups.append({
            "domain": domain,
            "n": len(group),
            "observed": group["first_wins"].mean(),
            "lower": lower,
            "upper": upper,
            "chance": (1 / group["n_comments"]).mean(),
        })

    fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    centers = np.arange(len(domains))
    width = 0.34
    for i, row in enumerate(groups):
        color = COLORS[row["domain"]]
        ax.bar(
            centers[i] - width / 2, row["observed"], width,
            color=color, edgecolor=color, linewidth=0.8, zorder=3,
        )
        ax.errorbar(
            centers[i] - width / 2, row["observed"],
            yerr=[[row["observed"] - row["lower"]],
                  [row["upper"] - row["observed"]]],
            fmt="none", ecolor="black", elinewidth=1.2, capsize=3, zorder=4,
        )
        ax.bar(
            centers[i] + width / 2, row["chance"], width,
            color=color, alpha=0.28, edgecolor=color, linewidth=1.1,
            zorder=3,
        )
    ax.set_xticks(
        centers,
        [f"r/{SUBREDDITS[d]}\n(n={len(posts.loc[posts.domain == d])})" for d in domains],
    )
    ax.set_xlabel("Subreddit")
    ax.set_ylabel("First-post win rate (%)")
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[
        Patch(facecolor="#555555", label="Observed (95% bootstrap CI)"),
        Patch(facecolor="#AAAAAA", alpha=0.35, label="Chance baseline (mean 1/n)"),
    ], loc="upper right")
    save_figure(fig, "fig2_win_vs_chance")


def plot_rho_distribution(posts):
    domains = list(SUBREDDITS)
    data = posts.loc[posts["spearman_rho"].notna()].copy()
    fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    sns.violinplot(
        data=data, x="domain", y="spearman_rho",
        order=domains, palette=COLORS, hue="domain", legend=False,
        inner=None, cut=0, density_norm="width", linewidth=0.9, ax=ax,
    )
    for position, domain in enumerate(domains):
        median = data.loc[data.domain == domain, "spearman_rho"].median()
        ax.plot(
            [position - 0.12, position + 0.12], [median, median],
            color="black", linewidth=2.2, solid_capstyle="round", zorder=4,
        )
    ax.axhline(0, color="#555555", linestyle="--", linewidth=1, zorder=1)
    ax.set_xticks(
        np.arange(len(domains)),
        [
            f"r/{SUBREDDITS[d]}\n(n={data.loc[data.domain == d, 'spearman_rho'].count()})"
            for d in domains
        ],
    )
    ax.set_xlabel("Subreddit")
    ax.set_ylabel("Per-post Spearman ρ")
    ax.grid(axis="x", visible=False)
    save_figure(fig, "fig3_rho_distribution")


def plot_kaplan_meier(survival):
    fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    for domain in SUBREDDITS:
        group = survival.loc[survival["domain"] == domain].copy()
        duration = group["duration"].clip(upper=TIME_LIMIT_HOURS)
        event = (
            group["event"].astype(bool)
            & group["duration"].le(TIME_LIMIT_HOURS)
        ).astype(int)
        kmf = KaplanMeierFitter()
        kmf.fit(
            durations=duration,
            event_observed=event,
            label=f"r/{SUBREDDITS[domain]}",
        )
        kmf.plot_survival_function(
            ax=ax, color=COLORS[domain], ci_show=True,
            censor_styles={"ms": 2.5, "marker": "+"},
            linewidth=1.8,
        )
    ax.set_xlim(0, TIME_LIMIT_HOURS)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Time since post creation (hours)")
    ax.set_ylabel("Leader survival probability")
    ax.grid(axis="x", visible=False)
    ax.legend(
        title="Subreddit", loc="center left", bbox_to_anchor=(1.02, 0.5),
    )
    save_figure(fig, "fig4_kaplan_meier")


def plot_coefficients(models):
    model_order = ["Baseline", "+ Controls", "+ Domain FE", "+ Post FE"]
    model_labels = ["Baseline", "+ Controls", "+ Community FE", "+ Post FE"]
    sample_order = ["All comments", "Top-level only"]
    sample_colors = {"All comments": "#333333", "Top-level only": "#888888"}
    markers = {"All comments": "o", "Top-level only": "s"}
    fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    centers = np.arange(len(model_order))
    offsets = {"All comments": -0.12, "Top-level only": 0.12}

    for sample in sample_order:
        rows = (
            models.loc[models["sample"] == sample]
            .set_index("model")
            .reindex(model_order)
        )
        if rows["posting_rank_coef"].isna().any():
            raise ValueError(f"Missing normalized OLS coefficient for {sample}.")
        ci = 1.96 * rows["clustered_se"].to_numpy()
        ax.errorbar(
            centers + offsets[sample],
            rows["posting_rank_coef"].to_numpy(),
            yerr=ci,
            fmt=markers[sample],
            color=sample_colors[sample],
            markerfacecolor=sample_colors[sample],
            markeredgecolor="white",
            markeredgewidth=0.6,
            markersize=6,
            elinewidth=1.2,
            capsize=3,
            label=sample,
            zorder=3,
        )
    ax.axhline(0, color="#555555", linewidth=1, linestyle="--", zorder=1)
    ax.set_xticks(centers, model_labels)
    ax.set_xlabel("Normalized OLS model")
    ax.set_ylabel("Normalized posting-rank coefficient (95% CI)")
    ax.legend(title="Comment sample", loc="best")
    ax.grid(axis="x", visible=False)
    save_figure(fig, "fig5_coefficients")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()
    posts, _, survival, models = load_final_data()
    plot_win_rates(posts)
    plot_rho_distribution(posts)
    plot_kaplan_meier(survival)
    plot_coefficients(models)
    print(f"Saved four PNG/PDF figure pairs in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
