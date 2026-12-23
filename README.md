# Reddit Wisdom of Crowds

**Does early comment position predict final score ranking, independent of answer quality, across expert knowledge domains on Reddit?**

This repository contains the full data collection and analysis pipeline for a computational social science study examining whether Reddit's upvote aggregation mechanism undermines wisdom of crowds effects.

## Research Question

Reddit's voting system is designed so the best answers rise to the top. But what if timing matters more than quality? We test whether comments posted earlier systematically accumulate more votes than later comments — even when the later comments come from verified experts.

## Domains Studied

| Domain | Subreddit | Expert Signal |
|---|---|---|
| Science | r/AskScience | PhD / Researcher flair |
| Law | r/AskALawyer | JD / Attorney flair |
| Finance | r/personalfinance | CPA / CFA flair |
| Medicine | r/AskDocs | MD / Physician flair |

## Methodology

1. **Data Collection** — Arctic Shift API (Reddit archive)
2. **Positional Bias Test** — Spearman ρ between posting order and final score rank
3. **OLS Regression** — controls for thread size, post popularity, expert status, domain
4. **Survival Analysis** — Kaplan-Meier + Cox PH model of rank stability over time
5. **Robustness Checks** — sensitivity to minimum comment thresholds, deleted comment removal

## Key Hypotheses

- H1: Earlier-posted comments score higher than later ones (Spearman ρ < 0)
- H2: This effect holds after controlling for expert status and thread characteristics
- H3: Rankings lock in within the first few hours of post creation
- H4: The effect varies significantly across knowledge domains

## Repository Structure

```
reddit-wisdom-of-crowds/
├── src/
│   ├── collect_data.py          # Arctic Shift API data collection
│   ├── feature_engineering.py   # Time features, posting rank, expert flags
│   ├── path_dependence.py       # Spearman ρ + first-post win rate
│   └── analysis.py              # Regression, survival, robustness checks
├── notebooks/
│   └── full_pipeline.ipynb      # All-in-one Google Colab notebook
├── data/
│   ├── raw/                     # Collected posts + comments CSVs
│   ├── analysis/                # Results tables
│   └── plots/                   # Publication-ready figures
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/reddit-wisdom-of-crowds.git
cd reddit-wisdom-of-crowds
pip install -r requirements.txt
```

## Usage

### Option A: Google Colab (recommended)
Upload `notebooks/full_pipeline.ipynb` to [colab.research.google.com](https://colab.research.google.com) and run all cells.

### Option B: Local
```bash
python src/collect_data.py
python src/feature_engineering.py
python src/analysis.py
python src/publication_figures.py  # Exports final 300-dpi PNG and PDF figures
```

## Output Files

| File | Description |
|---|---|
| `data/analysis/final_summary.csv` | Main results table |
| `data/analysis/regression_summary.txt` | Full OLS regression output |
| `data/analysis/cox_summary.txt` | Cox proportional hazards model |
| `data/analysis/pairwise_tests.csv` | Cross-domain significance tests |
| `data/analysis/robustness_checks.csv` | Sensitivity analysis |
| `data/plots/kaplan_meier_domain.png` | Rank stability curves by domain |
| `data/plots/path_dependence.png` | First-post win rate + Spearman ρ |
| `data/plots/regression_coefficients.png` | OLS coefficient plot |
| `data/plots/domain_comparison.png` | Cross-domain violin plots |
| `data/plots/final/fig2_win_vs_chance.png` / `.pdf` | First-post win rate and chance baseline |
| `data/plots/final/fig3_rho_distribution.png` / `.pdf` | Per-post Spearman rho distributions |
| `data/plots/final/fig4_kaplan_meier.png` / `.pdf` | Leader survival by subreddit |
| `data/plots/final/fig5_coefficients.png` / `.pdf` | Normalized posting-rank OLS coefficients |

## Publication Target

MDPI Social Sciences — submission target August 2026

## Author

Ashray — Northwood High School, Irvine CA  
Research mentor: Abhishek Dedhe (Computational Social Science, University of Waterloo)

## Citation

If you use this code, please cite:
```
[citation to be added upon publication]
```

## License

MIT License
