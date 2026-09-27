# Reddit Wisdom of Crowds: Final Project Write-Up

## Research Question

This project examines whether early comment timing predicts final score ranking on Reddit after controlling for answer quality, expertise, and domain. The core question is whether Reddit’s voting system rewards speed over substance, creating a path-dependence effect in which the first comment to appear captures a disproportionate share of attention and votes.

## Background

The project studies four knowledge domains on Reddit:

- Science: r/AskScience
- Law: r/AskALawyer
- Finance: r/personalfinance
- Medicine: r/AskDocs

Each domain includes an expert signal based on user flair (e.g., PhD, JD, MD, CFA, CPA), allowing the project to test whether early comment position matters even when later comments come from verified experts.

## Data and Methods

### Data pipeline

The repository follows a reproducible pipeline:

1. Collect raw Reddit post and comment data.
2. Engineer features, including:
   - posting rank
   - final score rank
   - expert status
   - time since post creation
   - time bins and depth information
3. Compute path-dependence metrics:
   - Spearman correlation between posting order and final score ranking
   - first-post win rate
   - proportion of statistically significant posts
4. Run statistical analyses:
   - OLS regression with controls
   - Kaplan-Meier survival curves
   - Cox proportional hazards model
   - cross-domain significance tests
   - robustness checks across minimum comment thresholds

### Primary outcome measures

- Spearman rho between posting rank and final score rank
- First-post win rate: whether the earliest comment ultimately has the highest score
- Survival analysis: how long the initial leader remains at the top
- Regression coefficient for posting rank after controlling for expertise, thread size, and domain

## Main Results

### 1. Path dependence is present across the dataset

The core finding is that earlier comments tend to outperform later ones in final rankings. The strongest domain-specific results are:

| Domain | Posts | First-post win rate | Median Spearman rho | % significant |
|---|---:|---:|---:|---:|
| Science | 10 | 80.0% | 0.521 | 30.0% |
| Law | 288 | 14.9% | 0.198 | 12.8% |
| Finance | 269 | 68.4% | 0.333 | 16.7% |
| Medicine | 108 | 100.0% | 0.068 | 0.0% |

Interpretation:

- Science and finance show the clearest early-position effects.
- Medicine appears to exhibit a very high first-comment win rate, but the association is weak as measured by Spearman rho, suggesting a highly skewed distribution rather than a strong monotonic relationship.
- Law shows a weaker but still non-zero early-position effect.

### 2. OLS regression confirms a statistically robust timing effect

The regression analysis includes posting rank as the key predictor while controlling for:

- expert status
- post popularity
- comment depth
- thread size
- domain fixed effects

The model estimated:

- Baseline: coefficient = 0.2664, p < 0.001
- With controls: coefficient = 0.1608, p < 0.001
- With domain fixed effects: coefficient = 0.1643, p < 0.001

This means that even after adjusting for relevant confounders, earlier posting order remains a significant predictor of final rank.

### 3. Survival analysis suggests that rankings lock in relatively quickly

The survival analysis found a displacement rate of 49.2% across 675 eligible posts. The Cox proportional hazards model showed a strong relationship between leader status and rank stability, with the covariate for log thread size significantly increasing hazard of displacement, and a strong domain effect for law. The overall model had a concordance of 0.74, indicating moderately strong predictive performance.

This suggests that initial leaders often maintain their advantage for a meaningful window after a thread is created, and the effect depends on domain context and conversation scale.

### 4. Cross-domain differences are significant

A Kruskal-Wallis test reported:

- H = 42.8870
- p < 0.001

This indicates that the strength of the early-position effect differs meaningfully across domains. Pairwise comparisons show the strongest contrast between law and finance, suggesting that domain-specific norms and expertise signals may systematically change how early comments influence final outcomes.

### 5. Robustness checks support the main conclusion

Across minimum comment thresholds of 3, 5, 10, and 20 comments, the median Spearman rho remained consistently positive and nontrivial:

- threshold 3: rho = 0.261
- threshold 5: rho = 0.291
- threshold 10: rho = 0.315
- threshold 20: rho = 0.333

This robustness indicates that the observed path dependence is not an artifact of a single threshold or small-thread effect.

## Interpretation

The results provide evidence that early comment position is associated with higher final score ranking, even after controlling for expert status and other confounders. The pattern is strongest in science and finance, where the timing signal appears particularly salient. In contrast, medicine shows a high first-post win rate but comparatively weak rank-order correlation, suggesting that the effect may be driven by concentrated early attention rather than a consistent ordering pattern.

These findings are consistent with a model in which Reddit’s attention dynamics produce path dependence: early comments accumulate visibility and momentum, and that advantage compounds as the thread evolves. This does not prove that timing alone determines quality, but it suggests that the platform’s structure can amplify early-position advantages and may reduce the influence of later, potentially higher-quality contributions.

## Limitations

- The sample sizes vary substantially by domain, especially in science and medicine.
- The project uses observed Reddit post/comment data rather than a randomized experimental design.
- Expert status is approximated from flair text, which may not perfectly capture real expertise.
- The analysis is observational and therefore cannot fully separate causal timing effects from other correlated features.

## Repository Outputs

The final analysis generates and stores output in the project’s data folders:

- [data/analysis/final_summary.csv](data/analysis/final_summary.csv)
- [data/analysis/regression_summary.txt](data/analysis/regression_summary.txt)
- [data/analysis/cox_summary.csv](data/analysis/cox_summary.csv)
- [data/analysis/robustness_checks.csv](data/analysis/robustness_checks.csv)
- [data/plots](data/plots)

## Reproducibility

To reproduce the analysis locally:

```bash
python src/feature_engineering.py
python src/path_dependence.py
python src/analysis.py
```

## Conclusion

This project provides evidence that early comment timing meaningfully predicts final ranking outcomes on Reddit, with domain-specific variation in the strength of the effect. While not definitive proof of an information-quality problem, the results strongly suggest that Reddit’s visibility dynamics create path dependence and may favor early contributors even when later experts contribute higher-quality responses.
