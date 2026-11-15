# BRACE: Reliable Credit Recommendations Under Model Retraining

CSI 5328 Artificial Intelligence final project, Baylor University, Fall 2026.
Team 3: Phillip Vogt and Jack Fontenot. Presentation: November 20.

## The project in plain terms

When a bank rejects a credit applicant, the applicant wants to know what to change to get approved. A counterfactual recommendation answers that, for example "lower your credit card utilization from 60% to 35%." The problem is that banks retrain their models regularly, so advice that works today can stop working after the next update, and an applicant who followed it exactly can still be denied.

BRACE (Bootstrap Reliable Actionable Counterfactual Explanations) makes advice that is more likely to survive retraining. It requires a recommendation to be approved by the deployed DNN and by several bootstrap copies of it at once (each trained on a resampled copy of the data, the bagging idea), with a safety buffer past the approval line (a hinge loss margin, as in the SVM lectures). The search only changes features an applicant can actually control, and it uses projected gradient descent so every point the continuous search visits stays inside the allowed values (count features are rounded and checked again at the end).

The main question: does demanding agreement from several model copies make the advice keep working after retraining better than standard methods that use one model?

## Setup

1. Clone the repo (https://github.com/jaackfont05/AIFinalProject) and open the project folder in PyCharm.
2. Create the environment with Python 3.12 (PyTorch does not support 3.15 yet):
   ```
   conda create -n brace python=3.12 -y
   conda activate brace
   pip install -r requirements.txt
   ```
3. In PyCharm, set the interpreter to the brace environment (Settings, Project, Python Interpreter, Add Local Interpreter, Select existing, then the path printed by `which python` while brace is active).
4. Run the notebooks in the `notebooks` folder in order. `03_models.ipynb` trains 99 models and takes about 15 to 40 minutes depending on the computer. It must be run once before `04_recourse.ipynb`, because the trained models are not stored on GitHub.

## Notebooks

| Notebook | What it does | Status |
|---|---|---|
| 01_data.ipynb | Loads and cleans HELOC, Give Me Some Credit, and Lending Club | Done |
| 02_synthetic.ipynb | Builds the synthetic dataset from Lending Club statistics and a known approval rule | Done |
| 03_models.ipynb | DNN training, bootstrap ensemble, and retrained future models | Done |
| 04_recourse.ipynb | BRACE and the baselines (Wachter, DiCE, Growing Spheres) | Done |
| 05_experiments.ipynb | Main results, ablation, and sensitivity analysis | Done |
| 06_figures.ipynb | Tables and figures for the report and slides | Done |

Each notebook starts with a summary cell, and every code cell has comments explaining what it does and why.

## Repository layout

| Path | Contents |
|---|---|
| notebooks/ | The project notebooks, run in order |
| data/clean/ | Cleaned and split datasets used by every notebook (tracked) |
| data/raw/ | Original downloads, only needed to rerun 01_data (not tracked) |
| models/ | Trained model weights, splits, and scalers written by 03_models (not tracked, rerun 03 to create) |
| results/ | Small result tables and figures for the report and slides (tracked) |
| results/figures/ | The nine report and slide figures from 06_figures (PNG, 200 dpi) |
| results/environment.txt | Python and package versions from the latest run (written by 06_figures) |
| results/06_tables.md | The main tables in Markdown, ready to paste into the report |
| Docs/ | The submitted proposal (PDF) and its text (Proposal.md) |
| requirements.txt | Python packages for the brace environment |

## Data

The cleaned and split datasets are already in `data/clean`, so nobody needs the raw files unless they want to rerun `01_data.ipynb`. To rerun it, put these in `data/raw`:

| File name in data/raw | Source |
|---|---|
| heloc_dataset_v1.csv | FICO HELOC dataset, Explainable Machine Learning Challenge (also on OpenML, ID 45554) |
| cs-training.csv | https://www.kaggle.com/competitions/GiveMeSomeCredit |
| loan.csv | https://www.kaggle.com/datasets/wordsforthewise/lending-club (unzip the download and move loan.csv here) |

`data/raw` is not tracked by git because loan.csv is over 1 GB.

### Cleaned datasets

Every file uses the same label convention: `y = 1` means a good outcome and `y = 0` a bad one. The exact outcome differs by dataset: HELOC's RiskPerformance flag (Good or Bad), GMSC's absence of a serious delinquency (90 or more days past due) within two years, and Lending Club's Fully Paid against Charged Off. The data records loan outcomes, not bank decisions, so "approved" and "rejected" in this project always mean decisions made by our own models (simulated approvals).

**Split before fitting.** 01_data applies the fixed cleaning rules (error codes, ranges, column choices) to all rows, then splits, and only then fits anything learned from the data (medians, the HELOC replacement maximum, the z score thresholds) on the training split alone. The held back and test splits use the training values, so no information from them leaks into the deployed model or its scaler.

| File | Rows | Nondefault rate | Features | Role |
|---|---|---|---|---|
| heloc_train.csv | 5,922 | 48.0% | 23 | Deployed model and bootstrap copies (60%) |
| heloc_new.csv | 1,974 | 48.0% | 23 | Held back batch for the added_data scenario (20%) |
| heloc_test.csv | 1,974 | 48.0% | 23 | Test applicants (20%) |
| gmsc_train.csv | 70,287 | 93.1% | 10 | Deployed model (60%) |
| gmsc_new.csv | 23,428 | 93.1% | 10 | added_data batch (20%) |
| gmsc_test.csv | 23,432 | 93.1% | 10 | Test applicants (20%) |
| lc_train.csv | 39,046 | 84.0% | 19 | Deployed model (80% of 2012 and 2013) |
| lc_test.csv | 9,789 | 84.1% | 19 | Test applicants (20% of 2012 and 2013) |
| lc_late.csv | 48,327 | 80.3% | 19 | 2014 and 2015 loans for the later_years scenario |
| synth_year1_clean.csv | 50,000 | 82.3% | 9 | Synthetic, with a known true rule |
| synth_year2_none, small, medium, large_clean.csv | 50,000 each | 82.4%, 81.5%, 79.9%, 76.6% | 9 | New applicants labeled with the unchanged rule (none, the control) or a shifted rule |
| synth_rules.csv | | | | The true weights for year 1 and each shift |

The splits are stratified by label with seed 26. Lending Club's 19 columns include issue_year, which 03 drops from the features (18 used).

## Design decisions (use these for the report)

### HELOC
| Decision | Reason | Effect |
|---|---|---|
| Drop rows where every feature is -9 | No credit file at all, so there is nothing to learn or change | 588 rows removed (10,459 to 9,871) |
| Replace -7 with the training split maximum in the two "months since" columns | -7 means the event never happened, which is the best case, so it is not missing | Training maxima 81 and 24 months, applied to every split |
| Treat -8 and leftover -9 as missing and fill with the training split median | They truly are missing, and the median is not pulled by skewed values (L2) | Largest gap: NetFractionInstallBurden |

### Give Me Some Credit
| Decision | Reason | Effect |
|---|---|---|
| Drop past due counts of 96 or 98 | These are error codes, not counts | 269 rows |
| Keep utilization up to 2 | Values from 1 to 2 are real and high risk (39% default), and above 2 the default rate falls, which signals errors | 371 rows |
| Keep debt ratio up to 5 | Above 5 is almost always raw debt dollars stored when income is missing | 29,522 rows (27,294 of the 29,646 above 5 had missing income) |
| Drop remaining missing incomes | Income is a changeable feature, so a filled in median would produce made up advice | 2,341 rows |
| z score rule on income (L2), threshold from the training split | Removes extreme incomes above $56,701 a month | 153, 52, and 48 rows (train, new, test) |
| Check | The default rate stays at about 6.9%, so no group was removed by accident | |

### Lending Club
| Decision | Reason | Effect |
|---|---|---|
| Load only application time columns | Columns recorded after the loan (payments, recoveries, interest rate) would leak the answer | 19 of 145 columns |
| Keep finished loans only | Current loans have no known outcome | 2,260,668 to 1,303,638 |
| Individual applications only | Joint applications mix two people's finances | 23,244 removed |
| Loans issued 2012 to 2015 | Each year has 53,000 or more finished loans and most had time to finish. Loans from 2016 to 2018 are mostly unfinished, which biases them (2018 shows a misleading 14% default rate) | 782,551 loans |
| Median fill for emp_length, mort_acc, revol_util, medians from the training split | Standard L2 imputation | Applied to every split |
| z score rule on the five dollar and ratio columns only, thresholds from the training split | Count columns are excluded because most values are 0, so the rule would remove the riskier borrowers the model needs | 40,000, 10,000, 50,000 to 39,046, 9,789, 48,327 |
| Sample 25,000 per year, then split | Equal years keep the time based retraining fair | 2012 and 2013 split 80/20 into train and test; 2014 and 2015 held back as lc_late |

### Synthetic data
| Decision | Reason |
|---|---|
| One synthetic dataset | The proposal allows at most one, and the other three are real |
| Features drawn with L1 distributions (Gaussian, Poisson, Binomial) using Lending Club statistics | Makes synthetic borrowers look like real ones, and every number traces back to real data |
| Default probability is a sigmoid of a known weighted sum (L3) | Gives a true rule, so recommendations can be checked against reality |
| Intercept of -1.9 | Matches the Lending Club training default rate (17.7% vs 16.0%) |
| Year 2 uses new applicants and a shifted rule at three sizes, plus a control with the unchanged rule | Gives a dial for how much the lender's world changes. The control uses the same year 2 applicants, so it mostly isolates the rule change, but each scenario's labels are drawn separately |

Known limitation to state in the report: the count features have a smaller spread than in Lending Club because a Poisson's spread is fixed by its mean.

### Models (03_models)
| Decision | Reason | Effect |
|---|---|---|
| DNN built like the L5 ANN class: two ReLU hidden layers, sigmoid output, BCELoss, SGD | Matches the course code, and a DNN gives BRACE a model whose gradients autograd can follow | One class, `ANN`, for every model |
| Added a `score()` method that returns the value before the sigmoid | The BRACE hinge loss works on this raw score, like the SVM hinge loss on w transpose x plus b | A score above 0 means approved |
| Random oversampling of the smaller class, training data only | Without it, a GMSC model can approve nearly everyone and still look accurate | Balanced classes for every model, real class mix in the test set |
| One StandardScaler per dataset, fit on the deployed training data (during tuning, a separate scaler fit on the inner training part) | Every model reads the same z scores, so the BRACE search box means the same thing for all of them | Future models reuse it too, a controlled assumption |
| Tuning grid: learning rate 0.1 or 0.01, layers (16, 8) or (32, 16), scored by validation ROC AUC | Keeps tuning at course level and never touches the test set | Chosen settings in `models/model_config.csv` |
| Lending Club deployed model uses 2012 and 2013 loans only | Leaves 2014 and 2015 as real future data | issue_year is dropped from the features (18 features) |
| 10 bootstrap copies, `train.sample(frac=1, replace=True)` | The BRACE ensemble (bagging) | 04 and 05 can use the first 1, 3, 5, or 10 for the sensitivity analysis |
| 5 future models per retraining scenario | Five retrained models per scenario, used with a paired bootstrap over applicants and models | resample for all, plus added_data (HELOC, GMSC), later_years (Lending Club), shift_none, small, medium, large (synthetic) |

Deployed model results on the test set:

| Dataset | ROC AUC | Accuracy | Simulated approval rate | Rejected applicants |
|---|---|---|---|---|
| HELOC | 0.798 | 0.724 | 45.3% | 1,080 |
| GMSC | 0.862 | 0.774 | 73.3% | 6,268 |
| Lending Club | 0.657 | 0.618 | 58.3% | 4,078 |
| Synthetic | 0.782 | 0.707 | 63.0% | 3,698 |

Numbers can shift slightly in the third decimal on a different computer. The tables in `results/` hold the official values, from the full run on Phillip's MacBook (versions in `results/environment.txt`).

### Recourse (04_recourse)
| Decision | Reason | Effect |
|---|---|---|
| Feasibility rule for every feature: fixed, both, up, down, months, years | Advice must be something an applicant can do within 12 months, and past history cannot change | Table in `results/04_feasibility_rules.csv` |
| Changeable features move within z of plus or minus 3, clipped to the training range | Keeps advice within what real applicants look like | A box per applicant, enforced by projection after every Adam step |
| Cross feature links (level, growth, window) | Per feature boxes allowed impossible profiles, such as more inquiries excluding the last 7 days than total inquiries, or new satisfactory trades without new total trades | Applied inside the search and again at the end, for every method |
| Count features rounded to whole numbers, away from the current value, then checked again | Advice like 1.6 inquiries is not actionable | `results/04_feasibility_check.csv` shows 0 fractional counts, 0 broken links, 0 values outside the box |
| One search function for BRACE, the Wachter-style baseline, and the ablations | The set of models and the margin define each method | wachter (Wachter-style: single model, zero margin, not a full reproduction of Wachter et al.), margin_only, ensemble_only, brace, plus B and margin variants |
| Cost weight lam tuned per method on 200 dev applicants from the training split | Gives every method the same tuning rule and keeps the test applicants out of tuning | Rule: largest lam whose dev coverage is within 2 points of the best; table in `results/04_lambda_tuning.csv`. A second dev sample picks the same lam in 23 of 32 settings, and in 14 of 16 for the four core methods (the exceptions are Wachter-style and ensemble only on GMSC; `results/04_lambda_stability.csv`). Several synthetic choices sit at the top of the grid (0.3) |
| Hinge loss averaged over models | An earlier summed version silently gave ensembles a weaker cost penalty; averaging plus per method lam tuning fixes that | Same tuning rule for every method |
| Soft margin | The margin is a penalty in the loss; acceptance only needs every score above 0 | The 04 summary reports min_score and the share reaching the full margin |
| Greedy cleanup after the search | Adam nudges every feature a little, so changes that do not lower the loss are undone | A change is only undone if no model drops below the margin (or below the buffer already reached) |
| Constrained Growing Spheres written by hand, DiCE-random from dice-ml, both with the same boxes and links | Baselines follow the same rules as BRACE | Growing Spheres rings grow to the far corner of each box, and its sparsify step repairs the links before the approval check; DiCE uses the binary sparsity option, and any DiCE error other than "no counterfactual found" stops the run |
| 300 rejected test applicants per dataset, a new evaluation draw made after development | Same people for every method. It excludes the development sample under the current models, but since cleaning and models changed between revisions, it is a new draw, not a certified untouched holdout | `results/recourse/<dataset>_applicants.csv` |
| Budget limit U per dataset from development data | Fixes the cost budget range before the test results are seen | 95th percentile of the dev recommendation costs, `results/04_budget_limit.csv` |
| brace_no_cleanup | Module ablation of the cleanup step | Same models, margin, and lam as BRACE |

Before retraining, BRACE asks for larger changes than the Wachter-style baseline (1.6 to 3.0 times the cost) and covers fewer HELOC applicants (65% vs 88%) and GMSC applicants (55% vs 71%), because all 11 models must approve. margin_only, with its own tuned lam, covers 89% and 71%.

### Experiments (05_experiments)

`results/05_budget_auc.csv` is from an earlier revision and is superseded by `05_budget_area.csv` and `05_budget_comparisons.csv`. Delete it if it is still in the folder.
| Decision | Reason |
|---|---|
| Overall success as the primary metric | Counts both failing to help someone and giving advice that breaks, as in the proposal |
| Validity among found recommendations reported separately | Isolates how durable the advice is |
| 95% t intervals over the 5 future models in the tables; a paired bootstrap over applicants and future models (2,000 draws) for every comparison | The bootstrap also covers which applicants were sampled, and pairing removes model to model noise |
| Budget filtered success | An applicant counts only if the existing recommendation is approved by the future model and costs at most the budget (standardized L1 change, not dollars), so every method faces the same effort limit. It filters existing recommendations and does not rerun any method with the budget enforced | H2 uses the exact normalized area from 0 to U (`results/05_budget_area.csv`, `results/05_budget_comparisons.csv`) |
| Exploratory matched cost test kept as a secondary check | Similar average costs but different applicants served | Not used for H2 |
| margin_only in the headline table | It is the strongest simple competitor and beats BRACE on HELOC and GMSC overall success |
| Cleanup ablation | Shows what the cleanup step adds (`results/05_cleanup_ablation.csv`) |
| No shift control check | BRACE's lead over Wachter-style under shift_none minus under shift_medium, reported beside H3 (`results/05_no_shift_control.csv`) |
| True default probability on the synthetic data | Checks that the advice makes applicants safer, not just that it fools the models |

Results:

| Hypothesis | Result |
|---|---|
| H1: BRACE beats Wachter-style and DiCE-random on overall success under new data | Holds on all 4 datasets |
| H2: the ensemble helps at an equal cost budget (BRACE vs margin_only, budget filtered area) | Holds on 1 of 4 (synthetic, small: +0.018 [+0.003, +0.032]); margin only is better on the other three |
| H3: BRACE's lead is smaller under new data than under resample | Partial support: clear on the synthetic data, borderline on GMSC (lower end +0.001), inconclusive on HELOC and Lending Club |

Intervals are paired bootstrap 95% intervals, nominal and not adjusted for multiple comparisons. An interval that crosses 0 means no clear difference, not equality.

Overall success under new data (BRACE vs margin only vs Wachter-style vs DiCE-random): HELOC 0.645 vs 0.756 vs 0.465 vs 0.307, GMSC 0.546 vs 0.649 vs 0.399 vs 0.469, Lending Club 0.971 vs 0.960 vs 0.536 vs 0.509, Synthetic medium shift 0.981 vs 0.977 vs 0.639 vs 0.739. Margin only beats BRACE on HELOC and GMSC; the other two comparisons are inconclusive. On budget filtered success, BRACE is below Wachter-style on all four datasets, and ensemble only is ahead of margin only on GMSC, Lending Club, and the synthetic data. The last cell of 05 explains every finding in plain language for the report.

### Figures (06_figures)
| File | What it shows | Use |
|---|---|---|
| fig1_motivation.png | Decisions that change after retraining | Introduction |
| fig2_overall_success.png | Overall success after retraining, BRACE vs margin only and the baselines | Main result |
| fig3_validity.png | Recommendations still approved after retraining | Main result |
| fig4_cost_tradeoff.png | Cost against validity for each method | Price of robustness |
| fig5_ablation.png | The 2 by 2 ablation, overall success and validity | Ablation |
| fig6_sensitivity.png | Effect of the number of bootstrap copies (0, 3, 5, 10) and of the margin | Sensitivity |
| fig7_shift_size.png | Validity as the synthetic rule shifts, with the no shift control | Sensitivity |
| fig8_true_risk.png | True default risk before and after following each method's advice | Synthetic check |
| fig9_cost_budget.png | Budget filtered success of each method's recommendations, including ensemble only | Comparison at equal effort |

BRACE is blue in every figure. The colors were checked for color blind separation.

## Key numbers for the slides

1. Lending Club starts with 2.26 million loans, and the project uses 97,162 finished individual loans from 2012 to 2015 (25,000 sampled per year, then cleaned).
2. Give Me Some Credit has only 6.9% defaults after cleaning, the hardest case for class imbalance.
3. The synthetic true rule ranks borrowers with an AUC of 0.775, close to real credit models.
4. The year 2 shifts change each applicant's true default probability by 2.4, 5.8, and 10.9 percentage points on average (small, medium, large).
5. Retraining changes decisions: 3% to 16% of test applicants get a different answer from a retrained model, and 1% to 7% go from approved to rejected.
6. On the synthetic data, changed decisions grow with the shift: 3.6% (resample), 4.4% (new applicants, unchanged rule), 5.7% (small), 10.3% (medium), 15.7% (large).
7. At least one of the 10 bootstrap copies disagrees with the deployed model on 11% (GMSC, synthetic) to 30% (Lending Club) of applicants, which shows how unreliable a single model's answer is near the approval line.
8. After retraining on new data, among applicants who got a recommendation, 97% to 100% of BRACE's recommendations are still approved, against 53% to 64% for Wachter-style, 51% to 74% for DiCE-random, and 85% to 98% for margin only.
9. BRACE beats Wachter-style and DiCE-random on overall success on all four datasets.
10. In these experiments, a margin past the approval line raises durability the most. With every method's cost weight tuned by the same rule, margin only (no ensemble) beats BRACE on overall success on HELOC and GMSC, and the other two comparisons are inconclusive.
11. The ensemble trades coverage for validity: HELOC coverage is 65% for BRACE against 89% for margin only.
12. Under an equal cost budget, BRACE is below margin only on three datasets and slightly above it on the synthetic data, and below Wachter-style on all four. BRACE asks for 1.6 to 3.0 times Wachter-style's cost.
13. On the synthetic data, under our own generator's rule, following BRACE's advice lowers the true chance of default from 33% to 8.1%, against 8.2% for margin only and 18.0% for Wachter-style.

## Course methods used so far

| Method | Course source |
|---|---|
| Null values: isna, dropna, fillna with the median | Grad ML L2 |
| Duplicate checks | Grad ML L2 |
| z score outlier rule | Grad ML L2 slide 32 |
| concat and groupby | Grad ML L2 |
| Gaussian, Poisson, and Binomial distributions | Grad ML L1 |
| Sigmoid of a weighted sum | Grad ML L3 |
| Standardization (x minus mean, divided by standard deviation) | Grad ML L2 |
| Bootstrap resamples and bagging to reduce variance | Big Data ensemble learning notes |
| Constants at the top, simple loops | Big Data HW1 and HW2 style |
| ANN class (nn.Module, nn.Linear, ReLU, sigmoid), BCELoss, SGD, the training loop | Grad ML L5 and HW4 |
| Dataset and DataLoader mini batches | Grad ML HW4 |
| train_test_split and StandardScaler (fit on train, transform on test) | Grad ML L3 and HW4 |
| Accuracy, precision, recall, F1, ROC AUC, confusion matrix | Grad ML L3 and HW4 |
| Hinge loss idea behind score() | Grad ML L4 SVM |
| Hinge loss with a margin, averaged over models | Grad ML L4 SVM |
| Gradient descent with Adam and autograd | Grad ML L5 |
| 95% t confidence intervals, paired differences | Grad ML L1 parameter estimation |
| Bootstrap resampling for confidence intervals | Big Data ensemble learning notes (bootstrap) |
| k nearest neighbors distance (plausibility) | Summer ML course |
