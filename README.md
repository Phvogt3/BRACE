# BRACE: Reliable Credit Recommendations Under Model Retraining

CSI 5328 Artificial Intelligence final project, Baylor University, Fall 2026.
Team 3: Phillip Vogt and Jack Fontenot. Presentation: November 20.

## The project in plain terms

When a bank rejects a credit applicant, the applicant wants to know what to change to get approved. A counterfactual recommendation answers that, for example "lower your credit card utilization from 60% to 35%." The problem is that banks retrain their models regularly, so advice that works today can stop working after the next update, and an applicant who followed it exactly can still be denied.

BRACE (Bootstrap Reliable Actionable Counterfactual Explanations) makes advice that is more likely to survive retraining. It requires a recommendation to be approved by the deployed DNN and by several bootstrap copies of it at once (each trained on a resampled copy of the data, the bagging idea), with a safety buffer past the approval line (a hinge loss margin, as in the SVM lectures). The search only changes features an applicant can actually control, and it uses projected gradient descent so every step stays inside the allowed values.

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
4. Run the notebooks in the `notebooks` folder in order. `03_models.ipynb` trains 94 models and takes about 10 to 30 minutes depending on the computer. It must be run once before `04_recourse.ipynb`, because the trained models are not stored on GitHub.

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
| data/clean/ | Cleaned datasets used by every notebook (tracked) |
| data/raw/ | Original downloads, only needed to rerun 01_data (not tracked) |
| models/ | Trained model weights, splits, and scalers written by 03_models (not tracked, rerun 03 to create) |
| results/ | Small result tables and figures for the report and slides (tracked) |
| results/figures/ | The eight report and slide figures from 06_figures (PNG, 200 dpi) |
| results/06_tables.md | The main tables in Markdown, ready to paste into the report |
| Docs/ | The submitted proposal (PDF) and its text (Proposal.md) |
| requirements.txt | Python packages for the brace environment |

## Data

The cleaned datasets are already in `data/clean`, so nobody needs the raw files unless they want to rerun `01_data.ipynb`. To rerun it, put these in `data/raw`:

| File name in data/raw | Source |
|---|---|
| heloc_dataset_v1.csv | FICO HELOC dataset, Explainable Machine Learning Challenge (also on OpenML, ID 45554) |
| cs-training.csv | https://www.kaggle.com/competitions/GiveMeSomeCredit |
| loan.csv | https://www.kaggle.com/datasets/wordsforthewise/lending-club (unzip the download and move loan.csv here) |

`data/raw` is not tracked by git because loan.csv is over 1 GB.

### Cleaned datasets

Every file uses the same label convention: `y = 1` means a good risk (approve) and `y = 0` means a bad risk (reject).

| File | Rows | Approval rate | Features | Why it is in the project |
|---|---|---|---|---|
| heloc_clean.csv | 9,870 | 48.0% | 23 | Built by FICO for explainable credit decisions, so it is the core benchmark |
| gmsc_clean.csv | 117,099 | 93.1% | 10 | Large and heavily imbalanced (6.9% defaults) |
| lc_clean.csv | 100,000 | 82.2% | 19 | Changeable features such as utilization and debt ratio, plus loan dates for real time based retraining |
| synth_year1_clean.csv | 50,000 | 82.5% | 9 | Synthetic, with a known true rule |
| synth_year2_small, medium, large_clean.csv | 50,000 each | 81.5%, 79.8%, 77.0% | 9 | New applicants of the same kind, labeled with a shifted rule |
| synth_rules.csv | | | | The true weights for year 1 and each shift |

## Design decisions (use these for the report)

### HELOC
| Decision | Reason | Effect |
|---|---|---|
| Drop rows where every feature is -9 | No credit file at all, so there is nothing to learn or change | 588 rows removed (10,459 to 9,871) |
| Replace -7 with the column maximum in the two "months since" columns | -7 means the event never happened, which is the best case, so it is not missing | 4,664 and 1,855 values |
| Treat -8 and leftover -9 as missing and fill with the median | They truly are missing, and the median is not pulled by skewed values (L2) | Largest gap: NetFractionInstallBurden, 3,419 values |

### Give Me Some Credit
| Decision | Reason | Effect |
|---|---|---|
| Drop past due counts of 96 or 98 | These are error codes, not counts | 269 rows |
| Keep utilization up to 2 | Values from 1 to 2 are real and high risk (39% default), and above 2 the default rate falls, which signals errors | 371 rows |
| Keep debt ratio up to 5 | Above 5 is almost always raw debt dollars stored when income is missing | 29,522 rows (27,294 of the 29,646 above 5 had missing income) |
| Drop remaining missing incomes | Income is a changeable feature, so a filled in median would produce made up advice | 2,341 rows |
| z score rule on income (L2) | Removes extreme incomes above about $50,000 a month | 301 rows |
| Check | The default rate stays at about 6.9%, so no group was removed by accident | |

### Lending Club
| Decision | Reason | Effect |
|---|---|---|
| Load only application time columns | Columns recorded after the loan (payments, recoveries, interest rate) would leak the answer | 19 of 145 columns |
| Keep finished loans only | Current loans have no known outcome | 2,260,668 to 1,303,638 |
| Individual applications only | Joint applications mix two people's finances | 23,244 removed |
| Loans issued 2012 to 2015 | Each year has 53,000 or more finished loans and most had time to finish. Loans from 2016 to 2018 are mostly unfinished, which biases them (2018 shows a misleading 14% default rate) | 782,551 loans |
| Median fill for emp_length, mort_acc, revol_util | Standard L2 imputation | 41,303, 7,494, and 389 values |
| z score rule on the five dollar and ratio columns only | Count columns are excluded because most values are 0, so the rule would remove the riskier borrowers the model needs | 14,279 rows |
| Sample 25,000 per year | Equal years keep the time based retraining fair | 100,000 rows |

### Synthetic data
| Decision | Reason |
|---|---|
| One synthetic dataset | The proposal allows at most one, and the other three are real |
| Features drawn with L1 distributions (Gaussian, Poisson, Binomial) using Lending Club statistics | Makes synthetic borrowers look like real ones, and every number traces back to real data |
| Default probability is a sigmoid of a known weighted sum (L3) | Gives a true rule, so recommendations can be checked against reality |
| Intercept of -1.9 | Matches the Lending Club default rate (17.5% vs 17.8%) |
| Year 2 uses new applicants and a shifted rule at three sizes | Gives a dial for how much the lender's world changes, for the sensitivity analysis |

Known limitation to state in the report: the count features have a smaller spread than in Lending Club because a Poisson's spread is fixed by its mean.

### Models (03_models)
| Decision | Reason | Effect |
|---|---|---|
| DNN built like the L5 ANN class: two ReLU hidden layers, sigmoid output, BCELoss, SGD | Matches the course code, and a DNN gives BRACE a model whose gradients autograd can follow | One class, `ANN`, for every model |
| Added a `score()` method that returns the value before the sigmoid | The BRACE hinge loss works on this raw score, like the SVM hinge loss on w transpose x plus b | A score above 0 means approved |
| Random oversampling of the smaller class, training data only | Without it, a GMSC model can approve nearly everyone and still look accurate | Balanced classes for every model, real class mix in the test set |
| One StandardScaler per dataset, fit on the deployed training data | Every model reads the same z scores, so the BRACE search box means the same thing for all of them | Future models reuse it too |
| Tuning grid: learning rate 0.1 or 0.01, layers (16, 8) or (32, 16), scored by validation ROC AUC | Keeps tuning at course level and never touches the test set | Chosen settings in `models/model_config.csv` |
| Lending Club deployed model uses 2012 and 2013 loans only | Leaves 2014 and 2015 as real future data | issue_year is dropped from the features (18 features) |
| 10 bootstrap copies, `train.sample(frac=1, replace=True)` | The BRACE ensemble (bagging) | 04 and 05 can use the first 1, 3, 5, or 10 for the sensitivity analysis |
| 5 future models per retraining scenario | Five runs for the 95% t confidence intervals | resample for all, plus added_data (HELOC, GMSC), later_years (Lending Club), shift_small, medium, large (synthetic) |

Deployed model results on the test set:

| Dataset | ROC AUC | Accuracy | Approval rate | Rejected applicants |
|---|---|---|---|---|
| HELOC | 0.797 | 0.723 | 45.2% | 1,082 |
| GMSC | 0.853 | 0.777 | 74.0% | 6,082 |
| Lending Club | 0.655 | 0.615 | 57.8% | 4,224 |
| Synthetic | 0.773 | 0.700 | 63.1% | 3,690 |

Numbers can shift slightly in the third decimal on a different computer. The tables in `results/` hold the values from the latest run.

### Recourse (04_recourse)
| Decision | Reason | Effect |
|---|---|---|
| Feasibility rule for every feature: fixed, both, up, down, months, years | Advice must be something an applicant can do within 12 months, and past history cannot change | Table in `results/04_feasibility_rules.csv` |
| Changeable features move within z of plus or minus 3, clipped to the training range | Keeps advice within what real applicants look like | A box per applicant, enforced by projection after every Adam step |
| One search function for BRACE, Wachter, and the ablations | Only the set of models and the margin differ, so the comparison is clean | wachter, margin_only, ensemble_only, brace, plus B and margin variants |
| Hinge loss summed over models, not averaged | With an average, the last models that still rejected barely pulled and the search stalled | Ensemble coverage on HELOC rose from 4% to 88% |
| Greedy cleanup after the search | Adam nudges every feature a little, so changes that do not lower the loss are undone | Sparser advice without losing the margin |
| Growing Spheres written by hand, DiCE from dice-ml with the same boxes | Baselines follow the same rules as BRACE | DiCE uses the binary sparsity option (13 s to 0.3 s per applicant) |
| 300 rejected test applicants per dataset | Same people for every method | `results/recourse/<dataset>_applicants.csv` |

Before retraining, BRACE asks for larger changes than Wachter (2 to 5 times the cost) and covers fewer GMSC applicants (54% vs 69%), because all 11 models must approve. The payoff is measured in 05.

### Experiments (05_experiments)
| Decision | Reason |
|---|---|
| Overall success as the primary metric | Counts both failing to help someone and giving advice that breaks, as in the proposal |
| Validity among found recommendations reported separately | Isolates how durable the advice is |
| 95% t intervals over the 5 future models, paired differences for comparisons | Both methods face the same retrained models, so pairing removes model to model noise |
| Matched cost test: brace_m0.5 vs margin_only | Their average costs are about equal, so any gain comes from the ensemble, not from bigger changes |
| True default probability on the synthetic data | Checks that the advice makes applicants safer, not just that it fools the models |

Results:

| Hypothesis | Result |
|---|---|
| H1: BRACE beats Wachter and DiCE on overall success under new data | Holds on all 4 datasets |
| H2: the ensemble helps at matched cost | Holds on HELOC only (1 of 4) |
| H3: BRACE's lead is smaller under new data than under resample | Not supported |

Overall success under new data (BRACE vs Wachter vs DiCE): HELOC 0.90 vs 0.40 vs 0.51, GMSC 0.54 vs 0.41 vs 0.48, Lending Club 1.00 vs 0.52 vs 0.62, Synthetic medium shift 0.99 vs 0.66 vs 0.75. The last cell of 05 explains every finding in plain language for the report.

### Figures (06_figures)
| File | What it shows | Use |
|---|---|---|
| fig1_motivation.png | Decisions that change after retraining | Introduction |
| fig2_overall_success.png | Overall success after retraining, BRACE vs baselines | Main result |
| fig3_validity.png | Recommendations still approved after retraining | Main result |
| fig4_cost_tradeoff.png | Cost against validity for each method | Price of robustness |
| fig5_ablation.png | The 2 by 2 ablation | Ablation |
| fig6_sensitivity.png | Effect of B and of the margin | Sensitivity |
| fig7_shift_size.png | Validity as the synthetic rule shifts | Sensitivity |
| fig8_true_risk.png | True default risk after following the advice | Synthetic check |

BRACE is blue in every figure. The colors were checked for color blind separation.

## Key numbers for the slides

1. Lending Club starts with 2.26 million loans, and the project uses 100,000 finished individual loans from 2012 to 2015.
2. Give Me Some Credit has only 6.9% defaults after cleaning, the hardest case for class imbalance.
3. The synthetic true rule ranks borrowers with an AUC of 0.77, close to real credit models.
4. The year 2 shifts change each applicant's true default probability by 2.4, 5.8, and 11.1 percentage points on average (small, medium, large).
5. Retraining changes decisions: 3% to 17% of test applicants get a different answer from a retrained model, and 1% to 8% go from approved to rejected.
6. On the synthetic data, changed decisions grow with the shift: 3.7% (resample), 6.5% (small), 11.6% (medium), 16.6% (large).
7. At least one of the 10 bootstrap copies disagrees with the deployed model on 11% (GMSC) to 29% (Lending Club) of applicants, which shows how unreliable a single model's answer is near the approval line.
8. After retraining, 99% to 100% of BRACE's recommendations are still approved, against 43% to 69% for Wachter and 58% to 76% for DiCE.
9. BRACE beats Wachter and DiCE on overall success on all four datasets.
10. The price: BRACE asks for changes 2.4 to 5 times larger than Wachter's, and it helps fewer GMSC applicants (54% vs 69%).
11. On the synthetic data, following BRACE's advice lowers the true chance of default from 34% to 6%, against 19% for Wachter.
12. Three bootstrap copies and a margin of 0.5 to 1 give most of the benefit.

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
| Hinge loss with a margin, summed over models | Grad ML L4 SVM |
| Gradient descent with Adam and autograd | Grad ML L5 |
| 95% t confidence intervals, paired differences | Grad ML L1 parameter estimation |
| k nearest neighbors distance (plausibility) | Summer ML course |
