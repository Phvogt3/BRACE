# AI Final Project Proposal

Phillip Vogt and Jack Fontenot

## Background and Motivation

**Problem importance.** When a lender denies credit, Regulation B requires the lender to explain why. A counterfactual recommendation from the lender can tell the applicant what they can change to be approved, such as lowering their credit card utilization or leaving older accounts open. Lenders must retrain their models often, so an applicant who follows the given advice can still be denied if a model is retrained, and deep neural networks shift the most between retrainings.

**Limitations of prior work.** Wachter et al. and DiCE build recommendations for one fixed model, so nothing protects the applicant if and when that model is retrained. ROAR handles retraining with a worst case optimization that is complex and very slow, and recent ensemble methods are rarely tested with limits on what a credit applicant can actually change.

**Proposed method.** BRACE finds the smallest change that several versions of a DNN trained on credit decisions all approve, where each version is trained on a bootstrap resampling of the credit data. The change must clear the decision boundary by a hinge loss margin and may only touch the features that an applicant can change.

**Expected contributions.**

1. Feasibility rules for four credit datasets that mark which features an applicant can change.
2. BRACE, a bootstrap DNN ensemble with a hinge loss margin, solved with projected gradient descent.
3. A test of whether the collection helps beyond the margin alone.
4. A comparison between the output and three baselines under simulated retraining.

## Proposed Method

Rejected applicant → Feasibility rules → DNN and bootstrap copies → Projected gradient descent → Recommendation → Check on retrained DNNs

The core components of this model are a DNN with ten bootstrap copies trained on resampled data, and a projected gradient descent search that changes the applicant's features while the network weights stay fixed. Each step lowers a hinge loss averaged over all the models plus a penalty on the size of the change, then snaps the applicant back into the allowed feature ranges. Our method assumes a fixed approval threshold of 0.5 and that previous credit history cannot change. It improves on prior work by targeting retraining with a simpler method than ROAR, and by enforcing feasibility rules that the Wachter and DiCE methods do not employ.

## Planned Validation

**Datasets.** The FICO HELOC dataset (about 10,459 applications) was released for an explainable credit challenge, so it fits being used for this project. The Give Me Some Credit dataset (150,000 borrowers, about 6.7% defaults) adds scale and class imbalance. The Lending Club dataset (about 2.2 million loans from 2007 to 2018, subsampled to 100,000) has changeable features such as revolving utilization and debt to income ratio, and its loan dates allow for retraining in later years. We will create one synthetic dataset (about 50,000 applicants) from scratch with NumPy, with feature distributions and a default rate matched to Lending Club. Its approval rule is a known weighted sum that shifts between two simulated years, so true validity and the size of the change are both known.

**Baselines.** Wachter et al. is the standard gradient based method. DiCE is the most widely used open source counterfactual library. Growing Spheres is a random search that needs no gradients, so it represents model agnostic methods.

**Metrics.** The main metric is the share of rejected applicants whose recommendation is still approved by the ten retrained DNNs, with failed searches counted as misses. Supporting metrics are coverage, cost (size of the change), sparsity (features changed), and runtime. Retraining uses bootstrap resampling and added data, plus later loan years on Lending Club, and synthetic recommendations are also checked against the true rule. An ablation turns the ensemble and the margin on and off, and a sensitivity analysis varies the ensemble size and margin, along with the shift size on the synthetic data.

**Expected results.** BRACE should keep more recommendations valid after retraining than Wachter and DiCE on at least three of the four datasets, and this is refuted if it falls short on two or more. The ensemble should help beyond the margin alone, and this is refuted if removing it does not lower validity after retraining.

## Timeline

| Week of | Milestone |
| --- | --- |
| Nov 2 | Data and synthetic set |
| Nov 9 | BRACE and baselines |
| Nov 16 | Main experiments |
| Nov 23 | Ablation, sensitivity |
| Nov 30 | Report and slides |

## References

- *All Lending Club Loan Data.* Kaggle, [www.kaggle.com/datasets/wordsforthewise/lending-club](https://www.kaggle.com/datasets/wordsforthewise/lending-club). Accessed 2 Nov. 2026.
- Consumer Financial Protection Bureau. “§ 1002.9 Notifications.” *Regulation B: Equal Credit Opportunity Act*, 12 C.F.R. § 1002.9, [www.consumerfinance.gov/rules-policy/regulations/1002/9/](https://www.consumerfinance.gov/rules-policy/regulations/1002/9/).
- Credit Fusion, and Will Cukierski. *Give Me Some Credit.* Kaggle, 2011, [www.kaggle.com/competitions/GiveMeSomeCredit](https://www.kaggle.com/competitions/GiveMeSomeCredit).
- FICO. *Explainable Machine Learning Challenge: Home Equity Line of Credit (HELOC) Dataset.* 2018. OpenML, dataset 45554, [www.openml.org/search?id=45554&type=data](https://www.openml.org/search?id=45554&type=data).
- Laugel, Thibault, et al. “Comparison-Based Inverse Classification for Interpretability in Machine Learning.” *Information Processing and Management of Uncertainty in Knowledge-Based Systems*, Springer, 2018.
- Mothilal, Ramaravind K., et al. “Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations.” *Proceedings of the 2020 Conference on Fairness, Accountability, and Transparency*, ACM, 2020.
- Noorani, Erfaun, et al. “Counterfactual Explanations for Model Ensembles Using Entropic Risk Measures.” *Proceedings of the 24th International Conference on Autonomous Agents and Multiagent Systems*, 2025.
- Upadhyay, Sohini, et al. “Towards Robust and Reliable Algorithmic Recourse.” *Advances in Neural Information Processing Systems*, vol. 34, 2021.
- Wachter, Sandra, et al. “Counterfactual Explanations without Opening the Black Box: Automated Decisions and the GDPR.” *Harvard Journal of Law and Technology*, vol. 31, no. 2, 2018.
