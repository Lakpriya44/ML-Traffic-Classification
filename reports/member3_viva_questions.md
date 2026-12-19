# Member 3 (XGBoost, Random Forest + SVM): likely examiner questions

All numbers are for 14class, 15s, on the corrected 23-feature data, unless stated otherwise.

## Evaluation and data

**1. Why is macro F1 your main metric and not accuracy?**
The classes are imbalanced (VOIP has 2,257 training rows, MAIL has 191). Accuracy is dominated by the big, easy classes.
Macro F1 averages the F1 of all 14 classes equally, so a weak small class pulls it down. Example: Random Forest accuracy 0.865 but macro F1 0.828.

**2. Your accuracy is higher than macro F1 and balanced accuracy. Is that overfitting?**
No. Overfitting would show as a difference between training/CV and test. Our CV and test scores agree (RF 0.835 vs 0.828, SVM 0.834 vs 0.828,
XGBoost 0.847 vs 0.846). The difference between accuracy and macro F1 comes from class imbalance: the large classes are easy (VOIP F1 0.99),
the small VPN classes are hard (VPN-CHAT about 0.70).

**3. What does MCC add?**
MCC uses the whole confusion matrix (all correct and wrong predictions for every class) and is robust to imbalance.
RF 0.850, SVM 0.845, XGBoost 0.867: all high, so the models are good overall, not only on the big classes.

**4. Why StratifiedGroupKFold and not normal KFold?**
Rows with identical features share a `group_id`. Group CV keeps each group in one fold, so an identical flow can never be in both the
training and validation part. Stratified keeps the class proportions similar in every fold.

**5. How do you know you did not tune on the test set?**
All tuning (random search, grid search, curves) used only the training set with 5-fold group CV. The test set is predicted once, after the
settings were fixed. Permutation importance (XGBoost and RF) is also measured on the training CV folds, not on the test set.

**6. Precision vs recall trade-off?**
Precision = how many predicted X are really X; recall = how many real X were found. `class_weight="balanced"` raises recall of small classes
but lowers their precision, so macro F1 did not improve, and we did not use it in any of the three models.

**7. How many features do you use, and why did the number change from 21 to 23?**
23. The 15s, 30s and 120s ARFF headers name the `fiat`/`biat` columns wrongly (what they call `total_fiat` is really `min_fiat`,
`min_fiat` is really `max_fiat`, and so on). With the header names, min ≤ mean ≤ max holds for 0% of rows; with the 60s names it holds
for every row (allowing for rounding of the stored mean). The earlier version kept only the 21 names shared by both headers, which dropped
the real `min_fiat`/`min_biat` from the 15/30/120s files. After renaming by position all 8 files have the same 23 features, and every
tuned model improved (RF 0.811 → 0.828, SVM 0.820 → 0.828, XGBoost 0.824 → 0.846).

## Random Forest

**8. Why is the Random Forest training score almost 1.0?**
Each tree is grown deep on its own bootstrap sample, so it can isolate almost every training row in a leaf. This is by design: averaging many
over-fitted, different trees cancels their individual errors. The honest score is CV (0.835) or OOB (0.834), which agree with test (0.828).
(Training is 0.96–0.99, not exactly 1.0, because some identical flows have different labels.)

**9. What is the OOB score?**
Each tree leaves out about 37% of the rows from its bootstrap sample. Each row is predicted only by the trees that did not see it.
This gives a free validation score. It flattens at about 0.834 after 200 trees.

**10. Does adding more trees cause overfitting?**
No. More trees only make the vote more stable. The OOB curve is flat from 200 to 800 trees; more trees only cost time.

**11. How did you reduce overfitting?**
With `max_depth` and `min_samples_leaf`. The tuned depth 20 and 2 rows per leaf cut the train/CV gap from 0.17 (first version) to 0.13 with a
slightly higher CV score. Going further (leaf 8) cuts the gap to 0.07 but CV falls to 0.811, and depth 2–6 underfits (both scores low and equal).

**12. Tuning did not improve the test score. Was it worth it?**
Yes. The test score stayed about the same (0.826 → 0.828), but the model is less over-fitted, and the settings are now chosen by a validated,
reproducible procedure. It also shows that the default forest was already close to its limit. The learning curve gains little over the last
step, so better features would probably help more than more tuning.

**13. Why RandomizedSearchCV and not GridSearchCV for the forest?**
The full grid has 4,032 combinations × 5 folds. 40 random combinations found a setting within the CV noise of the best ones (top 10 within 0.012), in about 10 minutes.

**14. Which features matter most?**
Permutation importance on the training CV folds: `flowBytesPerSecond`, `min_biat`, `min_flowiat`, `min_fiat`, `duration`. Impurity importance agrees on
the top features. Permutation is more trustworthy because impurity importance favours features with many distinct values. `min_fiat` and `min_biat`
were the features missing before the column-name fix.

## SVM

**15. Why does the SVM need scaling but the forest does not?**
An SVM uses distances between points; without scaling, a feature with values up to hundreds of millions dominates. Trees only compare one feature
with a threshold, so the scale does not matter. `log1p` first squashes the very skewed rate features, then `StandardScaler`; both are inside the Pipeline so each CV fold fits its own scaling.

**16. What does C do?**
C is the penalty for misclassified training points. Small C = wide, soft margin, simple model (C=0.01: train and val both 0.25, underfitting).
Large C = narrow margin that tries to fit every point (C=1000: train 0.956, val 0.830, gap grows). Best C=100.

**17. What does gamma do?**
Gamma sets how far a single point's influence reaches in the RBF kernel. Small gamma = smooth boundary (gamma 0.001: 0.62/0.61, underfitting);
large gamma = wiggly boundary around single points (gamma 3: train 0.957, val 0.828, overfitting). Best gamma=1.

**18. How do you know the boundary is non-linear?**
Linear SVM: CV macro F1 0.624 (train 0.633, both low: underfitting). RBF: 0.834. Logistic Regression (also linear) stays far lower too
(test macro F1 0.593 even after log1p and tuning).

**19. Why the 30% subsample?**
SVM training time grows faster than linearly with rows, and polynomial and linear kernels with large C are slow (up to 13 s per fit on the subsample,
29 s and 81 s on the full training set). The coarse search on a stratified 30% subsample found the best region (RBF, C=100, gamma=1); a refined
grid around it on the full training set confirmed it (CV 0.834).

**20. What are support vectors and why are there so many?**
They are the training points on or inside the margin; only they define the boundary. 5,883 (41% of training rows) is a lot, because classes such as
BROWSING / VPN-BROWSING overlap. It also makes prediction slower (0.31 ms per flow).

**21. What is the `max_iter=1,000,000` in the pipeline?**
A safety limit. Some extreme polynomial settings (very large C and gamma) never converge and would run for hours. Normal settings finish well before it; the best model is not affected.

## XGBoost

**22. Why is XGBoost the best model?**
Boosting adds small trees one after another, each fixing the mistakes of the previous ones, with built-in regularization. Test macro F1 0.846
(CV 0.847 ± 0.005) is about 0.02 above the Random Forest, SVM and MLP (0.827 to 0.828), which is more than the CV standard deviations.

**23. Were the XGBoost settings tuned for every timeout?**
No. They were tuned on 15s and reused for 30s, 60s and 120s, so those rows show how the 15s settings transfer (0.835, 0.822, 0.806).

## Comparison

**24. Which model is best?**
On test macro F1: XGBoost 0.846, Random Forest 0.828, SVM 0.828, MLP 0.827, Logistic Regression 0.593. XGBoost also has the best accuracy,
balanced accuracy and MCC. Between my RF and SVM: same macro F1; the SVM has the higher balanced accuracy (0.828 vs 0.821) and the smaller
train/CV gap (0.11 vs 0.13), the forest the higher accuracy and MCC.

**25. Why do all models confuse BROWSING and VPN-BROWSING?**
Browsing inside and outside a VPN has very similar timing patterns; the VPN mostly changes the content, not the timing. It is a limit of the 23 time-based features, not of one model.

**26. Why is 120s the worst timeout?**
It has the fewest training rows (7,671 vs 14,459 for 15s), and the learning curves show that fewer rows give a lower score. So part of the drop is less data, not only the longer window.

**27. Are your test scores too optimistic?**
Possibly a little. The split keeps identical flows together, but flows from the same capture session can be very similar without being identical,
and the data has no session ID. This affects every model in the same way, so the comparison between models is still fair.

**28. What would you do next?**
Collect more data for the small VPN classes (the SVM and XGBoost learning curves are still rising), add features that separate VPN from non-VPN
(for example packet-size features), or try a two-step model (first app type, then VPN or not). The 7class and 14class files now share one test set, so this can be evaluated directly.
