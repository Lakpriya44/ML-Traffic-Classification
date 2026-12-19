# Member 3 (Random Forest + SVM): likely examiner questions

All numbers are for 14class, 15s unless stated otherwise.

## Evaluation and data

**1. Why is macro F1 your main metric and not accuracy?**
The classes are imbalanced (VOIP has 2,257 training rows, MAIL has 191). Accuracy is dominated by the big, easy classes.
Macro F1 averages the F1 of all 14 classes equally, so a weak small class pulls it down. Example: Random Forest accuracy 0.847 but macro F1 0.811.

**2. Your accuracy is higher than macro F1 and balanced accuracy. Is that overfitting?**
No. Overfitting would show as a difference between training/CV and test. Our CV and test scores agree (RF 0.811 vs 0.811, SVM 0.823 vs 0.820).
The difference between accuracy and macro F1 comes from class imbalance: the large classes are easy (VOIP F1 0.99), the small VPN classes are hard (VPN-CHAT about 0.67).

**3. What does MCC add?**
MCC uses the whole confusion matrix (all correct and wrong predictions for every class) and is robust to imbalance.
RF 0.829, SVM 0.832: both high, so the models are good overall, not only on the big classes.

**4. Why StratifiedGroupKFold and not normal KFold?**
Rows with identical features share a `group_id`. Group CV keeps each group in one fold, so an identical flow can never be in both the
training and validation part. Stratified keeps the class proportions similar in every fold.

**5. How do you know you did not tune on the test set?**
All tuning (random search, grid search, curves) used only the training set with 5-fold group CV. The test set is predicted once, after the
settings were fixed. Permutation importance (RF) also uses the test set, but only to explain the already-final model; nothing is changed after it.

**6. Precision vs recall trade-off?**
Precision = how many predicted X are really X; recall = how many real X were found. `class_weight="balanced"` raises recall of small classes
but lowers their precision, so macro F1 did not improve, and we did not use it in either model.

## Random Forest

**7. Why is the Random Forest training score almost 1.0?**
Each tree is grown deep on its own bootstrap sample, so it can isolate almost every training row in a leaf. This is by design: averaging many
over-fitted, different trees cancels their individual errors. The honest score is CV (0.811) or OOB (0.815), which agree with test (0.811).
(Training is 0.96–0.99, not exactly 1.0, because some identical flows have different labels.)

**8. What is the OOB score?**
Each tree leaves out about 37% of the rows from its bootstrap sample. Each row is predicted only by the trees that did not see it.
This gives a free validation score. It flattens at about 0.815 after 200 trees.

**9. Does adding more trees cause overfitting?**
No. More trees only make the vote more stable. The OOB curve is flat from 200 to 800 trees; more trees only cost time.

**10. How did you reduce overfitting?**
With `max_depth` and `min_samples_leaf`. The tuned depth 20 and 2 rows per leaf cut the train/CV gap from 0.19 (old model) to 0.15 with the same CV score.
Going further (leaf 8) cuts the gap to 0.08 but CV falls to 0.785, and depth 2–6 underfits (both scores low and equal).

**11. Tuning did not improve the test score. Was it worth it?**
Yes. The test score stayed at 0.811, but the model is less over-fitted, and the settings are now chosen by a validated, reproducible procedure.
It also shows that the default forest was already close to its limit, and that the learning curve (still rising) points to more data, not more tuning.

**12. Why RandomizedSearchCV and not GridSearchCV for the forest?**
The full grid has 4,032 combinations × 5 folds. 40 random combinations found a setting within the CV noise of the best ones (top 10 within 0.008), in 11 minutes.

**13. Which features matter most?**
`flowBytesPerSecond`, `min_flowiat`, `duration` (both impurity and permutation importance). Permutation is more trustworthy because impurity importance favours features with many distinct values.

## SVM

**14. Why does the SVM need scaling but the forest does not?**
An SVM uses distances between points; without scaling, a feature with values up to hundreds of millions dominates. Trees only compare one feature
with a threshold, so the scale does not matter. `log1p` first squashes the very skewed rate features, then `StandardScaler`; both are inside the Pipeline so each CV fold fits its own scaling.

**15. What does C do?**
C is the penalty for misclassified training points. Small C = wide, soft margin, simple model (C=0.01: train and val both 0.25, underfitting).
Large C = narrow margin that tries to fit every point (C=1000: train 0.949, val 0.821, gap grows). Best C=100.

**16. What does gamma do?**
Gamma sets how far a single point's influence reaches in the RBF kernel. Small gamma = smooth boundary (gamma 0.001: 0.58/0.57, underfitting);
large gamma = wiggly boundary around single points (gamma 3: train 0.951, val 0.819, overfitting). Best gamma=1.

**17. How do you know the boundary is non-linear?**
Linear SVM: CV macro F1 0.587 (train 0.602, both low: underfitting). RBF: 0.823. Same reason Logistic Regression (also linear) stays far lower (0.349 test macro F1 on main).

**18. Why the 30% subsample?**
SVM training time grows faster than linearly with rows; the full grid (160 settings × 5 folds, polynomial kernels up to 30 s per fit) was too slow.
The coarse search on a stratified 30% subsample found the best region (RBF, C=100, gamma=1); a refined grid around it on the full training set confirmed it (CV 0.823).

**19. What are support vectors and why are there so many?**
They are the training points on or inside the margin; only they define the boundary. 6,364 (44% of training rows) is a lot, because classes such as
BROWSING / VPN-BROWSING overlap. It also makes prediction slower (0.32 ms per flow).

**20. What is the `max_iter=1,000,000` in the pipeline?**
A safety limit. Some extreme polynomial settings (very large C and gamma) never converge and would run for hours. Normal settings finish well before it; the best model is not affected.

## Comparison

**21. Which model is best?**
On test macro F1: XGBoost 0.824, SVM 0.820, Random Forest 0.811, Logistic Regression 0.349. The SVM has the best balanced accuracy (0.822) and smallest gap (0.10).
The differences between the top three (≈0.01) are about the size of the CV standard deviation (0.007), so they are close.

**22. Why do all models confuse BROWSING and VPN-BROWSING?**
Browsing inside and outside a VPN has very similar timing patterns; the VPN mostly changes the content, not the timing. It is a limit of the 21 time-based features, not of one model.

**23. Why is 120s the worst timeout?**
It has the fewest training rows (7,671 vs 14,459 for 15s), and the learning curves show that fewer rows give a lower score. So part of the drop is less data, not only the longer window.

**24. What would you do next?**
Collect more data for the small VPN classes (the learning curves are still rising), add features that separate VPN from non-VPN (for example packet-size features), or try a hierarchical model (first app type, then VPN or not).
