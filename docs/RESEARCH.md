# Research notes — regularization from first principles

Why these estimators, why these algorithms, and where every design
choice in this repo comes from. All results quoted are from the seeded
demo run captured in `examples/output.txt`; nothing here is tuned
per-run.

## 1. The problem: variance, not fit

Ordinary least squares minimizes training error, but with flexible
features and limited data the fitted coefficients mostly encode noise.
In the demo, degree-12 OLS on 60 points produces coefficients up to
±417 that cancel each other (`||w||_2 = 637`) — the polynomial features
`t, t^2, ..., t^12` are strongly collinear, so the Gram matrix `X^T X`
has tiny eigenvalues and its inverse amplifies noise along those
directions. Test RMSE (0.366) is far above the noise floor
(sigma = 0.3) even though train RMSE (0.290) is below it. This is the
textbook bias-variance story of ESL ch. 2 and Bishop PRML ch. 1/3:
expected test error decomposes into bias^2 + variance + irreducible
noise, and regularization trades a little bias for a lot of variance.

## 2. Ridge (Hoerl & Kennard, 1970)

Hoerl and Kennard introduced ridge regression for nonorthogonal
(collinear) problems, showing a biased estimator can beat OLS in mean
squared error. Minimizing `(1/2n)||y - Xw||^2 + (lambda/2)||w||^2`
gives the normal equations `(X^T X/n + lambda I) w = X^T y/n`. The
`lambda I` term lifts every eigenvalue of the Gram matrix by lambda, so
directions OLS would amplify by `1/small-eigenvalue` are damped
instead. Coefficients shrink smoothly and monotonically in lambda
(verified by test) but reach zero only in the limit — ridge never
selects features. Closed form via Gaussian elimination with partial
pivoting is exact and trivially fast at this scale; production
implementations use SVD/QR for numerical robustness, which would hide
the mechanism this lab exists to show.

## 3. Lasso (Tibshirani, 1996) and soft-thresholding

Tibshirani's lasso replaces the L2 penalty with L1:
`(1/2n)||y - Xw||^2 + lambda||w||_1`. The L1 ball has corners on the
coordinate axes, so optima tend to sit exactly on axes — coefficients
become exactly zero and the estimator performs variable selection.
There is no closed form in general because `|w|` is not differentiable
at zero, but the one-coordinate subproblem has an exact solution, the
soft-thresholding operator `S(z, gamma) = sign(z) max(|z| - gamma, 0)`.
Cyclic coordinate descent over these exact 1-D updates converges to
the global optimum of the convex objective; this is the approach
Friedman, Hastie & Tibshirani (2010) popularized in glmnet, including
the incrementally maintained residual used here so each coordinate
update costs O(n).

A hand-checkable anchor: on an orthogonal zero-mean (Hadamard) design
with true coefficients (3, 0, 0.2), the lasso solution is exactly
`S(w_true, lambda)` coordinate-wise, e.g. (2.5, 0, 0) at lambda = 0.5.
That constructed example is a unit test, so sparsity is verified
exactly, not approximately.

## 4. Elastic net (Zou & Hastie, 2005)

Zou and Hastie proposed mixing the penalties,
`lambda[alpha||w||_1 + (1-alpha)/2 ||w||_2^2]`, because lasso behaves
erratically under strong collinearity (it tends to pick one of a
correlated group arbitrarily) while ridge keeps everything. The mix
keeps sparsity and adds grouping stability. Implementation-wise it is
nearly free once coordinate descent exists: the L2 share adds
`lambda(1-alpha)` to each coordinate's denominator. The tests exploit
the endpoints — alpha = 1 must reproduce lasso, alpha = 0 must
reproduce closed-form ridge — as a cross-check of two independent
solvers.

## 5. Choosing lambda: k-fold cross-validation

Training error always prefers lambda = 0, and tuning on the test set
leaks the evaluation. K-fold CV (ESL ch. 7) is the standard honest
procedure: fit on k-1 folds, score the held-out fold, rotate, average.
This repo reuses one seeded fold split across the whole lambda grid so
differences between rows reflect lambda rather than split luck, and
reports the across-fold standard deviation alongside the mean. In the
demo, CV's picks (ridge 1e-4, lasso 0.003, elastic 0.0003) land close
to the oracle test-set optima (0.0003, 0.001, 0.0003) — a good sanity
check that the procedure works at n = 60, and a reminder that CV RMSE
itself is a pessimistic performance estimate because fold models train
on less data.

## 6. Bias-variance, measured rather than asserted

Synthetic data with known truth `sin(pi t)` allows bias and variance to
be measured separately over repeated datasets instead of only their
sum. Degree 8, n_train = 40, 200 repeats: variance falls from 0.325 at
lambda = 0 to 0.025 at lambda = 0.001 while bias^2 rises only from
0.0007 to 0.0075, so total error drops 10x before bias takes over at
large lambda. Two subtleties the table makes visible: (1) variance
floors around 0.011 instead of vanishing, because the unpenalized
intercept (training mean of y) still varies across datasets; (2) the
irreducible sigma^2 = 0.09 is added back explicitly to get expected
test MSE, keeping "error against truth" and "error against noisy
observations" distinct.

## 7. Design choices and limitations

- **Objective scaling `(1/2n)`** makes lambda sample-size independent,
  matching glmnet's convention. Optimal lambdas look tiny here because
  raw polynomial features are collinear with a wide Gram spectrum.
- **No feature standardization**, deliberately: with raw powers the
  collinearity story (coefficient explosion, tiny optimal lambda) is
  visible. In applied work, standardizing before penalizing is
  essential, since penalties are not scale-invariant.
- **Centering instead of penalizing the intercept**: standard practice
  (ESL 3.4); shrinking toward the mean of y rather than toward zero.
- **Dense, small-n scope**: coordinate descent without warm starts or
  active-set screening, Gaussian elimination instead of QR/SVD. Right
  for teaching and verification; not a glmnet replacement.
- **Seeded xorshift64\* + Box-Muller** because std has no RNG and
  reproducibility matters more than statistical sophistication for
  synthetic teaching data. Not suitable for cryptography or serious
  Monte Carlo.

## References

1. Hoerl, A. E., & Kennard, R. W. (1970). "Ridge Regression: Biased
   Estimation for Nonorthogonal Problems." *Technometrics*, 12(1),
   55–67. https://doi.org/10.1080/00401706.1970.10488634
2. Tibshirani, R. (1996). "Regression Shrinkage and Selection via the
   Lasso." *Journal of the Royal Statistical Society: Series B*, 58(1),
   267–288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x
3. Zou, H., & Hastie, T. (2005). "Regularization and Variable Selection
   via the Elastic Net." *Journal of the Royal Statistical Society:
   Series B*, 67(2), 301–320.
   https://doi.org/10.1111/j.1467-9868.2005.00503.x
4. Friedman, J., Hastie, T., & Tibshirani, R. (2010). "Regularization
   Paths for Generalized Linear Models via Coordinate Descent."
   *Journal of Statistical Software*, 33(1), 1–22.
   https://doi.org/10.18637/jss.v033.i01
5. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of
   Statistical Learning* (2nd ed.). Springer. Ch. 2 (bias-variance),
   ch. 3 (ridge/lasso), ch. 7 (cross-validation).
   https://hastie.su.domains/ElemStatLearn/
6. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*.
   Springer. Ch. 1 (polynomial curve fitting), ch. 3 (regularized
   linear regression). https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/
7. Marsaglia, G. (2003). "Xorshift RNGs." *Journal of Statistical
   Software*, 8(14), 1–6. https://doi.org/10.18637/jss.v008.i14
