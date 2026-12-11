# Regularization Lab

Ridge, lasso, and elastic net regression implemented **from scratch in
std-only Rust — zero external crates**. The linear solver (Gaussian
elimination with partial pivoting), the coordinate-descent optimizer,
and even the seeded PRNG are all in this repo, so every number below can
be traced to code you can read in one sitting.

The test bed is the classic overfitting setup: `y = sin(pi t) + 0.3 *
N(0, 1)` for `t` in `[-1, 1]`, expanded into raw polynomial features
`t, t^2, ..., t^degree`. A degree-12 polynomial on 60 training points has
far more freedom than the signal needs, and the three penalties fix that
in visibly different ways.

## The three estimators, one objective

With centered `X`/`y` (so the intercept is never penalized):

```text
minimize  (1 / 2n) * ||y - Xw||^2  +  penalty(w)
ridge:        (lambda / 2) * ||w||_2^2          closed form, normal equations
lasso:         lambda      * ||w||_1            coordinate descent + soft-thresholding
elastic net:   lambda * [alpha||w||_1 + (1-alpha)/2 ||w||_2^2]
```

## Headline results (real run, see `examples/output.txt`)

- **Overfitting by degree (OLS):** train RMSE falls monotonically
  (0.546 at degree 1 → 0.283 at degree 15) while test RMSE bottoms out
  at degree 3 (0.332) and climbs to 0.425 at degree 15. The noise floor
  is sigma = 0.3, so no model can expect test RMSE below that.
- **Unregularized degree-12 coefficients explode:** `||w||_2 = 637`
  (individual coefficients up to ±417 cancelling each other), test RMSE
  0.366. A whisper of ridge (lambda = 0.0003) shrinks `||w||_2` to 5.08
  and test RMSE to **0.309** — near the noise floor.
- **Lasso selects, ridge shrinks:** at its best lambda (0.001) lasso
  reaches test RMSE **0.303** with only **5 of 12** coefficients nonzero;
  at lambda = 0.01 it keeps 3, at 0.1 it keeps 1, at 1.0 it keeps none.
  Ridge keeps all 12 at every finite lambda.
- **Elastic net (alpha = 0.5)** lands between them: best test RMSE
  0.306 at lambda = 0.0003 with 10/12 nonzero.
- **5-fold CV finds lambda honestly** (training data only): ridge picks
  lambda = 0.0001 → test RMSE 0.311; lasso picks 0.003 → 0.317 with
  3/12 nonzero; elastic net picks 0.0003 → 0.306. All close to the
  oracle best above, without touching the test set.
- **Bias-variance, measured separately** (200 repeated datasets, truth
  known): at lambda = 0, bias^2 = 0.0007 but variance = 0.325. Variance
  collapses 13x by lambda = 0.001 while bias^2 is still only 0.0075 —
  total error drops from 0.326 to **0.032**. Past that, bias takes over
  (0.467 at lambda = 10) and total error climbs again: the U-shape,
  decomposed.

## Quick start

```bash
cargo run --release                 # full demo (all tables below)
cargo run --release -- degrees      # overfitting vs polynomial degree
cargo run --release -- sweep        # lambda vs train/test RMSE
cargo run --release -- path         # coefficient paths
cargo run --release -- cv           # 5-fold CV lambda selection
cargo run --release -- bias-variance
cargo test                          # 29 tests (23 unit + 6 integration)
cargo clippy --all-targets -- -D warnings
```

No dependencies to install; any stable Rust toolchain works. All seeds
are fixed, so the demo output is bit-for-bit reproducible.

## Example output

```text
== lambda sweep: degree 12, train n=60, test n=180, sigma=0.3 ==
-- ridge --
    lambda   train RMSE    test RMSE    ||w||_2   nonzero
   0.00000       0.2899       0.3655   637.0012        12
   0.00030       0.3049       0.3088     5.0759        12
   0.01000       0.3661       0.3773     2.0099        12
   1.00000       0.6675       0.7091     0.2330        12
-- lasso --
   0.00100       0.3088       0.3033     4.7648         5
   0.01000       0.3475       0.3525     2.5706         3
   1.00000       0.7614       0.7986     0.0000         0
```

(Full output of a real run is in `examples/output.txt`.)

## How it works

- `src/ridge.rs` — normal equations `(X^T X/n + lambda I) w = X^T y/n`.
  Adding `lambda I` lifts every Gram eigenvalue by lambda: that is both
  the shrinkage mechanism and why ridge survives collinear features.
- `src/lasso.rs` — the soft-thresholding operator
  `S(z, gamma) = sign(z) max(|z| - gamma, 0)` and cyclic coordinate
  descent with an incrementally maintained residual (O(n) per
  coordinate update). The dead zone in `S` is the entire reason lasso
  coefficients hit *exactly* zero.
- `src/elastic.rs` — same coordinate descent; the L2 share only adds
  `lambda(1 - alpha)` to each coordinate's denominator. Tests verify
  alpha = 1 reproduces lasso exactly and alpha = 0 reproduces the
  closed-form ridge solution, cross-checking two independent solvers.
- `src/cv.rs` — k-fold cross-validation reusing one fold split across
  the whole lambda grid, so row differences reflect lambda, not luck.
- `src/experiment.rs` — lambda sweeps, coefficient paths, and the
  bias-variance decomposition over repeated datasets against the known
  truth `sin(pi t)`.
- `src/data.rs` / `src/rng.rs` — seeded synthetic data (xorshift64* +
  Box-Muller, written from scratch since std has no RNG) and
  train/test splitting.
- `src/linalg.rs` — Gram matrix, cross vector, and Gaussian elimination
  with partial pivoting (returns `None` on singular systems — the exact
  failure ridge exists to prevent).

## Things worth noticing

- **Lambda's scale depends on the objective convention.** Here the loss
  is `(1/2n)||y - Xw||^2`, so lambda means the same thing at any sample
  size — but the optimal values look tiny (1e-4..1e-3) because raw
  polynomial features are strongly collinear and their Gram eigenvalues
  span many orders of magnitude. Standardizing features (not done here,
  deliberately, to keep the raw-polynomial story visible) would rescale
  the interesting lambda range.
- **Variance does not go to zero at huge lambda** in the bias-variance
  table (it floors around 0.011): with `w -> 0` the prediction becomes
  the training mean of `y`, which still varies across datasets. The
  intercept is unpenalized, so its variance survives.
- **CV RMSE (0.337-0.344) is pessimistic vs test RMSE (0.306-0.317):**
  each fold model trains on 48 points instead of 60, and CV is choosing
  lambda, not estimating final performance. That gap is expected.

## Project structure

```text
regularization-lab/
├── Cargo.toml            # zero dependencies, on purpose
├── README.md
├── LICENSE               # MIT
├── docs/
│   └── RESEARCH.md       # sources, derivations, design choices
├── examples/
│   └── output.txt        # captured output of a real demo run
├── src/
│   ├── lib.rs            # objective conventions + public API
│   ├── main.rs           # CLI demo (degrees/sweep/path/cv/bias-variance)
│   ├── rng.rs            # xorshift64* + Box-Muller
│   ├── linalg.rs         # Gram matrix, Gaussian elimination
│   ├── data.rs           # sin data, polynomial features, splitting
│   ├── model.rs          # LinearModel + centering (unpenalized intercept)
│   ├── ridge.rs          # closed-form L2
│   ├── lasso.rs          # soft-thresholding + coordinate descent
│   ├── elastic.rs        # L1/L2 mix via the same engine
│   ├── metrics.rs        # MSE / RMSE / R^2
│   ├── cv.rs             # k-fold cross-validation
│   └── experiment.rs     # sweeps, paths, bias-variance
└── tests/
    └── regularization.rs # end-to-end tests over the public API
```

## References

See `docs/RESEARCH.md` for annotated sources. The short list: Hoerl &
Kennard (1970) for ridge, Tibshirani (1996) for lasso, Zou & Hastie
(2005) for elastic net, Friedman, Hastie & Tibshirani (2010) for
coordinate descent, and Hastie, Tibshirani & Friedman, *The Elements of
Statistical Learning* (ch. 2, 3, 7) for the bias-variance and CV framing.

## License

MIT — see `LICENSE`.
