//! Lasso regression (Tibshirani, 1996): L1-penalized least squares
//! solved by cyclic coordinate descent (Friedman, Hastie & Tibshirani,
//! 2010, the glmnet approach).
//!
//! The L1 penalty is not differentiable at zero, so there is no closed
//! form in general — but fixing all coordinates except `w_j` leaves a
//! one-dimensional problem whose exact solution is soft-thresholding.
//! Cycling through coordinates therefore converges to the global optimum
//! of this convex objective, and coefficients land on *exactly* zero,
//! which is why lasso doubles as feature selection.

use crate::model::{center, LinearModel};

/// Soft-thresholding operator `S(z, gamma) = sign(z) * max(|z| - gamma, 0)`.
///
/// This is the proximal operator of `gamma * |w|`: it shrinks `z` toward
/// zero by `gamma` and clips anything within `gamma` of zero to exactly
/// zero. That dead zone is the entire mechanism behind lasso sparsity.
pub fn soft_threshold(z: f64, gamma: f64) -> f64 {
    assert!(gamma >= 0.0, "soft_threshold gamma must be >= 0");
    if z > gamma {
        z - gamma
    } else if z < -gamma {
        z + gamma
    } else {
        0.0
    }
}

/// Shared coordinate-descent engine for lasso (`alpha = 1`) and elastic
/// net (`0 <= alpha <= 1`). Fits on already-centered data.
///
/// For coordinate `j`, with partial residual `r = y - Xw + X_j w_j`:
///
/// ```text
/// rho_j   = (1/n) * sum_i X_ij * r_i
/// denom_j = (1/n) * sum_i X_ij^2  +  lambda * (1 - alpha)
/// w_j     = S(rho_j, lambda * alpha) / denom_j
/// ```
///
/// The residual is maintained incrementally, so each coordinate update
/// costs O(n) instead of O(n p).
pub(crate) fn coordinate_descent(
    x: &[Vec<f64>],
    y: &[f64],
    lambda: f64,
    alpha: f64,
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    assert!(lambda >= 0.0, "lambda must be >= 0, got {lambda}");
    assert!(
        (0.0..=1.0).contains(&alpha),
        "alpha must be in [0, 1], got {alpha}"
    );
    let n = x.len();
    let p = x[0].len();
    let nf = n as f64;
    // Per-coordinate curvature (1/n)||X_j||^2, precomputed once.
    let denom_base: Vec<f64> = (0..p)
        .map(|j| x.iter().map(|row| row[j] * row[j]).sum::<f64>() / nf)
        .collect();

    let mut w = vec![0.0; p];
    let mut residual: Vec<f64> = y.to_vec(); // y - Xw with w = 0

    for _sweep in 0..max_iter {
        let mut max_change = 0.0_f64;
        for j in 0..p {
            let denom = denom_base[j] + lambda * (1.0 - alpha);
            if denom == 0.0 {
                continue; // constant-zero column, no penalty curvature
            }
            // rho_j uses the partial residual r + X_j w_j.
            let rho: f64 = x
                .iter()
                .zip(&residual)
                .map(|(row, r)| row[j] * (r + row[j] * w[j]))
                .sum::<f64>()
                / nf;
            let new_wj = soft_threshold(rho, lambda * alpha) / denom;
            let delta = new_wj - w[j];
            if delta != 0.0 {
                for (row, r) in x.iter().zip(residual.iter_mut()) {
                    *r -= row[j] * delta;
                }
                w[j] = new_wj;
                max_change = max_change.max(delta.abs());
            }
        }
        if max_change < tol {
            break;
        }
    }
    w
}

/// Fit lasso with penalty strength `lambda >= 0` by coordinate descent.
/// Defaults (10,000 sweeps, tol 1e-10) are far past convergence for the
/// problem sizes in this lab.
pub fn lasso_fit(x: &[Vec<f64>], y: &[f64], lambda: f64) -> LinearModel {
    lasso_fit_with(x, y, lambda, 10_000, 1e-10)
}

/// [`lasso_fit`] with explicit iteration budget and tolerance.
pub fn lasso_fit_with(
    x: &[Vec<f64>],
    y: &[f64],
    lambda: f64,
    max_iter: usize,
    tol: f64,
) -> LinearModel {
    let centered = center(x, y);
    let coef = coordinate_descent(&centered.x, &centered.y, lambda, 1.0, max_iter, tol);
    centered.into_model(coef)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_threshold_hand_computed() {
        // S(z, 0.5): shrink by 0.5, dead zone [-0.5, 0.5].
        assert_eq!(soft_threshold(2.0, 0.5), 1.5);
        assert_eq!(soft_threshold(-2.0, 0.5), -1.5);
        assert_eq!(soft_threshold(0.5, 0.5), 0.0);
        assert_eq!(soft_threshold(-0.5, 0.5), 0.0);
        assert_eq!(soft_threshold(0.3, 0.5), 0.0);
        assert_eq!(soft_threshold(-0.3, 0.5), 0.0);
        assert_eq!(soft_threshold(0.0, 0.5), 0.0);
        assert_eq!(soft_threshold(3.25, 0.0), 3.25);
    }

    /// Orthogonal zero-mean (Hadamard) design: columns have (1/n)||X_j||^2
    /// = 1 and are mutually orthogonal, so rho_j equals the true
    /// coefficient and the lasso solution is known exactly by hand:
    /// w_j = S(w_true_j, lambda).
    fn hadamard_example() -> (Vec<Vec<f64>>, Vec<f64>) {
        // Columns: c1 = [1,1,-1,-1], c2 = [1,-1,1,-1], c3 = [1,-1,-1,1]
        let x = vec![
            vec![1.0, 1.0, 1.0],
            vec![1.0, -1.0, -1.0],
            vec![-1.0, 1.0, -1.0],
            vec![-1.0, -1.0, 1.0],
        ];
        // y = 3*c1 + 0*c2 + 0.2*c3
        let y: Vec<f64> = x.iter().map(|r| 3.0 * r[0] + 0.2 * r[2]).collect();
        (x, y)
    }

    #[test]
    fn lasso_exact_sparsity_on_orthogonal_design() {
        let (x, y) = hadamard_example();
        // lambda = 0.5: S(3, .5) = 2.5, S(0, .5) = 0, S(0.2, .5) = 0.
        let model = lasso_fit(&x, &y, 0.5);
        assert!((model.coef[0] - 2.5).abs() < 1e-9, "coef {:?}", model.coef);
        assert_eq!(model.coef[1], 0.0, "must be exactly zero");
        assert_eq!(model.coef[2], 0.0, "must be exactly zero");
        assert_eq!(model.n_nonzero(), 1);
    }

    #[test]
    fn lasso_small_lambda_keeps_weak_signal_shrunk() {
        let (x, y) = hadamard_example();
        // lambda = 0.1: w = (2.9, 0, 0.1).
        let model = lasso_fit(&x, &y, 0.1);
        assert!((model.coef[0] - 2.9).abs() < 1e-9);
        assert_eq!(model.coef[1], 0.0);
        assert!((model.coef[2] - 0.1).abs() < 1e-9);
    }

    #[test]
    fn huge_lambda_zeroes_everything() {
        let (x, y) = hadamard_example();
        let model = lasso_fit(&x, &y, 100.0);
        assert_eq!(model.n_nonzero(), 0);
    }
}
