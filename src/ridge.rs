//! Ridge regression (Hoerl & Kennard, 1970): L2-penalized least squares
//! solved in closed form.
//!
//! Minimizing `(1/2n)||y - Xw||^2 + (lambda/2)||w||^2` and setting the
//! gradient to zero gives the normal equations
//!
//! ```text
//! (X^T X / n + lambda I) w = X^T y / n
//! ```
//!
//! Adding `lambda I` lifts every eigenvalue of the Gram matrix by
//! `lambda`, which is why ridge stays solvable when features are
//! collinear or `p > n`, and why coefficients shrink smoothly toward
//! zero as lambda grows — but never reach it exactly at finite lambda.

use crate::linalg::{cross, gram, solve};
use crate::model::{center, LinearModel};

/// Fit ridge regression with penalty strength `lambda >= 0`.
/// `lambda = 0` is ordinary least squares (and can fail on singular
/// designs, in which case this panics with an explanatory message).
pub fn ridge_fit(x: &[Vec<f64>], y: &[f64], lambda: f64) -> LinearModel {
    assert!(lambda >= 0.0, "ridge lambda must be >= 0, got {lambda}");
    let centered = center(x, y);
    let mut a = gram(&centered.x);
    for (j, row) in a.iter_mut().enumerate() {
        row[j] += lambda;
    }
    let b = cross(&centered.x, &centered.y);
    let coef = solve(&a, &b).unwrap_or_else(|| {
        panic!(
            "ridge normal equations are singular at lambda={lambda}; \
             use lambda > 0 for collinear or p > n designs"
        )
    });
    centered.into_model(coef)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lambda_zero_recovers_exact_line() {
        // y = 1 + 2t exactly, single feature.
        let x: Vec<Vec<f64>> = (-2..=2).map(|t| vec![t as f64]).collect();
        let y: Vec<f64> = (-2..=2).map(|t| 1.0 + 2.0 * t as f64).collect();
        let model = ridge_fit(&x, &y, 0.0);
        assert!((model.coef[0] - 2.0).abs() < 1e-10);
        assert!((model.intercept - 1.0).abs() < 1e-10);
    }

    #[test]
    fn huge_lambda_shrinks_coefficients_to_zero() {
        let x = vec![
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 1.0],
            vec![2.0, -1.0],
        ];
        let y = vec![3.0, -1.0, 2.0, 5.0];
        let model = ridge_fit(&x, &y, 1e9);
        assert!(
            model.coef_l2_norm() < 1e-6,
            "coef norm {} should be ~0",
            model.coef_l2_norm()
        );
        // With w ~ 0 the model predicts (almost) the mean of y.
        assert!((model.predict_one(&[10.0, -7.0]) - 2.25).abs() < 1e-5);
    }

    #[test]
    fn coefficient_norm_decreases_monotonically_in_lambda() {
        let x: Vec<Vec<f64>> = (0..20)
            .map(|i| {
                let t = i as f64 / 10.0 - 1.0;
                vec![t, t * t, t * t * t]
            })
            .collect();
        let y: Vec<f64> = x.iter().map(|r| r[0] - 2.0 * r[1] + 0.5 * r[2]).collect();
        let norms: Vec<f64> = [0.0, 0.01, 0.1, 1.0, 10.0]
            .iter()
            .map(|&l| ridge_fit(&x, &y, l).coef_l2_norm())
            .collect();
        for pair in norms.windows(2) {
            assert!(pair[1] < pair[0], "norms not decreasing: {norms:?}");
        }
    }
}
