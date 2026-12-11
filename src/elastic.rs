//! Elastic net (Zou & Hastie, 2005): a convex mix of the lasso and
//! ridge penalties,
//!
//! ```text
//! lambda * [ alpha * ||w||_1 + (1 - alpha) / 2 * ||w||_2^2 ]
//! ```
//!
//! `alpha = 1` is pure lasso, `alpha = 0` is pure ridge, and values in
//! between keep lasso's sparsity while the L2 part makes correlated
//! features enter or leave together instead of lasso arbitrarily picking
//! one of a correlated group. The same coordinate descent solves all
//! three: the L2 part only adds `lambda(1 - alpha)` to each coordinate's
//! denominator (see [`crate::lasso`]).

use crate::lasso::coordinate_descent;
use crate::model::{center, LinearModel};

/// Fit elastic net with overall strength `lambda >= 0` and L1 share
/// `alpha` in `[0, 1]`.
pub fn elastic_net_fit(x: &[Vec<f64>], y: &[f64], lambda: f64, alpha: f64) -> LinearModel {
    let centered = center(x, y);
    let coef = coordinate_descent(&centered.x, &centered.y, lambda, alpha, 10_000, 1e-10);
    centered.into_model(coef)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lasso::lasso_fit;
    use crate::ridge::ridge_fit;

    fn sample() -> (Vec<Vec<f64>>, Vec<f64>) {
        let x: Vec<Vec<f64>> = (0..30)
            .map(|i| {
                let t = i as f64 / 15.0 - 1.0;
                vec![t, t * t, (2.0 * t).sin()]
            })
            .collect();
        let y: Vec<f64> = x.iter().map(|r| 1.0 + 2.0 * r[0] - r[1] + 0.3 * r[2]).collect();
        (x, y)
    }

    #[test]
    fn alpha_one_matches_lasso() {
        let (x, y) = sample();
        let en = elastic_net_fit(&x, &y, 0.05, 1.0);
        let la = lasso_fit(&x, &y, 0.05);
        for (a, b) in en.coef.iter().zip(&la.coef) {
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
    }

    #[test]
    fn alpha_zero_matches_closed_form_ridge() {
        // Coordinate descent with only the L2 penalty must converge to
        // the same optimum the normal equations give directly. This
        // cross-checks two independent solvers against each other.
        let (x, y) = sample();
        let en = elastic_net_fit(&x, &y, 0.1, 0.0);
        let ri = ridge_fit(&x, &y, 0.1);
        for (a, b) in en.coef.iter().zip(&ri.coef) {
            assert!((a - b).abs() < 1e-7, "{a} vs {b}");
        }
        assert!((en.intercept - ri.intercept).abs() < 1e-7);
    }
}
