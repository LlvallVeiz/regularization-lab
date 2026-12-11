//! The fitted-model type shared by all three estimators, plus the
//! centering bookkeeping that keeps the intercept out of the penalty.

use crate::linalg::{column_means, dot};

/// A fitted linear model: `y_hat = intercept + sum_j coef[j] * x[j]`.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearModel {
    pub coef: Vec<f64>,
    pub intercept: f64,
}

impl LinearModel {
    /// Predict one row.
    pub fn predict_one(&self, row: &[f64]) -> f64 {
        assert_eq!(row.len(), self.coef.len(), "predict_one: width mismatch");
        self.intercept + dot(&self.coef, row)
    }

    /// Predict every row of a design matrix.
    pub fn predict(&self, x: &[Vec<f64>]) -> Vec<f64> {
        x.iter().map(|row| self.predict_one(row)).collect()
    }

    /// Number of coefficients that are exactly zero (lasso sparsity).
    pub fn n_nonzero(&self) -> usize {
        self.coef.iter().filter(|c| **c != 0.0).count()
    }

    /// L2 norm of the coefficient vector.
    pub fn coef_l2_norm(&self) -> f64 {
        self.coef.iter().map(|c| c * c).sum::<f64>().sqrt()
    }

    /// L1 norm of the coefficient vector.
    pub fn coef_l1_norm(&self) -> f64 {
        self.coef.iter().map(|c| c.abs()).sum()
    }
}

/// Centered copies of `X` and `y`, with the means needed to rebuild the
/// intercept afterwards: `intercept = y_mean - x_mean . w`.
pub struct Centered {
    pub x: Vec<Vec<f64>>,
    pub y: Vec<f64>,
    pub x_mean: Vec<f64>,
    pub y_mean: f64,
}

/// Validate shapes and center. Penalizing an intercept would shrink
/// predictions toward zero instead of toward the mean of `y`, which is
/// almost never what you want, so every estimator fits on centered data.
pub fn center(x: &[Vec<f64>], y: &[f64]) -> Centered {
    assert_eq!(x.len(), y.len(), "center: X/y length mismatch");
    assert!(!x.is_empty(), "center: empty dataset");
    let x_mean = column_means(x);
    let y_mean = y.iter().sum::<f64>() / y.len() as f64;
    let xc: Vec<Vec<f64>> = x
        .iter()
        .map(|row| row.iter().zip(&x_mean).map(|(v, m)| v - m).collect())
        .collect();
    let yc: Vec<f64> = y.iter().map(|v| v - y_mean).collect();
    Centered {
        x: xc,
        y: yc,
        x_mean,
        y_mean,
    }
}

impl Centered {
    /// Wrap coefficients fit on centered data into a usable model.
    pub fn into_model(self, coef: Vec<f64>) -> LinearModel {
        let intercept = self.y_mean - dot(&self.x_mean, &coef);
        LinearModel { coef, intercept }
    }
}
