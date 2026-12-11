//! The three experiments that turn the estimators into understanding:
//! train/test error over a lambda grid, the coefficient path, and the
//! empirical bias-variance decomposition over repeated datasets.

use crate::cv::Method;
use crate::data::{generate_sin, polynomial_features, true_function, Dataset};
use crate::metrics::rmse;
use crate::model::LinearModel;
use crate::ridge::ridge_fit;
use crate::rng::Rng;

/// One row of a lambda sweep scored on train and test data.
#[derive(Debug, Clone)]
pub struct LambdaRow {
    pub lambda: f64,
    pub train_rmse: f64,
    pub test_rmse: f64,
    pub coef_l2_norm: f64,
    pub n_nonzero: usize,
}

/// Fit `method` at each lambda on `train`, score on both sets. The
/// signature shape to look for: train RMSE rises monotonically with
/// lambda while test RMSE is U-shaped — the minimum is where the
/// penalty stops removing variance and starts adding bias.
pub fn lambda_sweep(
    train: &Dataset,
    test: &Dataset,
    method: Method,
    lambdas: &[f64],
) -> Vec<LambdaRow> {
    lambdas
        .iter()
        .map(|&lambda| {
            let model = method.fit(&train.x, &train.y, lambda);
            LambdaRow {
                lambda,
                train_rmse: rmse(&train.y, &model.predict(&train.x)),
                test_rmse: rmse(&test.y, &model.predict(&test.x)),
                coef_l2_norm: model.coef_l2_norm(),
                n_nonzero: model.n_nonzero(),
            }
        })
        .collect()
}

/// Coefficient path: the full fitted model at each lambda, in grid
/// order. Watching coefficients shrink (ridge) or drop out one by one
/// (lasso) as lambda grows is the fastest way to build intuition for
/// what each penalty actually does.
pub fn coefficient_path(
    train: &Dataset,
    method: Method,
    lambdas: &[f64],
) -> Vec<(f64, LinearModel)> {
    lambdas
        .iter()
        .map(|&lambda| (lambda, method.fit(&train.x, &train.y, lambda)))
        .collect()
}

/// One row of the bias-variance experiment.
#[derive(Debug, Clone)]
pub struct BiasVarianceRow {
    pub lambda: f64,
    /// Mean over grid points of `(E[pred] - f(t))^2`.
    pub bias_sq: f64,
    /// Mean over grid points of `Var[pred]` across repeated datasets.
    pub variance: f64,
    /// `bias_sq + variance`: expected squared error against the truth.
    pub expected_sq_error: f64,
    /// `expected_sq_error + sigma^2`: expected test MSE against noisy
    /// observations. No estimator can go below `sigma^2`.
    pub expected_test_mse: f64,
}

/// Empirical bias-variance decomposition for ridge-polynomial regression.
///
/// Draws `repeats` independent training sets from the same process,
/// fits ridge at each lambda, and evaluates predictions on a fixed grid
/// of `t` values against the known truth `sin(pi t)`. Because the truth
/// is known, bias and variance can be measured separately instead of
/// only their sum — the luxury synthetic data affords.
///
/// Expected shape: at lambda ~ 0 the flexible polynomial has low bias
/// and high variance; as lambda grows variance collapses first and bias
/// takes over, so total error is U-shaped in lambda.
pub fn bias_variance(
    lambdas: &[f64],
    repeats: usize,
    n_train: usize,
    degree: usize,
    sigma: f64,
    seed: u64,
) -> Vec<BiasVarianceRow> {
    let grid: Vec<f64> = (0..=40).map(|i| -1.0 + i as f64 / 20.0).collect();
    let grid_x: Vec<Vec<f64>> = grid
        .iter()
        .map(|&t| polynomial_features(t, degree))
        .collect();
    let truth: Vec<f64> = grid.iter().map(|&t| true_function(t)).collect();

    // predictions[lambda_idx][repeat][grid_point]
    let mut predictions: Vec<Vec<Vec<f64>>> = vec![Vec::with_capacity(repeats); lambdas.len()];
    let mut rng = Rng::new(seed);
    for _ in 0..repeats {
        let train = generate_sin(n_train, degree, sigma, &mut rng);
        for (idx, &lambda) in lambdas.iter().enumerate() {
            let model = ridge_fit(&train.x, &train.y, lambda);
            predictions[idx].push(model.predict(&grid_x));
        }
    }

    lambdas
        .iter()
        .enumerate()
        .map(|(idx, &lambda)| {
            let preds = &predictions[idx];
            let mut bias_sq = 0.0;
            let mut variance = 0.0;
            for g in 0..grid.len() {
                let mean_pred = preds.iter().map(|p| p[g]).sum::<f64>() / repeats as f64;
                bias_sq += (mean_pred - truth[g]).powi(2);
                variance += preds
                    .iter()
                    .map(|p| (p[g] - mean_pred).powi(2))
                    .sum::<f64>()
                    / repeats as f64;
            }
            bias_sq /= grid.len() as f64;
            variance /= grid.len() as f64;
            BiasVarianceRow {
                lambda,
                bias_sq,
                variance,
                expected_sq_error: bias_sq + variance,
                expected_test_mse: bias_sq + variance + sigma * sigma,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variance_falls_and_bias_rises_with_lambda() {
        let lambdas = [0.0, 0.01, 1.0];
        let rows = bias_variance(&lambdas, 60, 40, 8, 0.3, 42);
        assert!(
            rows[2].variance < rows[0].variance,
            "variance should collapse under strong penalty: {rows:?}"
        );
        assert!(
            rows[2].bias_sq > rows[0].bias_sq,
            "bias should grow under strong penalty: {rows:?}"
        );
        for row in &rows {
            // Decomposition identity, by construction.
            assert!(
                (row.expected_test_mse - row.expected_sq_error - 0.09).abs() < 1e-12
            );
        }
    }

    #[test]
    fn lasso_path_sparsity_is_monotone_in_lambda() {
        let train = generate_sin(60, 10, 0.25, &mut Rng::new(11));
        let lambdas = [0.0, 0.001, 0.01, 0.05, 0.2, 1.0];
        let path = coefficient_path(&train, Method::Lasso, &lambdas);
        let counts: Vec<usize> = path.iter().map(|(_, m)| m.n_nonzero()).collect();
        for pair in counts.windows(2) {
            assert!(pair[1] <= pair[0], "nonzero counts: {counts:?}");
        }
        assert_eq!(*counts.last().unwrap(), 0);
    }
}
