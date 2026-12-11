//! K-fold cross-validation for choosing lambda.
//!
//! Lambda cannot be chosen on training error (smaller lambda always
//! fits the training data at least as well), and choosing it on the test
//! set leaks the evaluation. K-fold CV is the standard honest middle
//! ground: split the training data into `k` folds, fit on `k - 1`,
//! score on the held-out fold, rotate, and average (ESL ch. 7).

use crate::data::Dataset;
use crate::elastic::elastic_net_fit;
use crate::lasso::lasso_fit;
use crate::metrics::rmse;
use crate::model::LinearModel;
use crate::ridge::ridge_fit;
use crate::rng::Rng;

/// Which penalized estimator cross-validation should tune.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Method {
    Ridge,
    Lasso,
    /// Elastic net with the given L1 share alpha in `[0, 1]`.
    ElasticNet(f64),
}

impl Method {
    /// Fit this method at one lambda.
    pub fn fit(&self, x: &[Vec<f64>], y: &[f64], lambda: f64) -> LinearModel {
        match self {
            Method::Ridge => ridge_fit(x, y, lambda),
            Method::Lasso => lasso_fit(x, y, lambda),
            Method::ElasticNet(alpha) => elastic_net_fit(x, y, lambda, *alpha),
        }
    }

    pub fn name(&self) -> String {
        match self {
            Method::Ridge => "ridge".to_string(),
            Method::Lasso => "lasso".to_string(),
            Method::ElasticNet(alpha) => format!("elastic-net(alpha={alpha})"),
        }
    }
}

/// Shuffled fold index sets: `k` disjoint groups covering `0..n`,
/// sizes differing by at most one.
pub fn kfold_indices(n: usize, k: usize, rng: &mut Rng) -> Vec<Vec<usize>> {
    assert!(k >= 2 && k <= n, "k must satisfy 2 <= k <= n");
    let mut indices: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut indices);
    let mut folds: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (pos, idx) in indices.into_iter().enumerate() {
        folds[pos % k].push(idx);
    }
    folds
}

/// One row of a CV sweep.
#[derive(Debug, Clone)]
pub struct CvRow {
    pub lambda: f64,
    /// Mean held-out RMSE across folds.
    pub mean_rmse: f64,
    /// Standard deviation of held-out RMSE across folds (spread of the
    /// estimate, not of the predictions).
    pub std_rmse: f64,
}

/// Evaluate every lambda in `lambdas` by k-fold CV on `data`.
/// The same fold split is reused for all lambdas, so differences between
/// rows reflect lambda, not luck of the split.
pub fn cross_validate(
    data: &Dataset,
    method: Method,
    lambdas: &[f64],
    k: usize,
    rng: &mut Rng,
) -> Vec<CvRow> {
    let folds = kfold_indices(data.len(), k, rng);
    lambdas
        .iter()
        .map(|&lambda| {
            let fold_rmses: Vec<f64> = folds
                .iter()
                .map(|val_idx| {
                    let train_idx: Vec<usize> = folds
                        .iter()
                        .filter(|f| *f != val_idx)
                        .flatten()
                        .copied()
                        .collect();
                    let train = data.take(&train_idx);
                    let val = data.take(val_idx);
                    let model = method.fit(&train.x, &train.y, lambda);
                    rmse(&val.y, &model.predict(&val.x))
                })
                .collect();
            let mean = fold_rmses.iter().sum::<f64>() / k as f64;
            let var = fold_rmses.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / k as f64;
            CvRow {
                lambda,
                mean_rmse: mean,
                std_rmse: var.sqrt(),
            }
        })
        .collect()
}

/// The lambda with the lowest mean CV RMSE (first one wins ties, which
/// on an ascending grid prefers the weaker penalty).
pub fn best_lambda(rows: &[CvRow]) -> Option<&CvRow> {
    rows.iter().min_by(|a, b| {
        a.mean_rmse
            .partial_cmp(&b.mean_rmse)
            .unwrap_or(std::cmp::Ordering::Equal)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::generate_sin;

    #[test]
    fn folds_partition_all_indices() {
        let folds = kfold_indices(23, 5, &mut Rng::new(3));
        let mut all: Vec<usize> = folds.iter().flatten().copied().collect();
        all.sort_unstable();
        assert_eq!(all, (0..23).collect::<Vec<_>>());
        let sizes: Vec<usize> = folds.iter().map(|f| f.len()).collect();
        assert!(sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1);
    }

    #[test]
    fn cv_prefers_some_regularization_on_noisy_polynomial() {
        // Degree-12 fit on 60 noisy points: unregularized OLS should not
        // win cross-validation against a sensible lambda grid.
        let data = generate_sin(60, 12, 0.3, &mut Rng::new(2026));
        let lambdas = [0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0];
        let rows = cross_validate(&data, Method::Ridge, &lambdas, 5, &mut Rng::new(5));
        let best = best_lambda(&rows).expect("nonempty grid");
        assert!(best.lambda > 0.0, "CV rows: {rows:?}");
        assert!(best.mean_rmse < rows[0].mean_rmse);
    }
}
