//! Regression metrics: MSE, RMSE, and R^2.

/// Mean squared error between predictions and targets.
pub fn mse(y_true: &[f64], y_pred: &[f64]) -> f64 {
    assert_eq!(y_true.len(), y_pred.len(), "mse: length mismatch");
    assert!(!y_true.is_empty(), "mse: empty input");
    y_true
        .iter()
        .zip(y_pred)
        .map(|(t, p)| (t - p).powi(2))
        .sum::<f64>()
        / y_true.len() as f64
}

/// Root mean squared error — same units as `y`, so it can be compared
/// directly against the noise level sigma of the data-generating process.
pub fn rmse(y_true: &[f64], y_pred: &[f64]) -> f64 {
    mse(y_true, y_pred).sqrt()
}

/// Coefficient of determination. 1.0 is perfect, 0.0 matches predicting
/// the mean, negative is worse than the mean.
pub fn r2(y_true: &[f64], y_pred: &[f64]) -> f64 {
    assert_eq!(y_true.len(), y_pred.len(), "r2: length mismatch");
    assert!(!y_true.is_empty(), "r2: empty input");
    let mean = y_true.iter().sum::<f64>() / y_true.len() as f64;
    let ss_tot: f64 = y_true.iter().map(|t| (t - mean).powi(2)).sum();
    let ss_res: f64 = y_true
        .iter()
        .zip(y_pred)
        .map(|(t, p)| (t - p).powi(2))
        .sum();
    if ss_tot == 0.0 {
        return if ss_res == 0.0 { 1.0 } else { 0.0 };
    }
    1.0 - ss_res / ss_tot
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_computed_metrics() {
        let y = vec![1.0, 2.0, 3.0];
        let pred = vec![1.0, 2.0, 4.0];
        // errors 0, 0, -1 -> mse 1/3
        assert!((mse(&y, &pred) - 1.0 / 3.0).abs() < 1e-12);
        assert!((rmse(&y, &pred) - (1.0_f64 / 3.0).sqrt()).abs() < 1e-12);
        // ss_tot = 2, ss_res = 1 -> r2 = 0.5
        assert!((r2(&y, &pred) - 0.5).abs() < 1e-12);
        assert_eq!(r2(&y, &y), 1.0);
    }
}
