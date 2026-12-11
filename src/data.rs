//! Seeded synthetic data: `y = sin(pi * t) + noise` for `t` in `[-1, 1]`,
//! expanded into raw polynomial features `t, t^2, ..., t^degree`.
//!
//! A degree-12 polynomial has more than enough freedom to chase noise in
//! a few dozen training points, which is what makes this the classic
//! overfitting demonstration (Bishop, PRML ch. 1; ESL ch. 2). Scaling `t`
//! to `[-1, 1]` keeps the raw powers bounded and the normal equations
//! numerically survivable, so the failure we observe is statistical
//! (variance), not floating-point blow-up.

use crate::rng::Rng;
use std::f64::consts::PI;

/// A design matrix with its target vector.
#[derive(Debug, Clone)]
pub struct Dataset {
    pub x: Vec<Vec<f64>>,
    pub y: Vec<f64>,
}

impl Dataset {
    pub fn len(&self) -> usize {
        self.y.len()
    }

    pub fn is_empty(&self) -> bool {
        self.y.is_empty()
    }

    /// Rows selected by index (used for folds and splits).
    pub fn take(&self, indices: &[usize]) -> Dataset {
        Dataset {
            x: indices.iter().map(|&i| self.x[i].clone()).collect(),
            y: indices.iter().map(|&i| self.y[i]).collect(),
        }
    }
}

/// The noiseless ground truth the synthetic data is drawn from.
pub fn true_function(t: f64) -> f64 {
    (PI * t).sin()
}

/// Polynomial features `[t, t^2, ..., t^degree]` (no constant column;
/// the intercept is handled by centering in the estimators).
pub fn polynomial_features(t: f64, degree: usize) -> Vec<f64> {
    let mut row = Vec::with_capacity(degree);
    let mut power = t;
    for _ in 0..degree {
        row.push(power);
        power *= t;
    }
    row
}

/// Generate `n` samples: `t ~ U[-1, 1]`, `y = sin(pi t) + sigma * N(0, 1)`,
/// expanded to polynomial features of the given degree.
pub fn generate_sin(n: usize, degree: usize, sigma: f64, rng: &mut Rng) -> Dataset {
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let t = rng.uniform(-1.0, 1.0);
        x.push(polynomial_features(t, degree));
        y.push(true_function(t) + sigma * rng.gaussian());
    }
    Dataset { x, y }
}

/// Shuffle-split a dataset into train/test with a seeded generator.
pub fn train_test_split(data: &Dataset, test_fraction: f64, rng: &mut Rng) -> (Dataset, Dataset) {
    assert!(
        (0.0..1.0).contains(&test_fraction),
        "test_fraction must be in (0, 1)"
    );
    let mut indices: Vec<usize> = (0..data.len()).collect();
    rng.shuffle(&mut indices);
    let n_test = ((data.len() as f64) * test_fraction).round() as usize;
    let (test_idx, train_idx) = indices.split_at(n_test);
    (data.take(train_idx), data.take(test_idx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polynomial_features_are_powers() {
        assert_eq!(polynomial_features(2.0, 4), vec![2.0, 4.0, 8.0, 16.0]);
        assert_eq!(polynomial_features(0.5, 3), vec![0.5, 0.25, 0.125]);
    }

    #[test]
    fn generation_is_seeded_and_shaped() {
        let a = generate_sin(10, 5, 0.3, &mut Rng::new(99));
        let b = generate_sin(10, 5, 0.3, &mut Rng::new(99));
        assert_eq!(a.y, b.y);
        assert_eq!(a.x.len(), 10);
        assert!(a.x.iter().all(|row| row.len() == 5));
    }

    #[test]
    fn split_partitions_every_row_once() {
        let data = generate_sin(100, 3, 0.1, &mut Rng::new(1));
        let (train, test) = train_test_split(&data, 0.25, &mut Rng::new(2));
        assert_eq!(train.len(), 75);
        assert_eq!(test.len(), 25);
    }
}
