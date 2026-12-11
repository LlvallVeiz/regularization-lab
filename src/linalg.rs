//! The small slice of dense linear algebra the estimators need:
//! dot products, the Gram matrix `X^T X / n`, `X^T y / n`, and solving a
//! square system by Gaussian elimination with partial pivoting.

/// Dot product of two equal-length slices.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "dot: length mismatch");
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Column means of a row-major design matrix.
pub fn column_means(x: &[Vec<f64>]) -> Vec<f64> {
    assert!(!x.is_empty(), "column_means: empty design");
    let p = x[0].len();
    let mut means = vec![0.0; p];
    for row in x {
        assert_eq!(row.len(), p, "column_means: ragged design");
        for (m, v) in means.iter_mut().zip(row) {
            *m += v;
        }
    }
    for m in &mut means {
        *m /= x.len() as f64;
    }
    means
}

/// `(X^T X) / n` for a row-major design matrix. The `1/n` scaling matches
/// the `(1/2n)||y - Xw||^2` objective used across the crate, so lambda
/// means the same thing regardless of sample size.
#[allow(clippy::needless_range_loop)] // symmetric matrix fill reads clearest with indices
pub fn gram(x: &[Vec<f64>]) -> Vec<Vec<f64>> {
    assert!(!x.is_empty(), "gram: empty design");
    let p = x[0].len();
    let mut g = vec![vec![0.0; p]; p];
    for row in x {
        for j in 0..p {
            for k in j..p {
                g[j][k] += row[j] * row[k];
            }
        }
    }
    let n = x.len() as f64;
    for j in 0..p {
        for k in j..p {
            g[j][k] /= n;
            g[k][j] = g[j][k];
        }
    }
    g
}

/// `(X^T y) / n`.
pub fn cross(x: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    assert_eq!(x.len(), y.len(), "cross: length mismatch");
    assert!(!x.is_empty(), "cross: empty design");
    let p = x[0].len();
    let mut out = vec![0.0; p];
    for (row, yi) in x.iter().zip(y) {
        for (o, v) in out.iter_mut().zip(row) {
            *o += v * yi;
        }
    }
    for o in &mut out {
        *o /= x.len() as f64;
    }
    out
}

/// Solve `A w = b` by Gaussian elimination with partial pivoting.
/// Returns `None` when a pivot is numerically zero (singular system) —
/// exactly the failure ridge's `+ lambda I` exists to prevent.
#[allow(clippy::needless_range_loop)] // elimination indexes rows/columns jointly
pub fn solve(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    assert_eq!(a.len(), n, "solve: A must be square");
    // Augmented matrix copy; inputs are left untouched.
    let mut m: Vec<Vec<f64>> = a
        .iter()
        .zip(b)
        .map(|(row, bi)| {
            assert_eq!(row.len(), n, "solve: A must be square");
            let mut r = row.clone();
            r.push(*bi);
            r
        })
        .collect();

    for col in 0..n {
        // Partial pivoting: largest magnitude in this column at/below diag.
        let pivot = (col..n).max_by(|&r1, &r2| {
            m[r1][col]
                .abs()
                .partial_cmp(&m[r2][col].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if m[pivot][col].abs() < 1e-12 {
            return None;
        }
        m.swap(col, pivot);
        let diag = m[col][col];
        for row in (col + 1)..n {
            let factor = m[row][col] / diag;
            if factor != 0.0 {
                for k in col..=n {
                    let v = m[col][k];
                    m[row][k] -= factor * v;
                }
            }
        }
    }

    // Back substitution.
    let mut w = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = m[i][n];
        for j in (i + 1)..n {
            sum -= m[i][j] * w[j];
        }
        w[i] = sum / m[i][i];
    }
    Some(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_a_hand_checked_system() {
        // 2w1 + w2 = 5 ; w1 + 3w2 = 10  ->  w = (1, 3)
        let a = vec![vec![2.0, 1.0], vec![1.0, 3.0]];
        let w = solve(&a, &[5.0, 10.0]).expect("nonsingular");
        assert!((w[0] - 1.0).abs() < 1e-12);
        assert!((w[1] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn pivoting_handles_zero_diagonal() {
        // w2 = 2 ; w1 = 3
        let a = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
        let w = solve(&a, &[2.0, 3.0]).expect("nonsingular after pivot");
        assert!((w[0] - 3.0).abs() < 1e-12);
        assert!((w[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn singular_system_returns_none() {
        let a = vec![vec![1.0, 2.0], vec![2.0, 4.0]];
        assert!(solve(&a, &[3.0, 6.0]).is_none());
    }
}
