//! End-to-end integration tests over the public API: the estimators on
//! the seeded polynomial problem, CV lambda selection, and the
//! bias-variance shape. Unit tests for hand-computed values live next
//! to the code in `src/`.

use regularization_lab::cv::{best_lambda, cross_validate, Method};
use regularization_lab::data::{generate_sin, train_test_split};
use regularization_lab::experiment::{bias_variance, lambda_sweep};
use regularization_lab::metrics::rmse;
use regularization_lab::{elastic_net_fit, lasso_fit, ridge_fit, Rng};

fn split() -> (regularization_lab::Dataset, regularization_lab::Dataset) {
    let pool = generate_sin(240, 12, 0.3, &mut Rng::new(2026));
    train_test_split(&pool, 0.75, &mut Rng::new(7))
}

#[test]
fn ridge_regularization_improves_test_rmse_over_ols() {
    let (train, test) = split();
    let ols = ridge_fit(&train.x, &train.y, 0.0);
    let ols_test = rmse(&test.y, &ols.predict(&test.x));
    let rows = lambda_sweep(
        &train,
        &test,
        Method::Ridge,
        &[1e-4, 1e-3, 0.01, 0.1],
    );
    let best = rows.iter().map(|r| r.test_rmse).fold(f64::INFINITY, f64::min);
    assert!(
        best < ols_test,
        "best ridge test RMSE {best} should beat OLS {ols_test}"
    );
    // Train RMSE must rise with lambda: the penalty only ever trades
    // training fit away.
    for pair in rows.windows(2) {
        assert!(pair[1].train_rmse >= pair[0].train_rmse - 1e-12);
    }
}

#[test]
fn lasso_path_reaches_exact_sparsity() {
    let (train, _) = split();
    let weak = lasso_fit(&train.x, &train.y, 1e-4);
    let strong = lasso_fit(&train.x, &train.y, 0.3);
    assert!(strong.n_nonzero() < weak.n_nonzero());
    assert!(
        strong.coef.contains(&0.0),
        "strong lasso should zero some coefficients exactly: {:?}",
        strong.coef
    );
}

#[test]
fn elastic_net_sits_between_ridge_and_lasso_in_sparsity() {
    let (train, _) = split();
    let lambda = 0.03;
    let ridge = ridge_fit(&train.x, &train.y, lambda);
    let elastic = elastic_net_fit(&train.x, &train.y, lambda, 0.5);
    // Ridge (almost) never produces exact zeros; elastic net can.
    assert_eq!(ridge.n_nonzero(), ridge.coef.len());
    assert!(elastic.n_nonzero() <= ridge.n_nonzero());
}

#[test]
fn cv_selects_positive_lambda_and_generalizes() {
    let (train, test) = split();
    let grid = [0.0, 1e-4, 1e-3, 0.01, 0.1, 1.0];
    let rows = cross_validate(&train, Method::Ridge, &grid, 5, &mut Rng::new(1234));
    let best = best_lambda(&rows).expect("nonempty grid");
    assert!(best.lambda > 0.0, "CV rows: {rows:?}");
    let model = ridge_fit(&train.x, &train.y, best.lambda);
    let test_rmse = rmse(&test.y, &model.predict(&test.x));
    // Noise floor is sigma = 0.3; a sane model lands not far above it.
    assert!(test_rmse < 0.45, "test RMSE {test_rmse}");
}

#[test]
fn bias_variance_total_is_u_shaped() {
    let rows = bias_variance(&[0.0, 0.001, 0.01, 0.1, 10.0], 100, 40, 8, 0.3, 42);
    let totals: Vec<f64> = rows.iter().map(|r| r.expected_sq_error).collect();
    let best = totals.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        best < totals[0] && best < totals[totals.len() - 1],
        "expected U-shape, totals: {totals:?}"
    );
}

#[test]
fn overfit_degree_has_worse_test_than_moderate_degree() {
    let train15 = generate_sin(60, 15, 0.3, &mut Rng::new(2026));
    let test15 = generate_sin(400, 15, 0.3, &mut Rng::new(99));
    let train3 = generate_sin(60, 3, 0.3, &mut Rng::new(2026));
    let test3 = generate_sin(400, 3, 0.3, &mut Rng::new(99));
    let m15 = ridge_fit(&train15.x, &train15.y, 0.0);
    let m3 = ridge_fit(&train3.x, &train3.y, 0.0);
    assert!(
        rmse(&train15.y, &m15.predict(&train15.x)) < rmse(&train3.y, &m3.predict(&train3.x)),
        "degree 15 should fit train better"
    );
    assert!(
        rmse(&test15.y, &m15.predict(&test15.x)) > rmse(&test3.y, &m3.predict(&test3.x)),
        "degree 15 should generalize worse"
    );
}
