//! CLI demo. Usage:
//!
//! ```text
//! cargo run --release              # everything (same as `demo`)
//! cargo run --release -- degrees   # overfitting vs polynomial degree
//! cargo run --release -- sweep     # lambda vs train/test RMSE tables
//! cargo run --release -- path      # coefficient paths
//! cargo run --release -- cv        # 5-fold CV lambda selection
//! cargo run --release -- bias-variance
//! ```
//!
//! Setup: `y = sin(pi t) + 0.3 * N(0,1)`, `t ~ U[-1, 1]`, raw polynomial
//! features. The training set is deliberately small (60 points, degree
//! 12) so unregularized least squares visibly overfits and the penalties
//! have something to fix. All seeds are fixed; output is reproducible.

use regularization_lab::cv::{best_lambda, cross_validate, Method};
use regularization_lab::data::{generate_sin, train_test_split};
use regularization_lab::experiment::{bias_variance, coefficient_path, lambda_sweep};
use regularization_lab::metrics::rmse;
use regularization_lab::ridge::ridge_fit;
use regularization_lab::rng::Rng;

const DEGREE: usize = 12;
const SIGMA: f64 = 0.3;
const LAMBDAS: [f64; 13] = [
    0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0,
];

fn datasets() -> (regularization_lab::Dataset, regularization_lab::Dataset) {
    // 240 pooled samples split 60 train / 180 test: the small-train
    // regime is the point of the demo, and a large test set keeps the
    // test-RMSE curve smooth enough to read.
    let pool = generate_sin(240, DEGREE, SIGMA, &mut Rng::new(2026));
    train_test_split(&pool, 0.75, &mut Rng::new(7))
}

fn print_degrees() {
    println!("== overfitting vs polynomial degree (OLS, lambda = 0) ==");
    println!("train n=60, test n=400, sigma={SIGMA}; same seed per degree");
    println!("{:>7} {:>12} {:>12}", "degree", "train RMSE", "test RMSE");
    for degree in [1_usize, 2, 3, 5, 8, 10, 12, 15] {
        let train = generate_sin(60, degree, SIGMA, &mut Rng::new(2026));
        let test = generate_sin(400, degree, SIGMA, &mut Rng::new(99));
        let model = ridge_fit(&train.x, &train.y, 0.0);
        println!(
            "{:>7} {:>12.4} {:>12.4}",
            degree,
            rmse(&train.y, &model.predict(&train.x)),
            rmse(&test.y, &model.predict(&test.x))
        );
    }
    println!("(test RMSE cannot beat sigma={SIGMA} in expectation)");
    println!();
}

fn print_sweep() {
    let (train, test) = datasets();
    println!(
        "== lambda sweep: degree {DEGREE}, train n={}, test n={}, sigma={SIGMA} ==",
        train.len(),
        test.len()
    );
    for method in [Method::Ridge, Method::Lasso, Method::ElasticNet(0.5)] {
        // Lasso/elastic at lambda=0 is plain OLS via coordinate descent;
        // start their grids at the first positive lambda.
        let grid: &[f64] = if method == Method::Ridge {
            &LAMBDAS
        } else {
            &LAMBDAS[1..]
        };
        let rows = lambda_sweep(&train, &test, method, grid);
        println!("-- {} --", method.name());
        println!(
            "{:>10} {:>12} {:>12} {:>10} {:>9}",
            "lambda", "train RMSE", "test RMSE", "||w||_2", "nonzero"
        );
        for row in &rows {
            println!(
                "{:>10.5} {:>12.4} {:>12.4} {:>10.4} {:>9}",
                row.lambda, row.train_rmse, row.test_rmse, row.coef_l2_norm, row.n_nonzero
            );
        }
        let best = rows
            .iter()
            .min_by(|a, b| a.test_rmse.partial_cmp(&b.test_rmse).unwrap())
            .expect("nonempty sweep");
        println!(
            "best test RMSE {:.4} at lambda={} (oracle; CV below must find it honestly)",
            best.test_rmse, best.lambda
        );
        println!();
    }
}

fn print_path() {
    let (train, _) = datasets();
    println!("== coefficient path (degree {DEGREE}, coefficients w1..w{DEGREE}) ==");
    for method in [Method::Ridge, Method::Lasso] {
        println!("-- {} --", method.name());
        let grid: &[f64] = if method == Method::Ridge {
            &[0.0, 1e-4, 1e-3, 0.01, 0.1, 1.0]
        } else {
            &[1e-4, 1e-3, 0.01, 0.1, 1.0]
        };
        for (lambda, model) in coefficient_path(&train, method, grid) {
            let coefs: Vec<String> = model.coef.iter().map(|c| format!("{c:+.3}")).collect();
            println!(
                "lambda={:<7} nonzero={:>2} [{}]",
                lambda,
                model.n_nonzero(),
                coefs.join(" ")
            );
        }
        println!();
    }
}

fn print_cv() {
    let (train, test) = datasets();
    println!("== 5-fold cross-validation on the training set only ==");
    for method in [Method::Ridge, Method::Lasso, Method::ElasticNet(0.5)] {
        let grid: &[f64] = if method == Method::Ridge {
            &LAMBDAS
        } else {
            &LAMBDAS[1..]
        };
        let rows = cross_validate(&train, method, grid, 5, &mut Rng::new(1234));
        println!("-- {} --", method.name());
        println!("{:>10} {:>14} {:>10}", "lambda", "CV RMSE", "+/- std");
        for row in &rows {
            println!(
                "{:>10.5} {:>14.4} {:>10.4}",
                row.lambda, row.mean_rmse, row.std_rmse
            );
        }
        let best = best_lambda(&rows).expect("nonempty grid");
        let refit = method.fit(&train.x, &train.y, best.lambda);
        println!(
            "CV selects lambda={} (CV RMSE {:.4}); refit on all train -> test RMSE {:.4}, nonzero {}/{}",
            best.lambda,
            best.mean_rmse,
            rmse(&test.y, &refit.predict(&test.x)),
            refit.n_nonzero(),
            refit.coef.len()
        );
        println!();
    }
}

fn print_bias_variance() {
    println!("== empirical bias-variance (ridge, degree 8, n_train=40, 200 repeats) ==");
    println!("truth known: y = sin(pi t) + {SIGMA} N(0,1); errors vs truth on a t-grid");
    println!(
        "{:>10} {:>12} {:>12} {:>16} {:>18}",
        "lambda", "bias^2", "variance", "bias^2+var", "E[test MSE]"
    );
    let rows = bias_variance(&[0.0, 1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0], 200, 40, 8, SIGMA, 42);
    for row in &rows {
        println!(
            "{:>10.5} {:>12.5} {:>12.5} {:>16.5} {:>18.5}",
            row.lambda, row.bias_sq, row.variance, row.expected_sq_error, row.expected_test_mse
        );
    }
    println!("E[test MSE] = bias^2 + variance + sigma^2 (sigma^2 = {:.2})", SIGMA * SIGMA);
    println!();
}

fn main() {
    let arg = std::env::args().nth(1).unwrap_or_else(|| "demo".to_string());
    match arg.as_str() {
        "demo" => {
            print_degrees();
            print_sweep();
            print_path();
            print_cv();
            print_bias_variance();
        }
        "degrees" => print_degrees(),
        "sweep" => print_sweep(),
        "path" => print_path(),
        "cv" => print_cv(),
        "bias-variance" => print_bias_variance(),
        "help" | "--help" | "-h" => {
            println!("usage: regularization-lab [demo|degrees|sweep|path|cv|bias-variance]");
        }
        other => {
            eprintln!("unknown command: {other}");
            eprintln!("usage: regularization-lab [demo|degrees|sweep|path|cv|bias-variance]");
            std::process::exit(2);
        }
    }
}
