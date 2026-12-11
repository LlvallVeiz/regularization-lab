//! Regularization from first principles, in std-only Rust.
//!
//! Three penalized linear estimators share one objective convention. With
//! `n` samples, centered design `X`, centered target `y`, and coefficients
//! `w` (the intercept is fit by centering and is never penalized):
//!
//! ```text
//! minimize  (1 / 2n) * ||y - Xw||^2  +  penalty(w)
//! ridge:        (lambda / 2) * ||w||_2^2
//! lasso:         lambda      * ||w||_1
//! elastic net:   lambda * [ alpha * ||w||_1 + (1 - alpha) / 2 * ||w||_2^2 ]
//! ```
//!
//! Ridge is solved in closed form through the normal equations with
//! Gaussian elimination; lasso and elastic net are solved by cyclic
//! coordinate descent built on the soft-thresholding operator. Around the
//! estimators sit the experiments that make regularization legible:
//! polynomial overfitting on seeded `sin` data, coefficient paths over a
//! lambda grid, k-fold cross-validation for choosing lambda, and an
//! empirical bias-variance decomposition over repeated datasets.
//!
//! No external crates are used anywhere: the linear solver and the PRNG
//! are implemented in this crate.

pub mod cv;
pub mod data;
pub mod elastic;
pub mod experiment;
pub mod lasso;
pub mod linalg;
pub mod metrics;
pub mod model;
pub mod ridge;
pub mod rng;

pub use data::{generate_sin, polynomial_features, train_test_split, Dataset};
pub use elastic::elastic_net_fit;
pub use lasso::{lasso_fit, soft_threshold};
pub use model::LinearModel;
pub use ridge::ridge_fit;
pub use rng::Rng;
