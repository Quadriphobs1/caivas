//! Tensor operations in Rust using ndarray.
//! Run with: cargo run --bin tensor_ops

use ndarray::{array, Array2};
use rand::Rng;

fn main() {
    println!("=== Rust Tensor Operations Demo ===\n");

    // Create tensors
    let a: Array2<f64> = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
    println!("Matrix A:\n{:?}\n", a);

    let b: Array2<f64> = array![[9.0, 8.0, 7.0], [6.0, 5.0, 4.0], [3.0, 2.0, 1.0]];
    println!("Matrix B:\n{:?}\n", b);

    // Matrix operations
    let sum = &a + &b;
    println!("A + B:\n{:?}\n", sum);

    let product = a.dot(&b);
    println!("A @ B (matmul):\n{:?}\n", product);

    // Random tensor
    let mut rng = rand::thread_rng();
    let random: Array2<f64> =
        Array2::from_shape_fn((3, 3), |_| rng.gen::<f64>());
    println!("Random matrix:\n{:?}\n", random);

    // ReLU activation
    let with_negatives: Array2<f64> =
        Array2::from_shape_fn((3, 3), |_| rng.gen::<f64>() - 0.5);
    println!("Before ReLU:\n{:?}\n", with_negatives);
    let relu_result = with_negatives.mapv(|x| if x > 0.0 { x } else { 0.0 });
    println!("After ReLU:\n{:?}\n", relu_result);

    // Sigmoid activation
    let sigmoid_input: Array2<f64> = Array2::from_shape_fn((3, 3), |_| rng.gen::<f64>());
    println!("Before Sigmoid:\n{:?}\n", sigmoid_input);
    let sigmoid_result = sigmoid_input.mapv(|x| 1.0 / (1.0 + (-x).exp()));
    println!("After Sigmoid:\n{:?}\n", sigmoid_result);

    println!("Rust tensor operations working!");
}
