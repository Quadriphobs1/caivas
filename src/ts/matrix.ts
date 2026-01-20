/**
 * Matrix operations in TypeScript for ML foundations.
 * Run with: bun run src/ts/matrix.ts
 */

type Matrix = number[][];

class MatrixOps {
  /**
   * Create a matrix filled with zeros
   */
  static zeros(rows: number, cols: number): Matrix {
    return Array.from({ length: rows }, () => Array(cols).fill(0));
  }

  /**
   * Create a matrix filled with random values [0, 1)
   */
  static random(rows: number, cols: number): Matrix {
    return Array.from({ length: rows }, () =>
      Array.from({ length: cols }, () => Math.random())
    );
  }

  /**
   * Matrix multiplication
   */
  static matmul(a: Matrix, b: Matrix): Matrix {
    const rowsA = a.length;
    const colsA = a[0].length;
    const colsB = b[0].length;

    const result = this.zeros(rowsA, colsB);

    for (let i = 0; i < rowsA; i++) {
      for (let j = 0; j < colsB; j++) {
        for (let k = 0; k < colsA; k++) {
          result[i][j] += a[i][k] * b[k][j];
        }
      }
    }

    return result;
  }

  /**
   * Element-wise ReLU activation
   */
  static relu(m: Matrix): Matrix {
    return m.map((row) => row.map((val) => Math.max(0, val)));
  }

  /**
   * Element-wise Sigmoid activation
   */
  static sigmoid(m: Matrix): Matrix {
    return m.map((row) => row.map((val) => 1 / (1 + Math.exp(-val))));
  }

  /**
   * Print matrix with formatting
   */
  static print(name: string, m: Matrix): void {
    console.log(`${name}:`);
    m.forEach((row) => {
      const formatted = row.map((v) => v.toFixed(4).padStart(8)).join(", ");
      console.log(`  [${formatted}]`);
    });
    console.log();
  }
}

// Demo
console.log("=== TypeScript Matrix Operations Demo ===\n");

const A = MatrixOps.random(3, 3);
const B = MatrixOps.random(3, 3);

MatrixOps.print("Matrix A", A);
MatrixOps.print("Matrix B", B);

const C = MatrixOps.matmul(A, B);
MatrixOps.print("A x B", C);

// ReLU demo
const withNegatives = A.map((row) => row.map((v) => v - 0.5));
MatrixOps.print("Before ReLU", withNegatives);
MatrixOps.print("After ReLU", MatrixOps.relu(withNegatives));

// Sigmoid demo
MatrixOps.print("Before Sigmoid", B);
MatrixOps.print("After Sigmoid", MatrixOps.sigmoid(B));

console.log("TypeScript matrix operations working!");

export {};
