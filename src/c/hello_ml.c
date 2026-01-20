/**
 * Simple matrix operations in C for ML foundations.
 * Compile with: gcc -o build/hello_ml src/c/hello_ml.c -lm
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define ROWS 3
#define COLS 3

// Initialize matrix with random values
void init_matrix(double matrix[ROWS][COLS]) {
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) {
            matrix[i][j] = (double)rand() / RAND_MAX;
        }
    }
}

// Print matrix
void print_matrix(const char *name, double matrix[ROWS][COLS]) {
    printf("%s:\n", name);
    for (int i = 0; i < ROWS; i++) {
        printf("  [");
        for (int j = 0; j < COLS; j++) {
            printf("%7.4f", matrix[i][j]);
            if (j < COLS - 1) printf(", ");
        }
        printf("]\n");
    }
    printf("\n");
}

// Matrix multiplication
void matmul(double a[ROWS][COLS], double b[ROWS][COLS],
            double result[ROWS][COLS]) {
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) {
            result[i][j] = 0;
            for (int k = 0; k < COLS; k++) {
                result[i][j] += a[i][k] * b[k][j];
            }
        }
    }
}

// ReLU activation
void relu(double matrix[ROWS][COLS]) {
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) {
            matrix[i][j] = fmax(0.0, matrix[i][j]);
        }
    }
}

// Sigmoid activation
void sigmoid(double matrix[ROWS][COLS]) {
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) {
            matrix[i][j] = 1.0 / (1.0 + exp(-matrix[i][j]));
        }
    }
}

int main() {
    srand(time(NULL));

    printf("=== C ML Foundations Demo ===\n\n");

    double A[ROWS][COLS], B[ROWS][COLS], C[ROWS][COLS];

    init_matrix(A);
    init_matrix(B);

    print_matrix("Matrix A", A);
    print_matrix("Matrix B", B);

    // Matrix multiplication
    matmul(A, B, C);
    print_matrix("A x B", C);

    // Apply ReLU
    init_matrix(A);
    // Shift to have some negative values
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) {
            A[i][j] -= 0.5;
        }
    }
    print_matrix("Before ReLU", A);
    relu(A);
    print_matrix("After ReLU", A);

    // Apply Sigmoid
    init_matrix(B);
    print_matrix("Before Sigmoid", B);
    sigmoid(B);
    print_matrix("After Sigmoid", B);

    printf("C ML foundations working!\n");
    return 0;
}
