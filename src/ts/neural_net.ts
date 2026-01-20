/**
 * Simple Neural Network in TypeScript for learning.
 * Run with: bun run src/ts/neural_net.ts
 */

type Matrix = number[][];
type Vector = number[];

class NeuralNetwork {
  private weightsIH: Matrix; // Input to Hidden
  private weightsHO: Matrix; // Hidden to Output
  private hiddenSize: number;

  constructor(
    private inputSize: number,
    hiddenSize: number,
    private outputSize: number
  ) {
    this.hiddenSize = hiddenSize;
    this.weightsIH = this.initWeights(inputSize, hiddenSize);
    this.weightsHO = this.initWeights(hiddenSize, outputSize);
  }

  private initWeights(rows: number, cols: number): Matrix {
    return Array.from({ length: rows }, () =>
      Array.from({ length: cols }, () => (Math.random() - 0.5) * 2)
    );
  }

  private relu(x: number): number {
    return Math.max(0, x);
  }

  private sigmoid(x: number): number {
    return 1 / (1 + Math.exp(-x));
  }

  forward(input: Vector): Vector {
    // Input to Hidden layer
    const hidden: Vector = new Array(this.hiddenSize).fill(0);
    for (let h = 0; h < this.hiddenSize; h++) {
      for (let i = 0; i < this.inputSize; i++) {
        hidden[h] += input[i] * this.weightsIH[i][h];
      }
      hidden[h] = this.relu(hidden[h]); // ReLU activation
    }

    // Hidden to Output layer
    const output: Vector = new Array(this.outputSize).fill(0);
    for (let o = 0; o < this.outputSize; o++) {
      for (let h = 0; h < this.hiddenSize; h++) {
        output[o] += hidden[h] * this.weightsHO[h][o];
      }
      output[o] = this.sigmoid(output[o]); // Sigmoid activation
    }

    return output;
  }

  printInfo(): void {
    console.log("Neural Network Architecture:");
    console.log(`  Input:  ${this.inputSize} neurons`);
    console.log(`  Hidden: ${this.hiddenSize} neurons (ReLU)`);
    console.log(`  Output: ${this.outputSize} neurons (Sigmoid)`);
  }
}

// Demo
console.log("=== TypeScript Neural Network Demo ===\n");

const nn = new NeuralNetwork(4, 8, 2);
nn.printInfo();

// Sample input (like iris features)
const input = [5.1, 3.5, 1.4, 0.2];
console.log(`\nInput: [${input.map((v) => v.toFixed(2)).join(", ")}]`);

const output = nn.forward(input);
console.log(`Output: [${output.map((v) => v.toFixed(4)).join(", ")}]`);

console.log("\nTypeScript Neural Network working!");

export {};
