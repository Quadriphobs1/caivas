/**
 * Simple neural network in C++ for learning.
 * Compile with: clang++ -std=c++17 -o build/neural_net src/cpp/neural_net.cpp
 */

#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using Matrix = std::vector<std::vector<double>>;

class NeuralNetwork {
  public:
    NeuralNetwork(int input_size, int hidden_size, int output_size)
        : input_size_(input_size), hidden_size_(hidden_size),
          output_size_(output_size) {
        init_weights();
    }

    std::vector<double> forward(const std::vector<double> &input) {
        // Input to hidden
        hidden_ = std::vector<double>(hidden_size_, 0.0);
        for (int i = 0; i < hidden_size_; i++) {
            for (int j = 0; j < input_size_; j++) {
                hidden_[i] += input[j] * weights_ih_[j][i];
            }
            hidden_[i] = relu(hidden_[i]);
        }

        // Hidden to output
        std::vector<double> output(output_size_, 0.0);
        for (int i = 0; i < output_size_; i++) {
            for (int j = 0; j < hidden_size_; j++) {
                output[i] += hidden_[j] * weights_ho_[j][i];
            }
            output[i] = sigmoid(output[i]);
        }

        return output;
    }

    void print_info() const {
        std::cout << "Neural Network Architecture:\n";
        std::cout << "  Input:  " << input_size_ << " neurons\n";
        std::cout << "  Hidden: " << hidden_size_ << " neurons (ReLU)\n";
        std::cout << "  Output: " << output_size_ << " neurons (Sigmoid)\n";
    }

  private:
    int input_size_, hidden_size_, output_size_;
    Matrix weights_ih_, weights_ho_;
    std::vector<double> hidden_;

    void init_weights() {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<> dist(0.0, 0.5);

        weights_ih_.resize(input_size_,
                           std::vector<double>(hidden_size_));
        for (int i = 0; i < input_size_; i++) {
            for (int j = 0; j < hidden_size_; j++) {
                weights_ih_[i][j] = dist(gen);
            }
        }

        weights_ho_.resize(hidden_size_,
                           std::vector<double>(output_size_));
        for (int i = 0; i < hidden_size_; i++) {
            for (int j = 0; j < output_size_; j++) {
                weights_ho_[i][j] = dist(gen);
            }
        }
    }

    static double relu(double x) { return std::max(0.0, x); }
    static double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
};

int main() {
    std::cout << "=== C++ Neural Network Demo ===\n\n";

    NeuralNetwork nn(4, 8, 2);
    nn.print_info();

    // Sample input (like iris features)
    std::vector<double> input = {5.1, 3.5, 1.4, 0.2};

    std::cout << "\nInput: [";
    for (size_t i = 0; i < input.size(); i++) {
        std::cout << std::fixed << std::setprecision(2) << input[i];
        if (i < input.size() - 1) std::cout << ", ";
    }
    std::cout << "]\n";

    auto output = nn.forward(input);

    std::cout << "Output: [";
    for (size_t i = 0; i < output.size(); i++) {
        std::cout << std::fixed << std::setprecision(4) << output[i];
        if (i < output.size() - 1) std::cout << ", ";
    }
    std::cout << "]\n";

    std::cout << "\nC++ Neural Network working!\n";
    return 0;
}
