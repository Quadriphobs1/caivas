//! Matrix operations in Zig for ML foundations.
//! Run with: zig run src/zig/matrix.zig

const std = @import("std");
const print = std.debug.print;

const Matrix = struct {
    data: [][]f64,
    rows: usize,
    cols: usize,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, rows: usize, cols: usize) !Matrix {
        const data = try allocator.alloc([]f64, rows);
        for (data) |*row| {
            row.* = try allocator.alloc(f64, cols);
        }
        return Matrix{
            .data = data,
            .rows = rows,
            .cols = cols,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Matrix) void {
        for (self.data) |row| {
            self.allocator.free(row);
        }
        self.allocator.free(self.data);
    }

    pub fn fill_random(self: *Matrix, rng: *std.Random) void {
        for (self.data) |row| {
            for (row) |*val| {
                val.* = rng.float(f64);
            }
        }
    }

    pub fn print_matrix(self: *const Matrix, name: []const u8) void {
        print("{s}:\n", .{name});
        for (self.data) |row| {
            print("  [", .{});
            for (row, 0..) |val, i| {
                print("{d:7.4}", .{val});
                if (i < row.len - 1) print(", ", .{});
            }
            print("]\n", .{});
        }
        print("\n", .{});
    }

    pub fn relu(self: *Matrix) void {
        for (self.data) |row| {
            for (row) |*val| {
                val.* = @max(0.0, val.*);
            }
        }
    }

    pub fn sigmoid(self: *Matrix) void {
        for (self.data) |row| {
            for (row) |*val| {
                val.* = 1.0 / (1.0 + @exp(-val.*));
            }
        }
    }
};

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    print("=== Zig Matrix Operations Demo ===\n\n", .{});

    var prng = std.Random.DefaultPrng.init(42);
    var rng = prng.random();

    // Create and fill matrix
    var matrix = try Matrix.init(allocator, 3, 3);
    defer matrix.deinit();

    matrix.fill_random(&rng);
    matrix.print_matrix("Random Matrix");

    // Apply ReLU
    var relu_matrix = try Matrix.init(allocator, 3, 3);
    defer relu_matrix.deinit();

    for (relu_matrix.data, 0..) |row, i| {
        for (row, 0..) |*val, j| {
            val.* = matrix.data[i][j] - 0.5; // Shift to have negatives
        }
    }
    relu_matrix.print_matrix("Before ReLU");
    relu_matrix.relu();
    relu_matrix.print_matrix("After ReLU");

    // Apply Sigmoid
    var sig_matrix = try Matrix.init(allocator, 3, 3);
    defer sig_matrix.deinit();

    sig_matrix.fill_random(&rng);
    sig_matrix.print_matrix("Before Sigmoid");
    sig_matrix.sigmoid();
    sig_matrix.print_matrix("After Sigmoid");

    print("Zig matrix operations working!\n", .{});
}
