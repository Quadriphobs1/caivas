/**
 * CAIVAS TypeScript Entry Point
 * Run with: bun run src/ts/index.ts
 */

console.log("CAIVAS - AI Learning and Development Workspace");
console.log("================================================\n");

console.log("TypeScript/Bun environment is ready!");
console.log(`Bun version: ${Bun.version}`);
console.log(`TypeScript running on: ${process.platform}\n`);

// Quick tensor-like array demo
const tensor = [
  [1, 2, 3],
  [4, 5, 6],
  [7, 8, 9],
];

console.log("Sample 3x3 matrix:");
tensor.forEach((row) => console.log(`  [${row.join(", ")}]`));
