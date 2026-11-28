// driver.cjs — the program's driver (CommonJS, loaded by the tiny main.ts).
//
// Fast path: the native addon reads the cases file itself (mmap), answers
// every case, writes answers.json, and exits the process at once — so the
// run never pays for Node's JSON.parse, per-case string shuffling,
// JSON.stringify, or its shutdown. Any failure (the addon missing, this
// CPU having no AVX2, a file the addon refuses) falls through to the
// pure-JS solver in solve.cjs, which answers the same patch for every case.
'use strict';

const fs = require('node:fs');
const path = require('node:path');

const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const inPath = path.join(inputDir, 'cases.json');
const outPath = path.join(outputDir, 'answers.json');

fs.mkdirSync(outputDir, { recursive: true });

let done = false;
try {
  const native = require('./diff-native.node');
  if (native && typeof native.runFile === 'function') {
    native.runFile(inPath, outPath); // exits the process on success
    done = true; // unreachable when the native path succeeds
  }
} catch (e) {
  // Fall through to the JS solver below.
}

if (!done) {
  const solve = require('./solve.cjs');
  const raw = fs.readFileSync(inPath, 'utf8');
  const cases = JSON.parse(raw);
  const out = cases.map((c) => solve.run(c.input));
  fs.writeFileSync(outPath, JSON.stringify(out));
}
