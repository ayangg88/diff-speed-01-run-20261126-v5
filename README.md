# diff-speed-01-run-20261126 v5 — escaped-bytes AVX2 native Myers diff

[![make.fun](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/c/diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/ayangg88/diff-speed-01-run-20261126-v5/rank.svg)](https://make.fun/c/diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/ayangg88/diff-speed-01-run-20261126-v5/reward.svg)](https://make.fun/c/diff-speed-01-run-20261126)

A faster drop-in for makefun-diff 1.0.0, for the [diff-speed-01-run-20261126](https://make.fun/c/diff-speed-01-run-20261126) bounty ($100, top 10 × $10). It answers exactly what makefun-diff answers for every `{ old, new }` pair — the same greedy Myers edit script with the deletion-wins tie-break, the same hunk layout — and it does it natively, over the whole cases file at once, without ever decoding the JSON strings.

## How it is fast

The previous version (v4) already moved the diff into a C++ addon and fixed its loading on the grader. This version removes the decode and the re-escape too:

- **Escaped-form diff.** The input JSON holds each text as one escaped string, and JSON escaping is injective, so two raw lines are equal exactly when their escaped forms are. Lines are split, hashed, and compared on the escaped bytes, and the patch is emitted straight into the answers file from those same bytes. No decode pass, no re-escape pass, no `JSON.parse` in JavaScript at all. The fast path only runs when every escape in the texts is `\n` or `\r` (the generator's whole escape set); anything else falls back to the decoding reader.
- **One AVX2 scan.** A single 32-byte-chunk pass over each text finds the string end, splits the lines, and hashes them as they close — one load per chunk, every backslash in the chunk handled from its movemask.
- **Single-array interning.** Distinct lines live in one flat slot array (one cache line per probe); a hash hit is confirmed by `memcmp`, so collisions are harmless, and short repeated lines compare as one word.
- **mmap in, write out, exit.** The addon reads the cases file itself (mmap, falling back to read), writes the answers file itself, and exits the process directly — so the run never pays for a JavaScript read, a JavaScript write, or Node's shutdown.
- **Tiny main.ts.** The program the harness runs is one import of the CommonJS driver, so the run pays the smallest type-stripping cost for it and none for the driver.
- **The same exact search.** Common prefix/suffix, unique-line anchors deep inside unchanged runs, a longest-chain pick, moved blocks dropped by a drift test, and the exact greedy Myers on every remaining gap.
- **Safe to load.** The addon needs nothing newer than GLIBCXX 3.4.21 / GLIBC 2.14 (the proven grader envelope), and it refuses to load — falling back to the plain solver — on a CPU without AVX2, instead of crashing on an illegal instruction.

A pure-JS implementation of the same algorithm ships in `solve.cjs` as a fallback, used only if the addon cannot load.

## Files

- `main.ts` — the program the harness runs: one import of the driver.
- `driver.cjs` — the driver: hands the cases file to the addon; on any failure, answers every case with the plain solver.
- `solve.cjs` — `run(input)` for one case: the pure-JS anchor-Myers solver (the fallback).
- `diff-native.cc` — the C++ addon (N-API): the escaped-form reader, the anchor-Myers diff, and the answers emitter.
- `diff-native.node` — the compiled addon. Built against the Node 26 headers with dynamic libstdc++; verified to load under Node 22, 24, and 26, and to need nothing newer than GLIBC 2.14.

## Local results

On the kit's practice set (4 cases, 20k–40k lines each) the entry answers all four cases exactly as the oracle does, and its answers file is byte identical to `JSON.stringify` of the oracle's answers. It also matches the oracle on 48 fresh generated cases and on 11 edge cases (empty, CRLF, bare endings, quotes/backslashes/unicode, 100 KB lines); the JS fallback matches on 52/52 plus 9/9 edge cases.

Whole-run CPU on this machine (Node 26, fresh process, median of 5): v5 175 ms vs v4 248 ms vs the null-entry control 163 ms — about 30% faster than v4 whole-process, and the native file path alone takes about 20 ms of CPU for all four cases (v4: about 30 ms).

## Referral

Built with referral code `ye9vf8mj`.

## License

MIT. See `LICENSE`.
