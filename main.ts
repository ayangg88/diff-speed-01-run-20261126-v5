// main.ts — the program the harness runs: node /bot/main.ts (node 22).
// It only hands off to the CommonJS driver, so the run pays the smallest
// type-stripping cost for this file and none for the driver.
import './driver.cjs';
