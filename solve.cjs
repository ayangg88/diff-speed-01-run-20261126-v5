// solve.cjs — pure-JavaScript solver for makefun-diff 1.0.0.
//
// This is the fallback path for the diff-speed entry: it answers the same
// patch the native addon answers, for every { old, new } pair, so the entry
// still scores if the addon cannot load. It is deliberately plain
// JavaScript — no native code, no dependencies — so it runs anywhere Node
// runs.
//
// The algorithm is the reference's own: split both texts into lines (a
// line ends after '\n'; a last line without one is a line too); trim the
// common prefix and suffix; split the middle with an anchor chain (unique
// lines deep inside runs of equal lines, longest chain, moved regions
// dropped); solve each gap with the greedy Myers search (furthest-reaching
// path per diagonal, deletion winning every tie, snakes followed to their
// end, first path to both ends winning); then lay the patch out with the
// reference's header, hunk headers, three kept lines of context, deletions
// before insertions, and the '%' marker for a line written without its
// newline. Two lines are equal only when their bytes match, so working on
// UTF-16 code units is the same as working on UTF-8 bytes for every real
// input.

'use strict';

const KEEP = 0;
const DEL = 1;
const INS = 2;
const CONTEXT = 3;

// Cut a text into lines and hash each one with FNV-1a, so equal lines can
// be found without comparing text. Returns parallel Int32/Uint32 arrays.
function scanLines(text) {
  const starts = [];
  const ends = [];
  const hashes = [];
  let i = 0;
  const n = text.length;
  while (i < n) {
    const j = text.indexOf('\n', i);
    const e = j === -1 ? n : j + 1;
    starts.push(i);
    ends.push(e);
    let h = 0x811c9dc5;
    for (let p = i; p < e; p++) {
      h ^= text.charCodeAt(p);
      h = Math.imul(h, 0x01000193);
    }
    hashes.push(h >>> 0);
    i = e;
  }
  return {
    starts: Int32Array.from(starts),
    ends: Int32Array.from(ends),
    hashes: Uint32Array.from(hashes),
  };
}

// Give every distinct line an id shared by both texts. Lines are bucketed
// by hash; a hit is confirmed by comparing the line text, so equal ids
// mean identical lines even when two different lines share a hash.
class LineIds {
  constructor() {
    this.byHash = new Map();
    this.repText = [];
    this.repStart = [];
    this.repEnd = [];
    this.nextId = 0;
  }
  idFor(text, spans, idx) {
    const h = spans.hashes[idx];
    const s = spans.starts[idx];
    const e = spans.ends[idx];
    let id = this.byHash.get(h);
    if (id !== undefined) {
      if (text.slice(s, e) === this.repText[id].slice(this.repStart[id], this.repEnd[id])) {
        return id;
      }
      // Hash collision between distinct lines: keep a second bucket keyed
      // by the line itself.
      const key = h + ':' + text.slice(s, e);
      let id2 = this.byHash.get(key);
      if (id2 === undefined) {
        id2 = this.nextId++;
        this.byHash.set(key, id2);
        this.repText[id2] = text;
        this.repStart[id2] = s;
        this.repEnd[id2] = e;
      }
      return id2;
    }
    id = this.nextId++;
    this.byHash.set(h, id);
    this.repText[id] = text;
    this.repStart[id] = s;
    this.repEnd[id] = e;
    return id;
  }
}

// The exact greedy Myers search on id slices, returning runs of
// keep/delete/insert. On each diagonal the furthest-reaching path wins;
// where a deletion and an insertion reach the same point, the deletion's
// path wins; every snake is followed to its end; the first path to reach
// both ends wins, and the backtrack uses the same rule at every depth.
function myersRuns(a, b) {
  const n = a.length;
  const m = b.length;
  const ap = new Int32Array(n + 1);
  const bp = new Int32Array(m + 1);
  ap.set(a);
  bp.set(b);
  ap[n] = -1;
  bp[m] = -2;
  const snake = (x, y) => {
    while (x < n && y < m && ap[x] === bp[y]) {
      x++;
      y++;
    }
    return [x, y];
  };
  const rows = [];
  let [x, y] = snake(0, 0);
  rows[0] = new Int32Array(1);
  rows[0][0] = x;
  let D = 0;
  let K = 0;
  if (x !== n || y !== m) {
    outer: for (let d = 1; d <= n + m; d++) {
      const vp = rows[d - 1];
      const vc = new Int32Array(2 * d + 1);
      rows[d] = vc;
      const put = (k, x0) => {
        vc[k + d] = x0;
        if (x0 === n && x0 - k === m) {
          D = d;
          K = k;
          return true;
        }
        return false;
      };
      {
        // k = -d: only the insertion's path can reach it.
        const ins = vp[0];
        let done = false;
        if (ins >= 0 && ins + d - 1 < m) {
          const [x0] = snake(ins, ins + d);
          if (put(-d, x0)) done = true;
        } else {
          vc[0] = -1;
        }
        if (done) break outer;
      }
      for (let k = -d + 2; k <= d - 2; k += 2) {
        const delPrev = vp[k - 1 + (d - 1)];
        const insPrev = vp[k + 1 + (d - 1)];
        const xd = delPrev >= 0 && delPrev < n ? delPrev + 1 : -1;
        const xi = insPrev >= 0 && insPrev - k - 1 < m ? insPrev : -1;
        const x0in = xd >= xi ? xd : xi;
        if (x0in < 0) {
          vc[k + d] = -1;
        } else {
          const [x0] = snake(x0in, x0in - k);
          if (put(k, x0)) break outer;
        }
      }
      {
        // k = +d: only the deletion's path can reach it.
        const del = vp[2 * (d - 1)];
        if (del >= 0 && del < n) {
          const [x0] = snake(del + 1, del + 1 - d);
          if (put(d, x0)) break outer;
        } else {
          vc[2 * d] = -1;
        }
      }
    }
    if (D === 0) {
      throw new Error('makefun-diff: the search ended without reaching both ends');
    }
  }
  const steps = [];
  let k = K;
  let X = rows[D][K + D];
  for (let d = D; d >= 1; d--) {
    const vp = rows[d - 1];
    const delPrev = k > -d ? vp[k - 1 + (d - 1)] : -1;
    const insPrev = k < d ? vp[k + 1 + (d - 1)] : -1;
    const canDel = delPrev >= 0 && delPrev < n;
    const canIns = insPrev >= 0 && insPrev - (k + 1) < m;
    let xMove;
    let edit;
    if (canDel && (!canIns || delPrev >= insPrev - 1)) {
      xMove = delPrev + 1;
      edit = DEL;
      k = k - 1;
    } else {
      xMove = insPrev;
      edit = INS;
      k = k + 1;
    }
    steps.push({ keep: X - xMove, edit });
    X = vp[k + (d - 1)];
  }
  const runs = [];
  const push = (kind, count) => {
    if (count <= 0) return;
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === kind) last.count += count;
    else runs.push({ kind, count });
  };
  push(KEEP, X);
  for (let i = steps.length - 1; i >= 0; i--) {
    push(steps[i].edit, 1);
    push(KEEP, steps[i].keep);
  }
  return runs;
}

// The anchor chain over a middle pair: unique-in-both lines deep inside a
// run of at least four equal lines, longest chain earliest in A, moved
// blocks dropped by the drift test. Returns [i, j] pairs in middle coords.
function anchorPairs(idA, idB, a0, a1, b0, b1, nextId) {
  const n = idA.length;
  const m = idB.length;
  const midA = idA.subarray(a0, a1);
  const midB = idB.subarray(b0, b1);
  const nA = midA.length;
  const nB = midB.length;
  const cntA = new Int32Array(nextId);
  const cntB = new Int32Array(nextId);
  for (let i = 0; i < nA; i++) cntA[midA[i]]++;
  for (let j = 0; j < nB; j++) cntB[midB[j]]++;
  const singleB = new Int32Array(nextId).fill(-1);
  for (let j = 0; j < nB; j++) if (cntB[midB[j]] === 1) singleB[midB[j]] = j;
  const K = 4;
  const candI = [];
  const candJ = [];
  for (let i = 0; i < nA; i++) {
    const id = midA[i];
    if (cntA[id] !== 1) continue;
    const j = singleB[id];
    if (j < 0) continue;
    const gi = a0 + i;
    const gj = b0 + j;
    let left = 0;
    for (let t = 1; t <= K && gi - t >= 0 && gj - t >= 0 && idA[gi - t] === idB[gj - t]; t++) left++;
    if (left < K) continue;
    let right = 0;
    for (let t = 1; t <= K && gi + t < n && gj + t < m && idA[gi + t] === idB[gj + t]; t++) right++;
    if (right < K) continue;
    candI.push(i);
    candJ.push(j);
  }
  const k = candJ.length;
  const bit = new Int32Array(nB + 2);
  const bitQuery = (rev) => {
    let best = 0;
    for (let x = rev; x > 0; x -= x & -x) if (bit[x] > best) best = bit[x];
    return best;
  };
  const bitUpdate = (rev, val) => {
    for (let x = rev; x < bit.length; x += x & -x) if (val > bit[x]) bit[x] = val;
  };
  const suf = new Int32Array(k);
  for (let i = k - 1; i >= 0; i--) {
    const rev = nB - candJ[i];
    const best = bitQuery(rev - 1);
    suf[i] = best + 1;
    bitUpdate(rev, best + 1);
  }
  let longest = 0;
  for (let i = 0; i < k; i++) if (suf[i] > longest) longest = suf[i];
  const pairs = [];
  let lastJ = -1;
  let rem = longest;
  for (let i = 0; i < k && rem > 0; i++) {
    if (candJ[i] > lastJ && suf[i] === rem) {
      pairs.push([candI[i], candJ[i]]);
      lastJ = candJ[i];
      rem--;
    }
  }
  // Drop moved regions: the chain is cut into maximal runs of equal drift
  // (j - i), and a run whose drift differs from the run before or after it
  // by more than T is a region that moved, not a stationary stretch. The
  // exact search on the merged gap decides a dropped region instead, so
  // dropping can only cost time, never correctness.
  const T = 3;
  const keep = new Array(pairs.length).fill(true);
  let t = 0;
  while (t < pairs.length) {
    let u = t;
    const d = pairs[t][1] - pairs[t][0];
    while (u + 1 < pairs.length && pairs[u + 1][1] - pairs[u + 1][0] === d) u++;
    const hasPrev = t > 0;
    const hasNext = u + 1 < pairs.length;
    const dPrev = hasPrev ? pairs[t - 1][1] - pairs[t - 1][0] : null;
    const dNext = hasNext ? pairs[u + 1][1] - pairs[u + 1][0] : null;
    let flag = false;
    if (hasPrev && hasNext) flag = Math.abs(d - dPrev) > T || Math.abs(d - dNext) > T;
    else if (hasPrev) flag = Math.abs(d - dPrev) > T;
    else if (hasNext) flag = Math.abs(d - dNext) > T;
    if (flag) for (let v = t; v <= u; v++) keep[v] = false;
    t = u + 1;
  }
  return pairs.filter((_, v) => keep[v]);
}

// One patch line: the op, the line itself, and, when the line ends its text
// without a newline, a newline plus the '%' marker line.
function written(op, line) {
  return line.endsWith('\n') ? op + line : op + line + '\n%\n';
}

function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const A = scanLines(input.old);
  const B = scanLines(input.new);
  const n = A.starts.length;
  const m = B.starts.length;
  const ids = new LineIds();
  const idA = new Int32Array(n);
  const idB = new Int32Array(m);
  for (let i = 0; i < n; i++) idA[i] = ids.idFor(input.old, A, i);
  for (let j = 0; j < m; j++) idB[j] = ids.idFor(input.new, B, j);
  const nextId = ids.nextId;

  let prefix = 0;
  while (prefix < n && prefix < m && idA[prefix] === idB[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && idA[n - 1 - suffix] === idB[m - 1 - suffix]) suffix++;
  const a0 = prefix;
  const a1 = n - suffix;
  const b0 = prefix;
  const b1 = m - suffix;
  const nA = a1 - a0;
  const nB = b1 - b0;

  const runs = [];
  const push = (kind, count) => {
    if (count <= 0) return;
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === kind) last.count += count;
    else runs.push({ kind, count });
  };
  if (prefix > 0) push(KEEP, prefix);
  if (nA > 0 || nB > 0) {
    const pairs = anchorPairs(idA, idB, a0, a1, b0, b1, nextId);
    const midA = idA.subarray(a0, a1);
    const midB = idB.subarray(b0, b1);
    let ai = 0;
    let bj = 0;
    const gapRuns = (ae, be) => {
      if (ae === ai && be === bj) return;
      const ga = ae - ai;
      const gb = be - bj;
      if (ga === 0) {
        push(INS, gb);
        return;
      }
      if (gb === 0) {
        push(DEL, ga);
        return;
      }
      let equal = ga === gb;
      if (equal) {
        for (let t = 0; t < ga; t++) {
          if (midA[ai + t] !== midB[bj + t]) {
            equal = false;
            break;
          }
        }
      }
      if (equal) {
        push(KEEP, ga);
        return;
      }
      const gr = myersRuns(midA.subarray(ai, ae), midB.subarray(bj, be));
      for (const r of gr) push(r.kind, r.count);
    };
    for (const [i, j] of pairs) {
      gapRuns(i, j);
      push(KEEP, 1);
      ai = i + 1;
      bj = j + 1;
    }
    gapRuns(nA, nB);
  }
  if (suffix > 0) push(KEEP, suffix);

  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DEL) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }
  const lineA = (idx) => input.old.slice(A.starts[idx], A.ends[idx]);
  const lineB = (idx) => input.new.slice(B.starts[idx], B.ends[idx]);
  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written('=', lineA(at)));
      for (let i = 0; i < c.dels; i++) out.push(written('-', lineA(c.o + i)));
      for (let i = 0; i < c.ins; i++) out.push(written('+', lineB(c.p + i)));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', lineA(at)));
  }
  return out.join('');
}

module.exports = { run };
