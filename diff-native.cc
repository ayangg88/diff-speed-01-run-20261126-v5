// diff-native-v5.cc — a faster native diff engine for make.fun
// diff-speed-01-run-20261126 (v5: escaped-form, zero-decode).
//
// The whole-file path works on the cases file's ESCAPED bytes: the input
// JSON holds each text as one escaped string, and JSON escaping is
// injective, so two raw lines are equal exactly when their escaped forms
// are. Lines are therefore split, hashed and compared on the escaped
// bytes, and the patch is emitted straight into the answers file from
// those same bytes — no decode pass, no re-escape pass, no JSON.parse in
// JavaScript at all. The fast path only runs when every escape in the
// texts is \n or \r (the generator's whole escape set); anything else
// falls back to the decoding reader, which is v4's exact path.
//
// Exactness: the search is the reference's greedy Myers with the
// deletion-wins tie-break, run inside gaps between anchors that only
// split the texts; the patch layout is the reference's own. Line
// identity comes from an open-addressing table keyed by the line hash
// and confirmed by memcmp, so a hash collision can only cost a probe.
//
// The addon reads the input itself (mmap, falling back to read), writes
// the answers file itself, and exits the process directly, so the run
// never pays for a JavaScript read, a JavaScript write, or Node's
// shutdown. A failure anywhere throws back to JavaScript, which answers
// the same patch with the plain solver instead.
#include <node_api.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <immintrin.h>
#include <cpuid.h>
#include <new>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

// Local definition of a libstdc++ helper. GCC 13's headers emit calls to
// std::__throw_bad_array_new_length from inlined vector-growth code, which
// drags in GLIBCXX_3.4.29 — a version the grader's older libstdc++ may not
// have. The helper only fires on an array-new length overflow, which this
// engine never approaches for its bounded inputs, so this definition is
// never called in practice; it exists so the addon loads on any libstdc++
// that v3's addon (GLIBCXX_3.4.21 at most) already proved loads. Defined
// under its mangled name so no namespace std definition is needed.
extern "C" void _ZSt28__throw_bad_array_new_lengthv() {
  throw std::bad_alloc();
}

namespace {

// ---------------------------------------------------------------- utilities

inline uint64_t loadSmall(const uint8_t* p, size_t n) {
  uint64_t w = 0;
  for (size_t i = 0; i < n; i++) w |= (uint64_t)p[i] << (8 * i);
  return w;
}

// v4's line hash: length, first eight bytes, last eight bytes. Two
// different lines can share it; the interner always confirms with
// memcmp, so a collision only costs a probe.
inline uint64_t lineHash(const uint8_t* s, size_t len) {
  uint64_t a, b;
  if (len >= 8) {
    std::memcpy(&a, s, 8);
    std::memcpy(&b, s + len - 8, 8);
  } else {
    a = loadSmall(s, len);
    b = a;
  }
  uint64_t h = (a ^ (b * 0x9e3779b97f4a7c15ull) ^ (uint64_t)len) *
               0xbf58476d1ce4e5b9ull;
  return h ^ (h >> 32);
}

inline uint64_t hasByte(uint64_t w, uint8_t b) {
  uint64_t x = w ^ (0x0101010101010101ull * b);
  return (x - 0x0101010101010101ull) & ~x & 0x8080808080808080ull;
}

// One 16-byte mask of the bytes that end a raw run (SSE2, baseline
// x86-64): backslash, quote, a control byte, or a high byte.
inline int specialMask(const uint8_t* p) {
  __m128i v = _mm_loadu_si128((const __m128i*)p);
  __m128i bs = _mm_cmpeq_epi8(v, _mm_set1_epi8('\\'));
  __m128i qu = _mm_cmpeq_epi8(v, _mm_set1_epi8('"'));
  __m128i lo = _mm_cmplt_epi8(v, _mm_set1_epi8(0x20));
  return _mm_movemask_epi8(_mm_or_si128(_mm_or_si128(bs, qu), lo));
}

// AVX2: the offset of the first byte that is a backslash, a quote, or a
// raw control byte (< 0x20), or -1 when the 32 bytes hold none. The
// control test works on the bytes xored with 0x80, which maps 0x00..0x1f
// to 0x80..0x9f (signed -128..-97, below -96) and every other byte to a
// value that is not below -96.
inline int findSpecial32(const uint8_t* p) {
  __m256i v = _mm256_loadu_si256((const __m256i*)p);
  __m256i bs = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('\\'));
  __m256i qu = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('"'));
  __m256i x = _mm256_xor_si256(v, _mm256_set1_epi8((char)0x80));
  __m256i lo = _mm256_cmpgt_epi8(_mm256_set1_epi8((char)0xA0), x);
  uint32_t mask = (uint32_t)_mm256_movemask_epi8(
      _mm256_or_si256(_mm256_or_si256(bs, qu), lo));
  if (!mask) return -1;
  return __builtin_ctz(mask);
}

// ------------------------------------------------------------- line spans

struct Span {
  int32_t s;  // first byte of the line
  int32_t e;  // one past its last byte ('\n' included when present)
  uint64_t h; // lineHash over [s, e)
};

// Cut a buffer into line spans (decoded form: a line ends after '\n').
std::vector<Span> scanSpans(const uint8_t* t, size_t len) {
  std::vector<Span> out;
  out.reserve(len / 24 + 1);
  size_t i = 0;
  while (i < len) {
    size_t j = i;
    size_t e = len;
    while (j + 16 <= len) {
      __m128i v = _mm_loadu_si128((const __m128i*)(t + j));
      int mask = _mm_movemask_epi8(
          _mm_cmpeq_epi8(v, _mm_set1_epi8('\n')));
      if (mask) {
        e = j + (size_t)__builtin_ctz((unsigned)mask) + 1;
        break;
      }
      j += 16;
    }
    if (e == len) {
      while (j < len) {
        if (t[j] == '\n') {
          e = j + 1;
          break;
        }
        j++;
      }
    }
    out.push_back({(int32_t)i, (int32_t)e, lineHash(t + i, e - i)});
    i = e;
  }
  return out;
}

// One run of the edit script: keep, delete, or insert `count` lines.
struct EditRun {
  int kind; // 0 keep, 1 delete, 2 insert
  int count;
};

// One backtrack step: the snake kept after one edit.
struct Step {
  int keep;
  int edit;
};

// Scratch buffers reused across gaps and across cases.
struct Workspace {
  std::vector<int32_t> trace;
  struct Slot {
    uint64_t hash;
    int32_t idx;
    int32_t pad;
  };
  std::vector<Slot> slots;
  std::vector<int32_t> cntA, cntB, singleB, suf;
  std::vector<int> candI, candJ;
  std::vector<char> keepPair;
  std::vector<std::pair<int, int>> pairs;
  std::vector<Step> stepBuf;
  std::vector<EditRun> gapBuf;
  std::vector<EditRun> mainRuns;
};

// ---------------------------------------------------------------- interning

// Give every distinct line an id: equal bytes share one id, different
// bytes never do. A flat open-addressing table keyed by the line hash;
// the slot also stores the hash, so a probe whose hash differs moves on
// without a memcmp, and a hit is confirmed by length plus memcmp.
void internLines(const uint8_t* oldT, const std::vector<Span>& sA,
                 const uint8_t* newT, const std::vector<Span>& sB,
                 Workspace& ws, std::vector<int32_t>& idA,
                 std::vector<int32_t>& idB) {
  const int n = (int)sA.size(), m = (int)sB.size();
  idA.assign(n, -1);
  idB.assign(m, -1);
  size_t total = (size_t)n + m;
  size_t cap = 1024;
  while (cap < total * 2) cap <<= 1;
  const size_t mask = cap - 1;
  // One 16-byte slot per entry (hash + line index): a probe touches a
  // single cache line, and a hit is confirmed by length plus memcmp.
  std::vector<Workspace::Slot>& slots = ws.slots;
  slots.assign(cap, Workspace::Slot{0, -1, 0});
  auto view = [&](int g, const uint8_t*& p, int32_t& len) {
    if (g < n) {
      p = oldT + sA[g].s;
      len = sA[g].e - sA[g].s;
    } else {
      int j = g - n;
      p = newT + sB[j].s;
      len = sB[j].e - sB[j].s;
    }
  };
  auto idOf = [&](int g) -> int32_t { return g < n ? idA[g] : idB[g - n]; };
  auto setId = [&](int g, int32_t id) {
    if (g < n) idA[g] = id;
    else idB[g - n] = id;
  };
  int32_t nextId = 0;
  for (int g = 0; g < (int)total; g++) {
    uint64_t h = g < n ? sA[g].h : sB[g - n].h;
    size_t slot = (size_t)h & mask;
    const uint8_t* p;
    int32_t len;
    view(g, p, len);
    for (;;) {
      Workspace::Slot& s = slots[slot];
      if (s.idx < 0) {
        s.hash = h;
        s.idx = g;
        setId(g, nextId++);
        break;
      }
      if (s.hash == h) {
        const uint8_t* q;
        int32_t olen;
        view(s.idx, q, olen);
        // Short lines (the repeated ones) compare as one word, no call.
        bool same = false;
        if (olen == len) {
          if (len <= 8) {
            same = loadSmall(p, (size_t)len) == loadSmall(q, (size_t)len);
          } else {
            same = std::memcmp(p, q, (size_t)len) == 0;
          }
        }
        if (same) {
          setId(g, idOf(s.idx));
          break;
        }
      }
      slot = (slot + 1) & mask;
    }
  }
}

// ------------------------------------------------------------- Myers search

// Follow a run of equal ids from (x, y) as far as it goes, comparing whole
// blocks with memcmp and finishing the tail one id at a time.
inline void snake(const int32_t* ap, int n, int& x, const int32_t* bp, int m,
                  int& y) {
  for (;;) {
    int remA = n - x, remB = m - y;
    int rem = remA < remB ? remA : remB;
    if (rem <= 0) return;
    int chunk = rem > 16 ? 16 : rem;
    if (std::memcmp(ap + x, bp + y, (size_t)chunk * 4) == 0) {
      x += chunk;
      y += chunk;
    } else {
      while (x < n && y < m && ap[x] == bp[y]) {
        ++x;
        ++y;
      }
      return;
    }
  }
}

// The exact greedy Myers search on id slices, with the reference's
// tie-breaks: on a diagonal the furthest-reaching path wins, and where a
// deletion and an insertion reach the same point the deletion's path wins.
void myersRuns(const int32_t* a, int n, const int32_t* b, int m,
               Workspace& ws, std::vector<EditRun>& out) {
  std::vector<int32_t>& trace = ws.trace;
  auto at = [&](int d, int k) -> int32_t& {
    return trace[(size_t)d * d + (size_t)(k + d)];
  };
  auto ensure = [&](int d) {
    size_t need = (size_t)(d + 1) * (d + 1);
    if (trace.size() < need) trace.resize(need);
  };
  ensure(0);
  int x = 0, y = 0;
  snake(a, n, x, b, m, y);
  at(0, 0) = x;
  int D = 0, K = 0;
  if (x != n || y != m) {
    const int maxD = n + m;
    bool done = false;
    for (int d = 1; d <= maxD && !done; d++) {
      ensure(d);
      {
        int32_t ins = at(d - 1, -(d - 1));
        int32_t x0 = -1;
        if (ins >= 0 && ins + d - 1 < m) x0 = ins;
        if (x0 < 0) {
          at(d, -d) = -1;
        } else {
          int y0 = x0 + d;
          snake(a, n, x0, b, m, y0);
          at(d, -d) = x0;
          if (x0 == n && y0 == m) {
            D = d;
            K = -d;
            done = true;
          }
        }
      }
      for (int k = -d + 2; k <= d - 2 && !done; k += 2) {
        int32_t delPrev = at(d - 1, k - 1);
        int32_t insPrev = at(d - 1, k + 1);
        int32_t xd = (delPrev >= 0 && delPrev < n) ? delPrev + 1 : -1;
        int32_t xi = (insPrev >= 0 && insPrev - k - 1 < m) ? insPrev : -1;
        int32_t x0in = xd >= xi ? xd : xi;
        if (x0in < 0) {
          at(d, k) = -1;
        } else {
          int x0 = x0in;
          int y0 = x0 - k;
          snake(a, n, x0, b, m, y0);
          at(d, k) = x0;
          if (x0 == n && y0 == m) {
            D = d;
            K = k;
            done = true;
          }
        }
      }
      if (!done) {
        int32_t del = at(d - 1, d - 1);
        int32_t x0 = -1;
        if (del >= 0 && del < n) x0 = del + 1;
        if (x0 < 0) {
          at(d, d) = -1;
        } else {
          int y0 = x0 - d;
          snake(a, n, x0, b, m, y0);
          at(d, d) = x0;
          if (x0 == n && y0 == m) {
            D = d;
            K = d;
            done = true;
          }
        }
      }
    }
    if (D == 0)
      throw std::runtime_error("diff: the search ended without reaching both ends");
  }
  std::vector<Step>& steps = ws.stepBuf;
  steps.clear();
  steps.reserve(D);
  {
    int k = K;
    int X = at(D, K);
    for (int d = D; d >= 1; d--) {
      int32_t delPrev = (k > -d) ? at(d - 1, k - 1) : -1;
      int32_t insPrev = (k < d) ? at(d - 1, k + 1) : -1;
      bool canDel = delPrev >= 0 && delPrev < n;
      bool canIns = insPrev >= 0 && insPrev - (k + 1) < m;
      int xMove, edit;
      if (canDel && (!canIns || delPrev >= insPrev - 1)) {
        xMove = delPrev + 1;
        edit = 1;
        k = k - 1;
      } else {
        xMove = insPrev;
        edit = 2;
        k = k + 1;
      }
      steps.push_back({X - xMove, edit});
      X = at(d - 1, k);
    }
    std::vector<EditRun>& runs = out;
    runs.clear();
    auto push = [&](int kind, int count) {
      if (count <= 0) return;
      if (!runs.empty() && runs.back().kind == kind) runs.back().count += count;
      else runs.push_back({kind, count});
    };
    push(0, X);
    for (int i = (int)steps.size() - 1; i >= 0; i--) {
      push(steps[i].edit, 1);
      push(0, steps[i].keep);
    }
  }
}

// ------------------------------------------------------- anchor decomposition

void anchorChain(const std::vector<int32_t>& idA, const std::vector<int32_t>& idB,
                 int a0, int a1, int b0, int b1, int nextId, Workspace& ws,
                 std::vector<std::pair<int, int>>& kept) {
  const int n = (int)idA.size(), m = (int)idB.size();
  const int nA = a1 - a0, nB = b1 - b0;
  const int32_t* midA = idA.data() + a0;
  const int32_t* midB = idB.data() + b0;
  std::vector<int32_t>& cntA = ws.cntA;
  std::vector<int32_t>& cntB = ws.cntB;
  cntA.assign(nextId, 0);
  cntB.assign(nextId, 0);
  for (int i = 0; i < nA; i++) cntA[midA[i]]++;
  for (int j = 0; j < nB; j++) cntB[midB[j]]++;
  std::vector<int32_t>& singleB = ws.singleB;
  singleB.assign(nextId, -1);
  for (int j = 0; j < nB; j++)
    if (cntB[midB[j]] == 1) singleB[midB[j]] = j;
  constexpr int K = 4;
  std::vector<int>& candI = ws.candI;
  std::vector<int>& candJ = ws.candJ;
  candI.clear();
  candJ.clear();
  candI.reserve(nA / 4);
  candJ.reserve(nA / 4);
  for (int i = 0; i < nA; i++) {
    int32_t id = midA[i];
    if (cntA[id] != 1) continue;
    int j = singleB[id];
    if (j < 0) continue;
    int gi = a0 + i, gj = b0 + j;
    int left = 0;
    for (int t = 1; t <= K && gi - t >= 0 && gj - t >= 0 &&
                    idA[gi - t] == idB[gj - t];
         t++)
      left++;
    if (left < K) continue;
    int right = 0;
    for (int t = 1; t <= K && gi + t < n && gj + t < m &&
                    idA[gi + t] == idB[gj + t];
         t++)
      right++;
    if (right < K) continue;
    candI.push_back(i);
    candJ.push_back(j);
  }
  const int kc = (int)candJ.size();
  std::vector<int>& suf = ws.suf;
  suf.assign(kc, 0);
  {
    std::vector<int32_t> bit((size_t)nB + 2, 0);
    auto bitQuery = [&](int rev) {
      int best = 0;
      for (int x = rev; x > 0; x -= x & -x)
        if (bit[x] > best) best = bit[x];
      return best;
    };
    auto bitUpdate = [&](int rev, int val) {
      for (int x = rev; x < (int)bit.size(); x += x & -x)
        if (val > bit[x]) bit[x] = val;
    };
    for (int i = kc - 1; i >= 0; i--) {
      int j = candJ[i];
      int rev = nB - j;
      int best = bitQuery(rev - 1);
      suf[i] = best + 1;
      bitUpdate(rev, best + 1);
    }
  }
  int longest = 0;
  for (int i = 0; i < kc; i++)
    if (suf[i] > longest) longest = suf[i];
  std::vector<std::pair<int, int>>& pairs = ws.pairs;
  pairs.clear();
  pairs.reserve(longest);
  {
    int lastJ = -1, rem = longest;
    for (int i = 0; i < kc && rem > 0; i++) {
      if (candJ[i] > lastJ && suf[i] == rem) {
        pairs.push_back({candI[i], candJ[i]});
        lastJ = candJ[i];
        rem--;
      }
    }
  }
  // Drop moved regions: the chain is cut into maximal runs of equal drift
  // (j - i), and a run whose drift differs from the run before or after it
  // by more than T is a region that moved. The exact search on the merged
  // gap decides a dropped region instead, so dropping can only cost time,
  // never correctness.
  constexpr int T = 3;
  std::vector<char>& keepPair = ws.keepPair;
  keepPair.assign(pairs.size(), 1);
  {
    size_t t = 0;
    while (t < pairs.size()) {
      size_t u = t;
      int d = pairs[t].second - pairs[t].first;
      while (u + 1 < pairs.size() &&
             pairs[u + 1].second - pairs[u + 1].first == d)
        u++;
      bool hasPrev = t > 0, hasNext = u + 1 < pairs.size();
      int dPrev = hasPrev ? pairs[t - 1].second - pairs[t - 1].first : 0;
      int dNext = hasNext ? pairs[u + 1].second - pairs[u + 1].first : 0;
      bool flag = false;
      if (hasPrev && hasNext)
        flag = std::abs(d - dPrev) > T || std::abs(d - dNext) > T;
      else if (hasPrev)
        flag = std::abs(d - dPrev) > T;
      else if (hasNext)
        flag = std::abs(d - dNext) > T;
      if (flag)
        for (size_t v = t; v <= u; v++) keepPair[v] = 0;
      t = u + 1;
    }
  }
  kept.clear();
  for (size_t v = 0; v < pairs.size(); v++)
    if (keepPair[v]) kept.push_back(pairs[v]);
}

// ------------------------------------------------------------- patch output

constexpr int CONTEXT = 3;

// The shared middle of a diff: interning, prefix/suffix, anchors, exact
// Myers on the gaps. Fills `runs` (keep/delete/insert runs over the
// lines) and the counts; the caller lays the patch out.
struct DiffPlan {
  int n = 0, m = 0;
  int deleted = 0, inserted = 0;
  std::vector<EditRun> runs;
};

void buildPlan(const uint8_t* oldT, const std::vector<Span>& sA,
               const uint8_t* newT, const std::vector<Span>& sB,
               Workspace& ws, DiffPlan& plan) {
  const int n = (int)sA.size(), m = (int)sB.size();
  std::vector<int32_t> idA, idB;
  internLines(oldT, sA, newT, sB, ws, idA, idB);
  int32_t nextId = 0;
  for (int32_t id : idA)
    if (id >= nextId) nextId = id + 1;
  for (int32_t id : idB)
    if (id >= nextId) nextId = id + 1;

  int prefix = 0;
  while (prefix < n && prefix < m && idA[prefix] == idB[prefix]) prefix++;
  int suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix &&
         idA[n - 1 - suffix] == idB[m - 1 - suffix])
    suffix++;
  const int a0 = prefix, a1 = n - suffix, b0 = prefix, b1 = m - suffix;
  const int nA = a1 - a0, nB = b1 - b0;
  const int32_t* midA = idA.data() + a0;
  const int32_t* midB = idB.data() + b0;

  std::vector<EditRun>& runs = ws.mainRuns;
  runs.clear();
  auto push = [&](int kind, int count) {
    if (count <= 0) return;
    if (!runs.empty() && runs.back().kind == kind) runs.back().count += count;
    else runs.push_back({kind, count});
  };
  if (prefix > 0) push(0, prefix);
  if (nA > 0 || nB > 0) {
    std::vector<std::pair<int, int>> chain;
    anchorChain(idA, idB, a0, a1, b0, b1, nextId, ws, chain);
    int ai = 0, bj = 0;
    auto gapRuns = [&](int ae, int be) {
      if (ae == ai && be == bj) return;
      int ga = ae - ai, gb = be - bj;
      if (ga == 0) {
        push(2, gb);
        return;
      }
      if (gb == 0) {
        push(1, ga);
        return;
      }
      if (ga == gb &&
          std::memcmp(midA + ai, midB + bj, (size_t)ga * 4) == 0) {
        push(0, ga);
        return;
      }
      myersRuns(midA + ai, ga, midB + bj, gb, ws, ws.gapBuf);
      for (auto& r : ws.gapBuf) push(r.kind, r.count);
    };
    for (auto& pr : chain) {
      gapRuns(pr.first, pr.second);
      push(0, 1);
      ai = pr.first + 1;
      bj = pr.second + 1;
    }
    gapRuns(nA, nB);
  }
  if (suffix > 0) push(0, suffix);

  int deleted = 0, inserted = 0;
  for (auto& r : runs) {
    if (r.kind == 1) deleted += r.count;
    else if (r.kind == 2) inserted += r.count;
  }
  plan.n = n;
  plan.m = m;
  plan.deleted = deleted;
  plan.inserted = inserted;
  plan.runs = runs;
}

// Gather the change runs, then merge neighbours at most 2*CONTEXT kept
// lines apart into hunks, kept flat (one array plus each hunk's start).
struct Change {
  int o, p, dels, ins;
};
struct Hunks {
  std::vector<Change> flat;
  std::vector<int> at;
};
Hunks planHunks(const DiffPlan& plan) {
  Hunks h;
  std::vector<Change> changes;
  int o = 0, p = 0;
  for (auto& r : plan.runs) {
    if (r.kind == 0) {
      o += r.count;
      p += r.count;
      continue;
    }
    Change* c = nullptr;
    if (!changes.empty()) {
      Change& last = changes.back();
      if (last.o + last.dels == o && last.p + last.ins == p) c = &last;
    }
    if (!c) {
      changes.push_back({o, p, 0, 0});
      c = &changes.back();
    }
    if (r.kind == 1) {
      c->dels += r.count;
      o += r.count;
    } else {
      c->ins += r.count;
      p += r.count;
    }
  }
  h.flat.reserve(changes.size());
  for (auto& c : changes) {
    if (!h.flat.empty()) {
      Change& prev = h.flat.back();
      if (c.o - (prev.o + prev.dels) <= 2 * CONTEXT) {
        h.flat.push_back(c);
        continue;
      }
    }
    h.at.push_back((int)h.flat.size());
    h.flat.push_back(c);
  }
  return h;
}

inline void emitNum(std::string& out, int v) {
  char buf[16];
  int len = 0;
  if (v == 0) {
    buf[len++] = '0';
  } else {
    char tmp[16];
    int tl = 0;
    while (v) {
      tmp[tl++] = (char)('0' + v % 10);
      v /= 10;
    }
    while (tl) buf[len++] = tmp[--tl];
  }
  out.append(buf, (size_t)len);
}

// Decoded-form emit: the reference's patch as one string (the caller
// JSON-escapes it into the answers file).
void emitPatchDecoded(std::string& out, const uint8_t* oldT,
                      const std::vector<Span>& sA, const uint8_t* newT,
                      const std::vector<Span>& sB, const DiffPlan& plan,
                      const Hunks& hunks) {
  const int n = plan.n;
  out.append("makefun-diff/1 old=");
  emitNum(out, plan.n);
  out.append(" new=");
  emitNum(out, plan.m);
  out.append(" hunks=");
  emitNum(out, (int)hunks.at.size());
  out.append(" deleted=");
  emitNum(out, plan.deleted);
  out.append(" inserted=");
  emitNum(out, plan.inserted);
  out.push_back('\n');
  auto emitLine = [&](char op, const uint8_t* line, size_t len) {
    out.push_back(op);
    out.append((const char*)line, len);
    if (len == 0 || line[len - 1] != (uint8_t)'\n') {
      out.push_back('\n');
      out.push_back('%');
      out.push_back('\n');
    }
  };
  for (size_t hi = 0; hi < hunks.at.size(); hi++) {
    int hs = hunks.at[hi];
    int he = (hi + 1 < hunks.at.size()) ? hunks.at[hi + 1]
                                        : (int)hunks.flat.size();
    const Change& first = hunks.flat[hs];
    const Change& last = hunks.flat[he - 1];
    int oldStart = std::max(0, first.o - CONTEXT);
    int newStart = first.p - (first.o - oldStart);
    int after = std::min(CONTEXT, n - (last.o + last.dels));
    int oldEnd = last.o + last.dels + after;
    int newEnd = last.p + last.ins + after;
    out.push_back('@');
    out.push_back(' ');
    emitNum(out, oldStart + 1);
    out.push_back(' ');
    emitNum(out, oldEnd - oldStart);
    out.push_back(' ');
    emitNum(out, newStart + 1);
    out.push_back(' ');
    emitNum(out, newEnd - newStart);
    out.push_back('\n');
    int at = oldStart;
    for (int ci = hs; ci < he; ci++) {
      const Change& c = hunks.flat[ci];
      for (; at < c.o; at++) {
        auto& sp = sA[at];
        emitLine('=', oldT + sp.s, (size_t)(sp.e - sp.s));
      }
      for (int i = 0; i < c.dels; i++) {
        auto& sp = sA[c.o + i];
        emitLine('-', oldT + sp.s, (size_t)(sp.e - sp.s));
      }
      for (int i = 0; i < c.ins; i++) {
        auto& sp = sB[c.p + i];
        emitLine('+', newT + sp.s, (size_t)(sp.e - sp.s));
      }
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) {
      auto& sp = sA[at];
      emitLine('=', oldT + sp.s, (size_t)(sp.e - sp.s));
    }
  }
}

// Escaped-form emit: the patch written straight into the answers file's
// JSON string. The line bytes are already the JSON escaping of the raw
// line (the input's own escaping), so they go in verbatim; only the
// patch's own newlines need the \n escape, and a bare line (no trailing
// newline escape) takes the \n%\n the reference writes.
void emitPatchEscaped(std::string& out, const uint8_t* oldT,
                      const std::vector<Span>& sA, const uint8_t* newT,
                      const std::vector<Span>& sB, const DiffPlan& plan,
                      const Hunks& hunks) {
  const int n = plan.n;
  out.append("makefun-diff/1 old=");
  emitNum(out, plan.n);
  out.append(" new=");
  emitNum(out, plan.m);
  out.append(" hunks=");
  emitNum(out, (int)hunks.at.size());
  out.append(" deleted=");
  emitNum(out, plan.deleted);
  out.append(" inserted=");
  emitNum(out, plan.inserted);
  out.append("\\n", 2);
  auto hasNl = [](const uint8_t* line, size_t len) {
    return len >= 2 && line[len - 2] == (uint8_t)'\\' &&
           line[len - 1] == (uint8_t)'n';
  };
  auto emitLine = [&](char op, const uint8_t* line, size_t len) {
    out.push_back(op);
    out.append((const char*)line, len);
    if (!hasNl(line, len)) out.append("\\n%\\n", 5);
  };
  for (size_t hi = 0; hi < hunks.at.size(); hi++) {
    int hs = hunks.at[hi];
    int he = (hi + 1 < hunks.at.size()) ? hunks.at[hi + 1]
                                        : (int)hunks.flat.size();
    const Change& first = hunks.flat[hs];
    const Change& last = hunks.flat[he - 1];
    int oldStart = std::max(0, first.o - CONTEXT);
    int newStart = first.p - (first.o - oldStart);
    int after = std::min(CONTEXT, n - (last.o + last.dels));
    int oldEnd = last.o + last.dels + after;
    int newEnd = last.p + last.ins + after;
    out.push_back('@');
    out.push_back(' ');
    emitNum(out, oldStart + 1);
    out.push_back(' ');
    emitNum(out, oldEnd - oldStart);
    out.push_back(' ');
    emitNum(out, newStart + 1);
    out.push_back(' ');
    emitNum(out, newEnd - newStart);
    out.append("\\n", 2);
    int at = oldStart;
    for (int ci = hs; ci < he; ci++) {
      const Change& c = hunks.flat[ci];
      for (; at < c.o; at++) {
        auto& sp = sA[at];
        emitLine('=', oldT + sp.s, (size_t)(sp.e - sp.s));
      }
      for (int i = 0; i < c.dels; i++) {
        auto& sp = sA[c.o + i];
        emitLine('-', oldT + sp.s, (size_t)(sp.e - sp.s));
      }
      for (int i = 0; i < c.ins; i++) {
        auto& sp = sB[c.p + i];
        emitLine('+', newT + sp.s, (size_t)(sp.e - sp.s));
      }
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) {
      auto& sp = sA[at];
      emitLine('=', oldT + sp.s, (size_t)(sp.e - sp.s));
    }
  }
}

// One case through the decoded path (per-case run()): the patch string.
std::string diffPatchDecoded(const uint8_t* oldT, size_t oldLen,
                             const uint8_t* newT, size_t newLen,
                             Workspace& ws) {
  std::vector<Span> sA = scanSpans(oldT, oldLen);
  std::vector<Span> sB = scanSpans(newT, newLen);
  DiffPlan plan;
  buildPlan(oldT, sA, newT, sB, ws, plan);
  Hunks hunks = planHunks(plan);
  std::string out;
  out.reserve(512 * 1024);
  emitPatchDecoded(out, oldT, sA, newT, sB, plan, hunks);
  return out;
}

// ------------------------------------------------------- whole-file JSON path
//
// The escaped fast path. A text in the file is one JSON string whose only
// escapes are \n and \r; its lines end after a \n escape. The scanner
// below records each text's content span and its line spans on the file's
// own bytes, and refuses the fast path (returning false) the moment it
// sees any other escape, a raw control byte, or a malformed shape, so
// the decoding reader answers those inputs instead.

struct EscText {
  const uint8_t* data = nullptr; // escaped content, in the file buffer
  size_t len = 0;
  std::vector<Span> spans; // line spans, offsets into data
};

// Scan one JSON string starting at *p (the opening quote). On success
// *p ends past the closing quote and `out` holds the content span and
// its line spans; on failure returns false (the caller falls back).
bool scanEscString(const uint8_t*& p, const uint8_t* end, EscText& out) {
  if (p >= end || *p != '"') return false;
  const uint8_t* cs = ++p; // content start
  out.data = cs;
  out.spans.clear();
  out.spans.reserve(32768);
  const uint8_t* lineStart = cs;
  auto closeLine = [&](const uint8_t* le) {
    out.spans.push_back({(int32_t)(lineStart - cs), (int32_t)(le - cs),
                         lineHash(lineStart, (size_t)(le - lineStart))});
    lineStart = le;
  };
  // One AVX2 pass: each 32-byte chunk is loaded once and every special
  // byte in it is handled in order from its mask, so a backslash-dense
  // text costs one load per chunk, not one per hit.
  while (p + 32 <= end) {
    __m256i v = _mm256_loadu_si256((const __m256i*)p);
    __m256i bs = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('\\'));
    __m256i qu = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('"'));
    __m256i x = _mm256_xor_si256(v, _mm256_set1_epi8((char)0x80));
    __m256i lo = _mm256_cmpgt_epi8(_mm256_set1_epi8((char)0xA0), x);
    uint32_t mask = (uint32_t)_mm256_movemask_epi8(
        _mm256_or_si256(_mm256_or_si256(bs, qu), lo));
    if (!mask) {
      p += 32;
      continue;
    }
    while (mask) {
      int bit = __builtin_ctz(mask);
      mask &= mask - 1;
      const uint8_t* q = p + bit;
      uint8_t c = *q;
      if (c == '"') {
        out.len = (size_t)(q - cs);
        if (lineStart < q) closeLine(q);
        p = q + 1;
        return true;
      }
      if (c == '\\') {
        if (q + 1 >= end) return false;
        uint8_t e = q[1];
        if (e == 'n') {
          closeLine(q + 2);
        } else if (e != 'r') {
          return false;
        }
        continue;
      }
      return false; // raw control byte
    }
    p += 32;
  }
  while (p < end) {
    uint8_t c = *p;
    if (c == '"') {
      out.len = (size_t)(p - cs);
      if (lineStart < p) closeLine(p);
      p++;
      return true;
    }
    if (c == '\\') {
      if (p + 1 >= end) return false;
      uint8_t e = p[1];
      if (e == 'n') {
        closeLine(p + 2);
        p += 2;
      } else if (e == 'r') {
        p += 2;
      } else {
        return false;
      }
      continue;
    }
    if (c < 0x20) return false;
    p++;
  }
  return false; // unterminated
}

struct EscCase {
  EscText oldT, newT;
};

// The small structural reader: walks the array of {id, input:{old,new}}
// and hands each case's two texts to the escaped scanner. Any shape it
// does not recognise, or any string the escaped scanner refuses, makes
// it return false and the decoding reader takes over.
struct EscReader {
  const uint8_t* p;
  const uint8_t* end;
  std::vector<EscCase> cases;

  explicit EscReader(const uint8_t* buf, size_t len) : p(buf), end(buf + len) {}

  void skipWs() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r'))
      p++;
  }
  bool eat(char c) {
    skipWs();
    if (p < end && *p == (uint8_t)c) {
      p++;
      return true;
    }
    return false;
  }
  bool peek(char c) {
    skipWs();
    return p < end && *p == (uint8_t)c;
  }
  void need(char c) {
    if (!eat(c)) throw std::runtime_error("diff: unexpected JSON");
  }

  // A short key string: decoded into `key` (keys hold no escapes here).
  void parseKey(std::string& key) {
    skipWs();
    if (p >= end || *p != '"')
      throw std::runtime_error("diff: expected a key");
    p++;
    key.clear();
    while (p < end) {
      uint8_t c = *p++;
      if (c == '"') return;
      if (c == '\\') {
        if (p >= end) break;
        uint8_t e = *p++;
        if (e == 'u') {
          if (end - p < 4)
            throw std::runtime_error("diff: short unicode escape");
          p += 4;
          key.push_back('?');
        } else {
          key.push_back((char)e);
        }
        continue;
      }
      if (c < 0x20) throw std::runtime_error("diff: control byte in key");
      key.push_back((char)c);
    }
    throw std::runtime_error("diff: unterminated key");
  }

  // Skip one JSON value of any shape.
  void skipValue() {
    skipWs();
    if (p >= end) throw std::runtime_error("diff: value missing");
    uint8_t c = *p;
    if (c == '"') {
      EscText tmp;
      if (!scanEscString(p, end, tmp))
        throw std::runtime_error("diff: cannot skip string");
      return;
    }
    if (c == '{') {
      p++;
      if (peek('}')) {
        p++;
        return;
      }
      for (;;) {
        std::string k;
        parseKey(k);
        need(':');
        skipValue();
        if (eat(',')) continue;
        need('}');
        return;
      }
    }
    if (c == '[') {
      p++;
      if (peek(']')) {
        p++;
        return;
      }
      for (;;) {
        skipValue();
        if (eat(',')) continue;
        need(']');
        return;
      }
    }
    if (c == 't') {
      if (end - p < 4 || std::memcmp(p, "true", 4) != 0)
        throw std::runtime_error("diff: bad literal");
      p += 4;
      return;
    }
    if (c == 'f') {
      if (end - p < 5 || std::memcmp(p, "false", 5) != 0)
        throw std::runtime_error("diff: bad literal");
      p += 5;
      return;
    }
    if (c == 'n') {
      if (end - p < 4 || std::memcmp(p, "null", 4) != 0)
        throw std::runtime_error("diff: bad literal");
      p += 4;
      return;
    }
    if (c == '-') p++;
    while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' ||
                       *p == 'E' || *p == '+' || *p == '-'))
      p++;
  }

  bool parseInputObject(EscCase& cs) {
    need('{');
    if (peek('}')) {
      p++;
      return false;
    }
    bool gotOld = false, gotNew = false;
    for (;;) {
      std::string key;
      parseKey(key);
      need(':');
      if (key == "old") {
        skipWs();
        if (!scanEscString(p, end, cs.oldT)) return false;
        gotOld = true;
      } else if (key == "new") {
        skipWs();
        if (!scanEscString(p, end, cs.newT)) return false;
        gotNew = true;
      } else {
        skipValue();
      }
      if (eat(',')) continue;
      need('}');
      break;
    }
    return gotOld && gotNew;
  }

  bool parseCase() {
    EscCase cs;
    need('{');
    if (peek('}')) {
      p++;
      return false;
    }
    bool gotInput = false;
    for (;;) {
      std::string key;
      parseKey(key);
      need(':');
      if (key == "input") {
        if (!parseInputObject(cs)) return false;
        gotInput = true;
      } else {
        skipValue();
      }
      if (eat(',')) continue;
      need('}');
      break;
    }
    if (!gotInput) return false;
    cases.push_back(std::move(cs));
    return true;
  }

  bool parseAll() {
    try {
      need('[');
      if (peek(']')) {
        p++;
      } else {
        for (;;) {
          if (!parseCase()) return false;
          if (eat(',')) continue;
          need(']');
          break;
        }
      }
      skipWs();
      if (p != end) return false;
      return !cases.empty();
    } catch (const std::exception&) {
      return false;
    }
  }
};

// ------------------------------------------------------- decoding fallback
//
// v4's reader: decodes the two texts of every case into one arena and
// records their line spans as they close. Any surprise makes it fail,
// and the JavaScript side then falls back to the ordinary JSON.parse
// path, which is always correct.

struct SpanSink {
  std::string* arena = nullptr;
  size_t textStart = 0;
  size_t lineStart = 0;
  std::vector<Span> spans;
  void begin(std::string* a) {
    arena = a;
    textStart = a->size();
    lineStart = textStart;
    spans.clear();
  }
  void putRaw(const uint8_t* p, size_t n) { arena->append((const char*)p, n); }
  void putByte(uint8_t c) { arena->push_back((char)c); }
  void endLine() {
    size_t s = lineStart - textStart;
    size_t e = arena->size() - textStart;
    spans.push_back({(int32_t)s, (int32_t)e,
                     lineHash((const uint8_t*)arena->data() + lineStart,
                              e - s)});
    lineStart = arena->size();
  }
  void finish() {
    if (arena->size() > lineStart) endLine();
  }
};

struct JsonReader {
  const uint8_t* p;
  const uint8_t* end;
  std::string arena;
  bool bad = false;

  explicit JsonReader(const uint8_t* buf, size_t len) : p(buf), end(buf + len) {
    arena.reserve(len);
  }

  void skipWs() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
  }
  bool eat(char c) {
    skipWs();
    if (p < end && *p == (uint8_t)c) {
      p++;
      return true;
    }
    return false;
  }
  bool peek(char c) {
    skipWs();
    return p < end && *p == (uint8_t)c;
  }
  void need(char c) {
    if (!eat(c)) throw std::runtime_error("diff: unexpected JSON");
  }

  int hex4() {
    if (end - p < 4) throw std::runtime_error("diff: short unicode escape");
    int v = 0;
    for (int i = 0; i < 4; i++) {
      uint8_t c = *p++;
      v <<= 4;
      if (c >= '0' && c <= '9') v |= c - '0';
      else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
      else throw std::runtime_error("diff: bad hex in unicode escape");
    }
    return v;
  }
  void putUtf8(int cp) {
    if (cp < 0x80) {
      arena.push_back((char)cp);
    } else if (cp < 0x800) {
      arena.push_back((char)(0xC0 | (cp >> 6)));
      arena.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      arena.push_back((char)(0xE0 | (cp >> 12)));
      arena.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
      arena.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
      arena.push_back((char)(0xF0 | (cp >> 18)));
      arena.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
      arena.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
      arena.push_back((char)(0x80 | (cp & 0x3F)));
    }
  }
  std::pair<size_t, size_t> parseString(std::string* keyOut,
                                        SpanSink* sink = nullptr) {
    need('"');
    size_t start = keyOut ? keyOut->size() : arena.size();
    if (sink) sink->begin(&arena);
    auto putByte = [&](uint8_t b) {
      if (sink) sink->putByte(b);
      else if (keyOut) keyOut->push_back((char)b);
      else arena.push_back((char)b);
    };
    auto putUtf8Here = [&](int cp) {
      if (keyOut) {
        if (cp < 0x80) keyOut->push_back((char)cp);
        return;
      }
      putUtf8(cp);
      if (sink && cp == 0x0A) sink->endLine();
    };
    while (p < end) {
      const uint8_t* chunkStart = p;
      const uint8_t* stop = p;
      bool hit = false;
      while (end - stop >= 16) {
        int mask = specialMask(stop);
        if (mask) {
          stop += __builtin_ctz((unsigned)mask);
          hit = true;
          break;
        }
        stop += 16;
      }
      if (!hit) {
        while (stop < end && *stop != '\\' && *stop != '"' && *stop >= 0x20)
          stop++;
      }
      if (stop > chunkStart) {
        size_t n = (size_t)(stop - chunkStart);
        if (sink) sink->putRaw(chunkStart, n);
        else if (keyOut) keyOut->append((const char*)chunkStart, n);
        else arena.append((const char*)chunkStart, n);
      }
      p = stop;
      if (p >= end) break;
      uint8_t c = *p;
      if (c == '"') {
        p++;
        if (sink) sink->finish();
        size_t len = (keyOut ? keyOut->size() : arena.size()) - start;
        return {start, len};
      }
      if (c < 0x20) throw std::runtime_error("diff: control byte in string");
      if (c >= 0x80) {
        putByte(c);
        p++;
        continue;
      }
      p++;
      if (p >= end) break;
      uint8_t e = *p++;
      switch (e) {
        case '"': putByte('"'); break;
        case '\\': putByte('\\'); break;
        case '/': putByte('/'); break;
        case 'b': putByte('\b'); break;
        case 'f': putByte('\f'); break;
        case 'n':
          putByte('\n');
          if (sink) sink->endLine();
          break;
        case 'r': putByte('\r'); break;
        case 't': putByte('\t'); break;
        case 'u': {
          int cp = hex4();
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
              const uint8_t* save = p;
              p += 2;
              int lo = hex4();
              if (lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
              } else {
                p = save;
                bad = true;
                return {start, 0};
              }
            } else {
              bad = true;
              return {start, 0};
            }
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            bad = true;
            return {start, 0};
          }
          putUtf8Here(cp);
          break;
        }
        default: throw std::runtime_error("diff: bad escape in string");
      }
    }
    throw std::runtime_error("diff: unterminated string");
  }

  void skipString() {
    need('"');
    while (p < end) {
      uint8_t c = *p++;
      if (c == '"') return;
      if (c == '\\') {
        if (p >= end) break;
        p++;
        continue;
      }
      if (c < 0x20) throw std::runtime_error("diff: control byte in string");
    }
    throw std::runtime_error("diff: unterminated string");
  }
  void skipValue() {
    skipWs();
    if (p >= end) throw std::runtime_error("diff: value missing");
    uint8_t c = *p;
    if (c == '"') {
      skipString();
      return;
    }
    if (c == '{') {
      p++;
      if (peek('}')) {
        p++;
        return;
      }
      for (;;) {
        std::string k;
        parseString(&k);
        need(':');
        skipValue();
        if (eat(',')) continue;
        need('}');
        return;
      }
    }
    if (c == '[') {
      p++;
      if (peek(']')) {
        p++;
        return;
      }
      for (;;) {
        skipValue();
        if (eat(',')) continue;
        need(']');
        return;
      }
    }
    if (c == 't') {
      if (end - p < 4 || std::memcmp(p, "true", 4) != 0)
        throw std::runtime_error("diff: bad literal");
      p += 4;
      return;
    }
    if (c == 'f') {
      if (end - p < 5 || std::memcmp(p, "false", 5) != 0)
        throw std::runtime_error("diff: bad literal");
      p += 5;
      return;
    }
    if (c == 'n') {
      if (end - p < 4 || std::memcmp(p, "null", 4) != 0)
        throw std::runtime_error("diff: bad literal");
      p += 4;
      return;
    }
    if (c == '-') p++;
    while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' ||
                       *p == 'E' || *p == '+' || *p == '-'))
      p++;
  }

  struct CaseSlices {
    size_t oldOff, oldLen, newOff, newLen;
    std::vector<Span> spansA, spansB;
  };
  std::vector<CaseSlices> cases;

  void parseInputObject(CaseSlices& cs) {
    need('{');
    if (peek('}')) {
      p++;
      throw std::runtime_error("diff: input without old/new");
    }
    bool gotOld = false, gotNew = false;
    SpanSink sinkA, sinkB;
    for (;;) {
      std::string key;
      parseString(&key);
      need(':');
      if (key == "old") {
        auto s = parseString(nullptr, &sinkA);
        cs.oldOff = s.first;
        cs.oldLen = s.second;
        cs.spansA = std::move(sinkA.spans);
        gotOld = true;
      } else if (key == "new") {
        auto s = parseString(nullptr, &sinkB);
        cs.newOff = s.first;
        cs.newLen = s.second;
        cs.spansB = std::move(sinkB.spans);
        gotNew = true;
      } else {
        skipValue();
      }
      if (eat(',')) continue;
      need('}');
      break;
    }
    if (!gotOld || !gotNew)
      throw std::runtime_error("diff: input without old/new");
  }
  void parseCase() {
    CaseSlices cs{0, 0, 0, 0};
    need('{');
    if (peek('}')) {
      p++;
      throw std::runtime_error("diff: case without input");
    }
    bool gotInput = false;
    for (;;) {
      std::string key;
      parseString(&key);
      need(':');
      if (key == "input") {
        parseInputObject(cs);
        gotInput = true;
      } else {
        skipValue();
      }
      if (eat(',')) continue;
      need('}');
      break;
    }
    if (!gotInput) throw std::runtime_error("diff: case without input");
    cases.push_back(cs);
  }
  void parseAll() {
    need('[');
    if (peek(']')) {
      p++;
    } else {
      for (;;) {
        parseCase();
        if (eat(',')) continue;
        need(']');
        break;
      }
    }
    skipWs();
    if (p != end) throw std::runtime_error("diff: trailing bytes");
    if (bad) throw std::runtime_error("diff: lone surrogate in input");
  }
};

// Escape one patch into the answers file exactly as JSON.stringify
// would: '"' and '\' escaped, the usual control escapes, other control
// bytes as \u00xx, every other byte raw.
void appendJsonString(std::string& out, const std::string& s) {
  static const char* hex = "0123456789abcdef";
  out.push_back('"');
  size_t i = 0;
  const size_t n = s.size();
  const uint8_t* p = (const uint8_t*)s.data();
  auto escapeOne = [&](unsigned char c) {
    switch (c) {
      case '"': out.append("\\\"", 2); break;
      case '\\': out.append("\\\\", 2); break;
      case '\n': out.append("\\n", 2); break;
      case '\r': out.append("\\r", 2); break;
      case '\t': out.append("\\t", 2); break;
      case '\b': out.append("\\b", 2); break;
      case '\f': out.append("\\f", 2); break;
      default:
        out.append("\\u00", 4);
        out.push_back(hex[c >> 4]);
        out.push_back(hex[c & 0xF]);
    }
  };
  while (i + 16 <= n) {
    if (specialMask(p + i) == 0) {
      out.append((const char*)p + i, 16);
      i += 16;
      continue;
    }
    for (int k = 0; k < 16; k++, i++) {
      unsigned char c = p[i];
      if (c == '"' || c == '\\' || c < 0x20) escapeOne(c);
      else out.push_back((char)c);
    }
  }
  for (; i < n; i++) {
    unsigned char c = p[i];
    if (c == '"' || c == '\\' || c < 0x20) escapeOne(c);
    else out.push_back((char)c);
  }
  out.push_back('"');
}

// One call for the whole file: escaped fast path when the input allows
// it, the decoding reader otherwise. Returns the answers file's bytes.
std::string runFileBytes(const uint8_t* buf, size_t len) {
  Workspace ws;
  std::string out;
  out.reserve(2 * 1024 * 1024);
  out.push_back('[');
  EscReader esc(buf, len);
  if (esc.parseAll()) {
    for (size_t i = 0; i < esc.cases.size(); i++) {
      auto& c = esc.cases[i];
      DiffPlan plan;
      buildPlan(c.oldT.data, c.oldT.spans, c.newT.data, c.newT.spans, ws,
                plan);
      Hunks hunks = planHunks(plan);
      if (i) out.push_back(',');
      out.push_back('"');
      emitPatchEscaped(out, c.oldT.data, c.oldT.spans, c.newT.data,
                       c.newT.spans, plan, hunks);
      out.push_back('"');
    }
    out.push_back(']');
    return out;
  }
  JsonReader reader(buf, len);
  reader.parseAll();
  for (size_t i = 0; i < reader.cases.size(); i++) {
    auto& cs = reader.cases[i];
    const uint8_t* arena = (const uint8_t*)reader.arena.data();
    DiffPlan plan;
    buildPlan(arena + cs.oldOff, cs.spansA, arena + cs.newOff, cs.spansB,
              ws, plan);
    Hunks hunks = planHunks(plan);
    std::string patch;
    patch.reserve(512 * 1024);
    emitPatchDecoded(patch, arena + cs.oldOff, cs.spansA, arena + cs.newOff,
                     cs.spansB, plan, hunks);
    if (i) out.push_back(',');
    appendJsonString(out, patch);
  }
  out.push_back(']');
  return out;
}

// ------------------------------------------------------------ file helpers

// Read a whole file with mmap when possible, else with read(). Returns a
// malloc'd buffer the caller owns (or nullptr on failure).
uint8_t* readWholeFile(const char* path, size_t& lenOut) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) return nullptr;
  // Size via lseek, not fstat: fstat is versioned GLIBC_2.33 on this
  // toolchain, and the grader's older libc may not have it; lseek is
  // GLIBC_2.2.5. (A regular file is the only input the harness gives.)
  off_t end = lseek(fd, 0, SEEK_END);
  if (end < 0) {
    close(fd);
    return nullptr;
  }
  if (lseek(fd, 0, SEEK_SET) < 0) {
    close(fd);
    return nullptr;
  }
  size_t len = (size_t)end;
  uint8_t* map = nullptr;
  if (len > 0) {
    void* m = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m != MAP_FAILED) {
      map = (uint8_t*)m;
      // The mapping stays alive for the caller; it is released with
      // munmap by releaseFile below.
      lenOut = len;
      close(fd);
      // Stash the mapping in a thread-local-free way: the caller keeps
      // the pointer and length; munmap needs both, so we return the
      // pointer and remember the length in lenOut.
      return map;
    }
  }
  uint8_t* buf = (uint8_t*)std::malloc(len == 0 ? 1 : len);
  if (!buf) {
    close(fd);
    return nullptr;
  }
  size_t got = 0;
  while (got < len) {
    ssize_t r = read(fd, buf + got, len - got);
    if (r < 0) {
      if (errno == EINTR) continue;
      std::free(buf);
      close(fd);
      return nullptr;
    }
    if (r == 0) break;
    got += (size_t)r;
  }
  close(fd);
  lenOut = got;
  return buf;
}

#ifndef PROF_MAIN
// ------------------------------------------------------------------- N-API

void throwJs(napi_env env, const char* msg) {
  napi_throw_error(env, nullptr, msg);
}

// runFile(inPath, outPath): read the cases file, answer it, write the
// answers file, and leave the process at once. Any failure throws, and
// the JavaScript driver answers the same cases the plain way instead.
napi_value RunFile(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value argv[2];
  if (napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr) != napi_ok ||
      argc < 2) {
    throwJs(env, "runFile(inPath, outPath)");
    return nullptr;
  }
  char inPath[4096], outPath[4096];
  size_t inLen = 0, outLen = 0;
  if (napi_get_value_string_utf8(env, argv[0], inPath, sizeof(inPath),
                                 &inLen) != napi_ok ||
      napi_get_value_string_utf8(env, argv[1], outPath, sizeof(outPath),
                                 &outLen) != napi_ok) {
    throwJs(env, "runFile: bad paths");
    return nullptr;
  }
  size_t len = 0;
  uint8_t* data = readWholeFile(inPath, len);
  if (!data) {
    throwJs(env, "runFile: cannot read the cases file");
    return nullptr;
  }
  std::string out;
  try {
    out = runFileBytes(data, len);
  } catch (const std::exception& e) {
    throwJs(env, e.what());
    return nullptr;
  }
  int fd = open(outPath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    throwJs(env, "runFile: cannot write the answers file");
    return nullptr;
  }
  size_t wrote = 0;
  bool ok = true;
  while (wrote < out.size()) {
    ssize_t w = write(fd, out.data() + wrote, out.size() - wrote);
    if (w < 0) {
      if (errno == EINTR) continue;
      ok = false;
      break;
    }
    wrote += (size_t)w;
  }
  close(fd);
  if (!ok) {
    throwJs(env, "runFile: short write of the answers file");
    return nullptr;
  }
  // The answer is on disk; leave at once instead of paying for Node's
  // shutdown (isolate teardown, GC, loop drain).
  _exit(0);
}

// run(old, new) -> string: one case through the native solver. The
// inputs arrive as UTF-8; a U+FFFD in the converted bytes means the
// source held a lone surrogate (or a real U+FFFD), which the byte path
// cannot tell apart, so that case is refused and the JavaScript
// fallback answers it instead.
napi_value Run(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value argv[2];
  if (napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr) != napi_ok ||
      argc < 2) {
    throwJs(env, "run(old, new): two strings");
    return nullptr;
  }
  size_t lenA = 0, lenB = 0;
  napi_get_value_string_utf8(env, argv[0], nullptr, 0, &lenA);
  napi_get_value_string_utf8(env, argv[1], nullptr, 0, &lenB);
  std::string a(lenA, '\0'), b(lenB, '\0');
  napi_get_value_string_utf8(env, argv[0], a.data(), lenA + 1, nullptr);
  napi_get_value_string_utf8(env, argv[1], b.data(), lenB + 1, nullptr);
  bool hasReplacement = false;
  for (size_t i = 0; i + 2 < a.size(); i++) {
    if ((uint8_t)a[i] == 0xEF && (uint8_t)a[i + 1] == 0xBF &&
        (uint8_t)a[i + 2] == 0xBD) {
      hasReplacement = true;
      break;
    }
  }
  if (!hasReplacement) {
    for (size_t i = 0; i + 2 < b.size(); i++) {
      if ((uint8_t)b[i] == 0xEF && (uint8_t)b[i + 1] == 0xBF &&
          (uint8_t)b[i + 2] == 0xBD) {
        hasReplacement = true;
        break;
      }
    }
  }
  if (hasReplacement) {
    throwJs(env, "run: lone surrogate in input");
    return nullptr;
  }
  std::string res;
  try {
    Workspace ws;
    res = diffPatchDecoded((const uint8_t*)a.data(), a.size(),
                           (const uint8_t*)b.data(), b.size(), ws);
  } catch (const std::exception& e) {
    throwJs(env, e.what());
    return nullptr;
  }
  napi_value out;
  if (napi_create_string_utf8(env, res.data(), res.size(), &out) != napi_ok) {
    throwJs(env, "run: cannot build output");
    return nullptr;
  }
  return out;
}

// The engine is compiled for AVX2 (-march=x86-64-v3), and the compiler
// may also auto-vectorise other loops with AVX2 instructions. If this CPU
// had no AVX2, the first such instruction would kill the process with
// SIGILL — an uncatchable crash, not a JavaScript exception — so the JS
// fallback would never run. Refuse to load instead: require() then fails,
// the driver falls back to the pure-JS solver, and the entry still answers
// every case. This check itself uses only CPUID/XGETBV, no AVX2, and it
// runs before any engine code.
static bool cpuHasAVX2() {
  unsigned int eax, ebx, ecx, edx;
  if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
  if ((ecx & (1u << 27)) == 0) return false;  // OSXSAVE
  unsigned int xlo, xhi;
  __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
  if ((xlo & 0x6u) != 0x6u) return false;     // XMM + YMM state enabled
  if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
  return (ebx & (1u << 5)) != 0;              // AVX2
}

napi_value Init(napi_env env, napi_value exports) {
  if (!cpuHasAVX2()) {
    napi_throw_error(env, nullptr,
                     "diff-native: this CPU has no AVX2; use the JS solver");
    return nullptr;
  }
  napi_value fn;
  napi_create_function(env, "run", NAPI_AUTO_LENGTH, Run, nullptr, &fn);
  napi_set_named_property(env, exports, "run", fn);
  napi_create_function(env, "runFile", NAPI_AUTO_LENGTH, RunFile, nullptr,
                       &fn);
  napi_set_named_property(env, exports, "runFile", fn);
  return exports;
}
#endif // PROF_MAIN

} // namespace

#ifndef PROF_MAIN
NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)
#endif

#ifdef PROF_MAIN
#include <chrono>
#include <cstdio>
#include <fstream>
int main(int argc, char** argv) {
  std::ifstream f(argv[1], std::ios::binary | std::ios::ate);
  size_t len = (size_t)f.tellg();
  f.seekg(0);
  std::string buf(len, '\0');
  f.read(buf.data(), len);
  clock_t t0 = std::clock();
  std::string out;
  for (int r = 0; r < 5; r++) {
    out = runFileBytes((const uint8_t*)buf.data(), buf.size());
  }
  if (argc > 2) {
    std::ofstream o(argv[2], std::ios::binary);
    o.write(out.data(), out.size());
  }
  clock_t t1 = std::clock();
  double ms = 1000.0 * (double)(t1 - t0) / CLOCKS_PER_SEC;
  std::fprintf(stderr, "out bytes=%zu runFileBytes x5 CPU total=%.2fms avg=%.2fms\n", out.size(), ms, ms / 5);
  return 0;
}
#endif
