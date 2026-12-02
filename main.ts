// Nonogram solver — in-window entry, written 2 Dec 2026 after the 19:00 WIB opening.
// Design: exact line solving (forward/backward DP) to a fixed point; one full
// single-cell probe at the root for small/medium puzzles; DFS that branches
// on the line with the fewest unknowns (enumerating its placements when there
// are few, otherwise the most balanced cell by placement marginals). Big
// puzzles use placement probing instead. Deterministic: no clock, no
// randomness; search is bounded by a line-solve work budget, never by time.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0; // unknown
const F = 1; // filled
const E = 2; // empty
const CAP = 1e12; // placement-count cap; only zero vs non-zero matters past it
const TOTAL_BUDGET = 420000; // line solves over the whole set
const MED_EACH = 150000; // line solves per small/medium puzzle
const BIG_EACH = 50000; // line solves per big puzzle (max side > 50)
const MAXP = 64; // enumerate a line's placements only up to this many

const B = { n: 0 }; // work spent across the whole set

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}

function cluesOfLine(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === F) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verifyGrid(p, g) {
  const { W, H, rows, cols } = p;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(cluesOfLine(g.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(g[y * W + x]);
    if (!same(cluesOfLine(col), cols[x])) return false;
  }
  return true;
}

class Solver {
  constructor(p) {
    this.p = p;
    this.W = p.W;
    this.H = p.H;
    let maxK = 0;
    for (const c of [...p.rows, ...p.cols]) maxK = Math.max(maxK, c.length);
    const maxL = Math.max(this.W, this.H);
    // Reused scratch buffers for the line DP and the counting DP.
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.eb = new Int32Array(maxL + 1);
    this.fb = new Int32Array(maxL + 1);
    this.out = new Int8Array(maxL);
    this.mark = new Int32Array(maxL + 1);
    this.canE = new Uint8Array(maxL);
    this.gap = new Float64Array((maxK + 1) * (maxL + 1));
    this.suf = new Float64Array((maxK + 1) * (maxL + 1));
    this.fillC = new Float64Array(maxL);
    this.big = Math.max(this.W, this.H) > 50;
    this.cap = this.big ? BIG_EACH : MED_EACH;
    this.used = 0;
  }

  over() {
    return B.n > TOTAL_BUDGET || this.used > this.cap;
  }

  // Exact line solve: writes the forced cells into this.out.
  // Returns false on contradiction.
  lineSolve(line, clue) {
    const L = line.length, k = clue.length;
    const W1 = L + 1, W2 = L + 2;
    const { fwd, bwd, eb, fb, out, mark, canE } = this;
    fwd.fill(0, 0, (k + 1) * W1);
    bwd.fill(0, 0, (k + 1) * W2);
    eb[0] = 0; fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (line[i] === E ? 1 : 0);
      fb[i + 1] = fb[i] + (line[i] === F ? 1 : 0);
    }
    const hasE = (a, b) => eb[b] - eb[a] > 0;
    const hasF = (a, b) => fb[b] - fb[a] > 0;
    // fwd[j][i]: first j blocks fit inside line[0..i).
    for (let i = 0; i <= L; i++) fwd[i] = hasF(0, i) ? 0 : 1;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const row = j * W1, prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[row + i - 1] === 1 && line[i - 1] !== F;
        const s = i - len;
        if (!ok && s >= 0 && !hasE(s, i)) {
          ok = j === 1 ? fwd[s] === 1 : (s >= 1 && line[s - 1] !== F && fwd[prev + s - 1] === 1);
        }
        fwd[row + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    // bwd[j][i]: blocks j..k-1 fit inside line[i..L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = hasF(i, L) ? 0 : 1;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const row = j * W2, next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== F && bwd[row + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && !hasE(i, e)) {
          ok = j === k - 1 ? bwd[k * W2 + e] === 1 : (e < L && line[e] !== F && bwd[next + e + 1] === 1);
        }
        bwd[row + i] = ok ? 1 : 0;
      }
    }
    // canE[c]: cell c may be empty in some placement.
    canE.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (line[c] === F) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
      }
    }
    // mark: cells covered by a block in every placement.
    mark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (hasE(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : (s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1] === 1);
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : (e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1);
        if (!right) continue;
        mark[s]++; mark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += mark[c];
      const filled = run > 0;
      const empty = canE[c] === 1;
      if (!filled && !empty) return false;
      out[c] = filled && empty ? U : filled ? F : E;
    }
    return true;
  }

  // Counting DP: {total, fill} — placement count (capped) and per-cell
  // filled counts. Costs about as much as a line solve, so it ticks the
  // same work budget.
  countPlacements(line, clue) {
    B.n++;
    this.used++;
    const L = line.length, k = clue.length, W = L + 1;
    const { gap, suf, fillC } = this;
    gap.fill(0, 0, (k + 1) * W);
    gap[0] = 1;
    for (let j = 0; j <= k; j++) {
      const row = j * W;
      for (let i = 0; i <= L; i++) {
        const g = gap[row + i];
        if (g === 0) continue;
        if (i < L && line[i] !== F) gap[row + i + 1] = Math.min(CAP, gap[row + i + 1] + g);
        if (j < k) {
          const len = clue[j], e = i + len;
          if (e <= L) {
            let ok = true;
            for (let c = i; c < e; c++) if (line[c] === E) { ok = false; break; }
            if (ok) {
              if (e === L) gap[(j + 1) * W + L] = Math.min(CAP, gap[(j + 1) * W + L] + g);
              else if (line[e] !== F) gap[(j + 1) * W + e + 1] = Math.min(CAP, gap[(j + 1) * W + e + 1] + g);
            }
          }
        }
      }
    }
    const total = gap[k * W + L];
    if (total === 0) return { total: 0, fill: null };
    suf.fill(0, 0, (k + 1) * W);
    let clear = 1;
    for (let i = L; i >= 0; i--) {
      if (i < L && line[i] === F) clear = 0;
      suf[k * W + i] = clear;
    }
    for (let j = k - 1; j >= 0; j--) {
      const row = j * W, next = (j + 1) * W, len = clue[j];
      for (let i = L; i >= 0; i--) {
        let v = 0;
        if (i < L && line[i] !== F) v = suf[row + i + 1];
        const e = i + len;
        if (e <= L) {
          let ok = true;
          for (let c = i; c < e; c++) if (line[c] === E) { ok = false; break; }
          if (ok) {
            if (e === L) v = Math.min(CAP, v + suf[next + L]);
            else if (line[e] !== F) v = Math.min(CAP, v + suf[next + e + 1]);
          }
        }
        suf[row + i] = v;
      }
    }
    fillC.fill(0, 0, L);
    for (let j = 0; j < k; j++) {
      const len = clue[j], grow = j * W, nrow = (j + 1) * W;
      for (let s = 0; s + len <= L; s++) {
        let ok = true;
        for (let c = s; c < s + len; c++) if (line[c] === E) { ok = false; break; }
        if (!ok) continue;
        const g = gap[grow + s];
        if (g === 0) continue;
        const e = s + len;
        const after = e === L ? suf[nrow + L] : (line[e] !== F ? suf[nrow + e + 1] : 0);
        if (after === 0) continue;
        const add = Math.min(CAP, g * after);
        for (let c = s; c < e; c++) fillC[c] = Math.min(CAP, fillC[c] + add);
      }
    }
    return { total, fill: fillC };
  }

  // Line solving to a fixed point on g, from the dirty lines given.
  propagate(g, rD, cD) {
    const { W, H, p } = this;
    const rB = new Int8Array(W);
    const cB = new Int8Array(H);
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rD[y]) continue;
        rD[y] = 0;
        for (let x = 0; x < W; x++) rB[x] = g[y * W + x];
        if (++B.n > TOTAL_BUDGET || ++this.used > this.cap) return 'over';
        if (!this.lineSolve(rB, p.rows[y])) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.out[x] !== rB[x]) { g[y * W + x] = this.out[x]; cD[x] = 1; more = true; }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!cD[x]) continue;
        cD[x] = 0;
        for (let y = 0; y < H; y++) cB[y] = g[y * W + x];
        if (++B.n > TOTAL_BUDGET || ++this.used > this.cap) return 'over';
        if (!this.lineSolve(cB, p.cols[x])) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.out[y] !== cB[y]) { g[y * W + x] = this.out[y]; rD[y] = 1; more = true; }
        }
      }
    }
    for (let i = 0; i < g.length; i++) if (g[i] === U) return 'stuck';
    return verifyGrid(p, g) ? 'solved' : 'contradiction';
  }

  // Line solving with one cell set, on a copy: the copy and its status.
  trial(g, cell, v) {
    const { W, H } = this;
    const g2 = g.slice();
    g2[cell] = v;
    const rD = new Uint8Array(H); rD[(cell / W) | 0] = 1;
    const cD = new Uint8Array(W); cD[cell % W] = 1;
    return { g: g2, st: this.propagate(g2, rD, cD) };
  }

  // Full single-cell probing on g (changed in place): each unknown cell
  // tried both ways; a value that contradicts is ruled out, the cells both
  // trials agree on are set, until a full pass moves nothing. Runs ONCE,
  // at the root — never inside dfs, where it would burn the budget.
  probe(g) {
    const { W, H } = this;
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < g.length; cell++) {
        if (g[cell] !== U) continue;
        if (this.over()) return 'over';
        const a = this.trial(g, cell, F);
        if (a.st === 'solved') { g.set(a.g); return 'solved'; }
        if (a.st === 'over') return 'over';
        const b = this.trial(g, cell, E);
        if (b.st === 'solved') { g.set(b.g); return 'solved'; }
        if (b.st === 'over') return 'over';
        if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.st === 'contradiction') { g.set(b.g); changed = true; }
        else if (b.st === 'contradiction') { g.set(a.g); changed = true; }
        else {
          const set = [];
          for (let i = 0; i < g.length; i++) {
            if (g[i] === U && a.g[i] !== U && a.g[i] === b.g[i]) { g[i] = a.g[i]; set.push(i); changed = true; }
          }
          if (changed) {
            const rD = new Uint8Array(H), cD = new Uint8Array(W);
            for (const i of set) { rD[(i / W) | 0] = 1; cD[i % W] = 1; }
            const s = this.propagate(g, rD, cD);
            if (s === 'solved') return 'solved';
            if (s === 'contradiction' || s === 'over') return s;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  // All placements of a line (as block start lists), or null when there
  // are more than `limit` of them.
  enumPlacements(line, clue, limit) {
    const L = line.length, k = clue.length, out = [], starts = new Array(k);
    let over = false;
    const rec = (j, pos) => {
      if (over) return;
      if (out.length > limit) { over = true; return; }
      if (j === k) {
        for (let c = pos; c < L; c++) if (line[c] === F) return;
        out.push(starts.slice());
        return;
      }
      const len = clue[j];
      for (let s = pos; s + len <= L; s++) {
        let ok = true;
        for (let c = pos; c < s; c++) if (line[c] === F) { ok = false; break; }
        if (!ok) break;
        for (let c = s; c < s + len; c++) if (line[c] === E) { ok = false; break; }
        if (!ok) continue;
        const e = s + len;
        if (e < L && line[e] === F) continue;
        starts[j] = s;
        rec(j + 1, e === L ? L : e + 1);
        if (over) return;
        if (line[s] === F) break;
      }
    };
    rec(0, 0);
    return over ? null : out;
  }

  // The line (row or column) with the fewest unknown cells.
  pickLine(g) {
    const { W, H } = this;
    let best = null;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (g[y * W + x] === U) n++;
      if (n > 0 && (!best || n < best.n)) best = { row: true, idx: y, n };
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (g[y * W + x] === U) n++;
      if (n > 0 && (!best || n < best.n)) best = { row: false, idx: x, n };
    }
    return best;
  }

  // Place one whole line on a copy of g and return the copy.
  placeLine(g, row, idx, starts, clue) {
    const { W, H } = this;
    const g2 = g.slice();
    const L = row ? W : H;
    for (let i = 0; i < L; i++) {
      if (row) g2[idx * W + i] = E; else g2[i * W + idx] = E;
    }
    for (let j = 0; j < clue.length; j++) {
      for (let c = starts[j]; c < starts[j] + clue[j]; c++) {
        if (row) g2[idx * W + c] = F; else g2[c * W + idx] = F;
      }
    }
    return g2;
  }

  // Dirty lines for a placement trial: only the lines crossing a cell the
  // placement changed can learn anything — the placed line itself is a
  // complete valid placement and needs no re-solve.
  placedDirty(g, g2, row, idx) {
    const { W, H } = this;
    const rD = new Uint8Array(H), cD = new Uint8Array(W);
    const L = row ? W : H;
    for (let i = 0; i < L; i++) {
      const before = row ? g[idx * W + i] : g[i * W + idx];
      const after = row ? g2[idx * W + i] : g2[i * W + idx];
      if (before !== after) { if (row) cD[i] = 1; else rD[i] = 1; }
    }
    return { rD, cD };
  }

  // Big puzzles: placement probing — test every placement of the
  // fewest-placement line, keep the survivors, branch on them.
  placeProbe(g) {
    const { W, H, p } = this;
    const line = new Int8Array(Math.max(W, H));
    let best = null;
    const scan = (row, idx, L, clue) => {
      let unk = 0;
      for (let i = 0; i < L; i++) {
        line[i] = row ? g[idx * W + i] : g[i * W + idx];
        if (line[i] === U) unk++;
      }
      if (unk === 0) return;
      const { total } = this.countPlacements(line.subarray(0, L), clue);
      if (total === 0) { best = { bad: true }; return; }
      if (!best || total < best.count) best = { row, idx, count: total };
    };
    for (let y = 0; y < H; y++) {
      scan(true, y, W, p.rows[y]);
      if (best && (best.bad || best.count === 2)) break;
    }
    if (!best || best.count > 2) {
      for (let x = 0; x < W; x++) {
        scan(false, x, H, p.cols[x]);
        if (best && (best.bad || best.count === 2)) break;
      }
    }
    if (!best || best.bad) return null;
    const { row, idx, count } = best;
    const clue = row ? p.rows[idx] : p.cols[idx];
    const L = row ? W : H;
    for (let i = 0; i < L; i++) line[i] = row ? g[idx * W + i] : g[i * W + idx];
    const { total, fill } = this.countPlacements(line.subarray(0, L), clue);
    if (total === 0) return null;
    if (count > MAXP) {
      // Too many placements to enumerate: branch on the line's most
      // balanced unknown cell (fill ratio nearest 1/2).
      let bc = -1, bb = Infinity, bp = -1;
      for (let i = 0; i < L; i++) {
        if (line[i] !== U) continue;
        const bal = Math.abs(fill[i] - total / 2);
        if (bal < bb) { bb = bal; bc = row ? idx * W + i : i * W + idx; bp = i; }
      }
      if (bc < 0) return null;
      const order = fill[bp] >= total / 2 ? [F, E] : [E, F];
      for (const v of order) {
        const r = this.trialBranch(g, bc, v);
        if (r) return r;
        if (this.over()) return null;
      }
      return null;
    }
    const placements = this.enumPlacements(line.subarray(0, L), clue, MAXP);
    if (!placements) return null;
    const surv = [];
    for (const starts of placements) {
      const g2 = this.placeLine(g, row, idx, starts, clue);
      const { rD, cD } = this.placedDirty(g, g2, row, idx);
      const st = this.propagate(g2, rD, cD);
      if (st === 'over') return null;
      if (st === 'contradiction') continue;
      if (st === 'solved') return verifyGrid(p, g2) ? g2 : null;
      surv.push(g2);
      if (this.over()) return null;
    }
    if (surv.length === 0) return null;
    for (const g2 of surv) {
      const r = this.dfs(g2, new Uint8Array(H), new Uint8Array(W));
      if (r) return r;
      if (this.over()) return null;
    }
    return null;
  }

  // Branch on one cell: set it, propagate only its row and column.
  trialBranch(g, cell, v) {
    const { W, H } = this;
    const g2 = g.slice();
    g2[cell] = v;
    const rD = new Uint8Array(H); rD[(cell / W) | 0] = 1;
    const cD = new Uint8Array(W); cD[cell % W] = 1;
    return this.dfs(g2, rD, cD);
  }

  dfs(g, rD, cD) {
    if (this.over()) return null;
    const st = this.propagate(g, rD, cD);
    if (st === 'over' || st === 'contradiction') return null;
    if (st === 'solved') return verifyGrid(this.p, g) ? g : null;
    if (this.big) return this.placeProbe(g);
    return this.branchLine(g);
  }

  // Branch on the fewest-unknown line: enumerate its placements when there
  // are few, else branch on its most balanced cell.
  branchLine(g) {
    const { W, H, p } = this;
    const pick = this.pickLine(g);
    if (!pick) return verifyGrid(p, g) ? g : null;
    const { row, idx } = pick;
    const clue = row ? p.rows[idx] : p.cols[idx];
    const L = row ? W : H;
    const line = new Int8Array(L);
    for (let i = 0; i < L; i++) line[i] = row ? g[idx * W + i] : g[i * W + idx];
    const { total, fill } = this.countPlacements(line, clue);
    if (total === 0) return null;
    if (total <= MAXP) {
      const placements = this.enumPlacements(line, clue, MAXP);
      if (!placements) return null;
      for (const starts of placements) {
        const g2 = this.placeLine(g, row, idx, starts, clue);
        const { rD, cD } = this.placedDirty(g, g2, row, idx);
        const r = this.dfs(g2, rD, cD);
        if (r) return r;
        if (this.over()) return null;
      }
      return null;
    }
    let bc = -1, bb = Infinity, bp = -1;
    for (let i = 0; i < L; i++) {
      if (line[i] !== U) continue;
      const bal = Math.abs(fill[i] - total / 2);
      if (bal < bb) { bb = bal; bc = row ? idx * W + i : i * W + idx; bp = i; }
    }
    if (bc < 0) return null;
    const order = fill[bp] >= total / 2 ? [F, E] : [E, F];
    for (const v of order) {
      const r = this.trialBranch(g, bc, v);
      if (r) return r;
      if (this.over()) return null;
    }
    return null;
  }

  solve() {
    const { W, H } = this;
    this.used = 0;
    const g = new Int8Array(W * H);
    let st = this.propagate(g, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
    if (st === 'solved') return verifyGrid(this.p, g) ? g : null;
    if (st === 'contradiction' || st === 'over') return null;
    if (!this.big) {
      // Probe once at the root: it cracks many medium puzzles outright.
      // An 'over' here is not fatal — whatever it fixed is kept and dfs
      // runs on the result.
      st = this.probe(g);
      if (st === 'solved') return verifyGrid(this.p, g) ? g : null;
      if (st === 'contradiction') return null;
    }
    return this.dfs(g, new Uint8Array(H), new Uint8Array(W));
  }
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const s = new Solver(p);
  const sol = s.solve();
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let line = '';
    for (let x = 0; x < p.W; x++) line += (sol && sol[y * p.W + x] === F) ? '#' : '.';
    rows.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
