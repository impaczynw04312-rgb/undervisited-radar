// Undervisited Radar: games likeliest to pass 100k visits in 30 days.
import * as fs from "node:fs";

const med = (v) => {
  if (!v.length) return 0;
  const s = [...v].sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const clamp = (x, hi) => Math.min(hi, Math.max(0, x));

// Log-linear fit of log(daily) on day, positive days only.
function fit(d) {
  const xs = [], ys = [];
  d.forEach((v, i) => { if (v > 0) { xs.push(i); ys.push(Math.log(v)); } });
  const n = xs.length, last = d.length ? d[d.length - 1] : 0;
  if (n < 3) return { slope: 0, last: last > 0 ? Math.log(Math.max(1, last)) : 0, n };
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) { mx += xs[i]; my += ys[i]; }
  mx /= n; my /= n;
  let den = 0, num = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    den += dx * dx; num += dx * (ys[i] - my);
  }
  const slope = den > 0 ? num / den : 0, ic = my - slope * mx;
  return { slope, last: ic + slope * (d.length - 1), n };
}

// Capped mean of (1+r)^t, t=1..30.
const mult = (r, cap) =>
  r <= 0.001 ? 1 : Math.min(cap, (Math.pow(1 + r, 30) - 1) / (r * 30));

// Week kind from platform drift: 0 none, 1 quiet, 2 normal, 3 viral.
function kind(games) {
  if (games.length < 30) return 2;
  const nd = games[0].daily_visits.length;
  let first = 0, last = 0;
  const slopes = [];
  for (const g of games) {
    const d = g.daily_visits;
    first += d.length ? d[0] : 0;
    last += d.length ? d[Math.min(nd, d.length) - 1] : 0;
    slopes.push(fit(d).slope);
  }
  const drift = last / Math.max(1, first);
  if (drift < 1.08 && med(slopes) < -0.012) return 0;
  return drift < 1.3 ? 1 : drift < 1.7 ? 2 : 3;
}
const PICKS = [0, 3, 5, 10], PRIOR = [0, 0.03, 0.06, 0.1];

// Logistic model fitted on the 12 practice snapshots.
const W = [0.430676, 0.811561, 0.565588, 0.249337, -0.212286, -0.187012,
  -0.047435, 1.28292, -1.826853, -0.487305, 0.189913];
const MU = [4.616496, 0.012809, 0.052467, 13.89871, 3.572775, 3.429289,
  -2.107606, -2.008341, 0.605879, 0.095484, 0.00508];
const SD = [1.536073, 0.065684, 0.029847, 7.748136, 1.581743, 1.565748,
  1.555929, 1.580427, 0.672966, 0.293882, 0.018622];

// Per-game [id, logit, margin, margin2]; 25k+ visits ineligible.
function score(games, wk) {
  const out = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const d = g.daily_visits;
    const nz = d.slice(-7).filter((v) => v > 0);
    const m = nz.length ? med(nz) : 1;
    const f = fit(d), s = f.slope * (f.n / (f.n + 3)); // shrunk slope
    const fav = g.visits > 0 ? g.favorites / g.visits : 0;
    const sess = g.avg_session_min, dsr = g.days_since_release;
    const gap = Math.max(1, 100000 - g.visits), level = Math.exp(f.last);
    const proj = 30 * level * mult(clamp(s, 0.18), 25);
    const margin = Math.log(Math.max(1, g.visits + proj) / 100000);
    // New games: prior rate by quality, level = max(fitted, median).
    const r2 = f.n >= 8 ? clamp(s, 0.15)
      : PRIOR[wk] * (1 + Math.min(1, fav * 8) * 0.5 + Math.min(1, sess / 25) * 0.3);
    const level2 = f.n < 8 ? Math.max(level, m) : level;
    const proj2 = 30 * level2 * mult(r2, 20);
    const margin2 = Math.log(Math.max(1, g.visits + proj2) / 100000);
    const isNew = dsr <= 3 ? 1 : 0;
    const feat = [Math.log(m), s, fav, sess, Math.log(dsr),
      Math.log(gap / Math.max(1, 30 * m)), margin, margin2,
      Math.log(Math.max(1, Math.max(...d, 0) / Math.max(1, m))),
      isNew, isNew * fav];
    let z = -2.5734340432004204;
    feat.forEach((x, i) => { z += W[i] * ((x - MU[i]) / SD[i]); });
    out.push([g.id, z, margin, margin2]);
  }
  return out;
}

// Ranks (0 = best) by descending column, ties by id.
function ranks(rows, col) {
  const order = [...rows].sort((a, b) => {
    const diff = b[col] - a[col];
    return diff !== 0 ? diff : a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0;
  });
  return new Map(order.map((r, i) => [r[0], i]));
}

function rank(games) {
  const wk = kind(games), k = PICKS[wk];
  if (!k) return [];
  const rows = score(games, wk);
  if (!rows.length) return [];
  const lr = ranks(rows, 1), mr = ranks(rows, 2), m2 = ranks(rows, 3);
  const blend = (r) => 0.5 * lr.get(r[0]) + 0.2 * mr.get(r[0]) + 0.3 * m2.get(r[0]);
  return rows.sort((a, b) => {
    const diff = blend(a) - blend(b);
    return diff !== 0 ? diff : a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0;
  })
    .slice(0, k).map((r) => r[0]);
}

// Read $MAKEFUN_INPUT_DIR/*.in, write the answer file.
const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
const files = fs.readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
if (!files.length) throw new Error(`no .in file in ${inDir}`);
let ranked = [];
try {
  const snap = JSON.parse(fs.readFileSync(`${inDir}/${files[0]}`, "utf8"));
  ranked = rank(Array.isArray(snap.games) ? snap.games : []);
} catch { ranked = []; }
fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(`${outDir}/${files[0].slice(0, -3)}.out`,
  JSON.stringify({ ranked }) + "\n", "utf8");
