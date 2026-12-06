// Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits
// within 30 days. Reads one snapshot, writes a ranked list of at most 10
// eligible game ids (or an empty list when the week looks like a no-breakout
// week). Node 22, stdlib only, deterministic, no network.
//
// Model: a logistic regression over per-game trend/quality features (fitted
// on the 12 public practice snapshots), rank-averaged with a hand-built
// robust-projection score, plus a week-kind gate and an adaptive pick count.
import * as fs from "node:fs";
import * as path from "node:path";

// ---- fitted logistic-regression weights (trained on the 12 practice cases,
// L2 = 3.0, class-weighted). Feature order is defined in featureVector().
// w[0] is the intercept; mu/sd standardise features 1..29.
const W: number[] = [
  -4.0631, 0.2795, 1.1619, 1.4715, -0.5783, 2.4899, -0.4792, -0.2253, 0.1011,
  -1.6262, 0.8641, 0.6074, 0.3311, -0.5093, -0.9682, 0.1518, 0.9479, -0.7399,
  -0.4043, -0.4418, 0.5828, 0.0123, 1.0, 0.1303, -0.2353, -0.0964, -0.8025,
  1.6654, -0.3483, -0.4207,
];
const MU: number[] = [
  4.1421, 4.0845, 4.7275, 4.7122, 0.0173, 0.0158, 0.0134, 0.1398, 1.6854,
  0.6523, 0.0525, 1.3899, 3.5728, 0.8523, -3.9037, 0.4095, 0.5154, 0.4557,
  0.1273, 0.7394, 0.0066, 0.7577, 0.0052, 0.006, 0.0073, 0.0101, 0.0408,
  0.1028, 0.0804,
];
const SD: number[] = [
  1.7149, 1.9269, 1.571, 1.5461, 0.0992, 0.1492, 0.1014, 0.6558, 2.1211,
  1.8108, 0.0298, 0.7748, 1.5817, 0.2877, 1.7542, 0.1732, 0.3631, 0.1939,
  0.3333, 1.9706, 0.0206, 2.0177, 0.018, 0.0216, 0.0326, 0.028, 0.1643,
  0.0672, 0.1864,
];

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Feats {
  id: string;
  visits: number;
  act: number;
  med7: number;
  trim7: number;
  slope: number;
  spike: number;
  last: number;
  m3: number;
  fav: number;
  sess: number;
  age: number;
  need: number;
  meandiff: number;
  diff7: number;
  medratio: number;
  lastspike: number;
  above: number;
  consist: number;
  grow: number;
}

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function mean(xs: number[]): number {
  if (xs.length === 0) return 0;
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

// Least-squares slope of y against x = 0..m-1.
function linSlope(y: number[]): number {
  const m = y.length;
  if (m < 2) return 0;
  const xm = (m - 1) / 2;
  const ym = mean(y);
  let num = 0;
  let den = 0;
  for (let i = 0; i < m; i++) {
    num += (i - xm) * (y[i] - ym);
    den += (i - xm) * (i - xm);
  }
  return den === 0 ? 0 : num / den;
}

const log1p = (x: number): number => Math.log1p(x);

function extractFeats(g: Game): Feats {
  const dv = g.daily_visits;
  const n = dv.length;
  let firstNz = n;
  for (let i = 0; i < n; i++) {
    if (dv[i] > 0) {
      firstNz = i;
      break;
    }
  }
  const act = n - firstNz;
  const last7 = dv.slice(-7);
  const med7 = median(last7);
  const sorted7 = [...last7].sort((a, b) => a - b);
  const trim7 = mean(sorted7.slice(0, 5));
  const vals = dv.slice(firstNz);
  const logVals = vals.map((v) => log1p(v));
  // 3-day moving average of log daily visits, then its log-linear slope.
  let sm: number[];
  if (logVals.length >= 3) {
    sm = [];
    for (let i = 0; i + 2 < logVals.length; i++) {
      sm.push((logVals[i] + logVals[i + 1] + logVals[i + 2]) / 3);
    }
  } else {
    sm = logVals;
  }
  const slope = linSlope(sm);
  // Spike: biggest day vs the median of the other days (zeros included).
  // For a new launch most days are zero, so this also (usefully) flags
  // launches: their spike is their whole level.
  let medEx = 0;
  if (dv.length > 1) {
    const withoutMax = [...dv];
    withoutMax.splice(withoutMax.indexOf(Math.max(...dv)), 1);
    medEx = median(withoutMax);
  }
  const spike = dv.length === 0 || Math.max(...dv) === 0
    ? 1
    : Math.max(...dv) / Math.max(1, medEx);
  const m3 = mean(dv.slice(-3));
  // Log-differences of the active history.
  const ld: number[] = [];
  for (let i = 1; i < logVals.length; i++) ld.push(logVals[i] - logVals[i - 1]);
  const meandiff = mean(ld);
  const diff7 = ld.length >= 6 ? mean(ld.slice(-6)) : meandiff;
  const medratio =
    vals.length >= 5
      ? Math.max(
          1e-9,
          median(vals.slice(-5)) / Math.max(1, median(vals.slice(0, 5))),
        )
      : 1;
  const prev6 = dv.slice(-7, -1);
  const lastspike =
    dv.length >= 2 ? dv[n - 1] / Math.max(1, median(prev6)) : 1;
  const first7med = median(dv.slice(0, 7));
  const above = last7.length
    ? last7.filter((v) => v > first7med).length / last7.length
    : 0.5;
  const consist = ld.length ? ld.filter((d) => d > 0).length / ld.length : 0;
  let grow = 0;
  if (n >= 2) {
    let up = 0;
    for (let i = 1; i < n; i++) if (dv[i] > dv[i - 1]) up++;
    grow = up / (n - 1);
  }
  return {
    id: g.id,
    visits: g.visits,
    act,
    med7,
    trim7,
    slope,
    spike,
    last: n ? dv[n - 1] : 0,
    m3,
    fav: g.favorites / Math.max(1, g.visits),
    sess: g.avg_session_min,
    age: g.days_since_release,
    need: (100000 - g.visits) / 30,
    meandiff,
    diff7,
    medratio,
    lastspike,
    above,
    consist,
    grow,
  };
}

interface WeekStats {
  drift: number;
  medSlope: number;
  frac15: number;
}

function featureVector(f: Feats, ws: WeekStats): number[] {
  const isNew = f.act <= 4 ? 1 : 0;
  return [
    1,
    log1p(f.trim7),
    log1p(f.med7),
    log1p(f.last),
    log1p(f.m3),
    f.slope,
    f.diff7,
    f.meandiff,
    Math.log(f.medratio),
    Math.log(f.spike),
    Math.log(f.lastspike),
    f.fav,
    f.sess / 10,
    Math.log(f.age),
    f.act / 14,
    Math.log((f.trim7 + 1) / f.need),
    f.grow,
    f.above,
    f.consist,
    isNew,
    isNew * log1p(f.last),
    isNew * f.fav,
    isNew * Math.log(f.spike),
    f.slope * ws.medSlope * 10,
    f.slope * ws.drift * 10,
    Math.max(0, f.slope - 0.15),
    f.slope * f.slope,
    ws.medSlope * 10,
    ws.frac15,
    ws.drift * 10,
  ];
}

function logregProb(f: Feats, ws: WeekStats): number {
  const x = featureVector(f, ws);
  let z = W[0];
  for (let i = 1; i < x.length; i++) {
    z += W[i] * ((x[i] - MU[i - 1]) / SD[i - 1]);
  }
  const zc = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-zc));
}

// Hand-built robust-projection score: trimmed recent level, growth, spike
// penalty. Complements the regression (which leans on the last-day level).
function handScore(f: Feats): number {
  return log1p(f.trim7) + 10 * f.slope - 2 * Math.log(f.spike);
}

function resolveDir(envName: string, fallbacks: string[]): string {
  const cands = [
    process.env[envName],
    ...fallbacks,
  ].filter((c): c is string => !!c);
  for (const c of cands) {
    try {
      if (fs.existsSync(c) && fs.statSync(c).isDirectory()) return c;
    } catch {
      // try the next candidate
    }
  }
  return cands[0];
}

function main(): void {
  const inputDir = resolveDir("MAKEFUN_INPUT_DIR", ["/input", "./input", "input"]);
  const outputDir = resolveDir("MAKEFUN_OUTPUT_DIR", ["/output", "./output", "output"]);
  const inFiles = fs
    .readdirSync(inputDir)
    .filter((f) => f.endsWith(".in"))
    .sort();
  if (inFiles.length === 0) return;
  const inFile = inFiles[0];
  const stem = inFile.slice(0, -3);
  const snap = JSON.parse(
    fs.readFileSync(path.join(inputDir, inFile), "utf8"),
  ) as { games: Game[] };
  const games = snap.games ?? [];

  // Week-kind signals, from the data itself. Platform drift: the log slope
  // of total daily visits of the established (ineligible) games, over the
  // days they all report (ex1's records are 7 days, the rest are 14).
  const bigGames = games.filter((g) => g.visits >= 25000);
  const bigLen = bigGames.length
    ? Math.min(...bigGames.map((g) => g.daily_visits.length))
    : 0;
  const bigTotals = new Array<number>(bigLen).fill(0);
  for (const g of bigGames) {
    for (let i = 0; i < bigLen; i++) bigTotals[i] += g.daily_visits[i];
  }
  const drift = bigLen >= 2 ? linSlope(bigTotals.map((v) => log1p(v))) : 0;

  const eligible = games.filter((g) => g.visits < 25000);
  const feats = eligible.map(extractFeats);
  const slopes = feats.map((f) => f.slope).sort((a, b) => a - b);
  const medSlope = median(slopes);
  const frac15 = feats.length
    ? feats.filter((f) => f.slope > 0.15).length / feats.length
    : 0;
  const ws: WeekStats = { drift, medSlope, frac15 };

  let ranked: string[] = [];
  // No-breakout weeks are slower and weaker still: the established games'
  // daily visits drift down and the median game barely grows. When both
  // signals are clearly negative, the only passing answer is [].
  if (!(drift < -0.01 || medSlope < -0.01)) {
    const scored = feats.map((f) => ({
      id: f.id,
      p: logregProb(f, ws),
      h: handScore(f),
    }));
    const rankOf = (key: (s: (typeof scored)[number]) => number) => {
      const order = [...scored].sort((a, b) => {
        const d = key(b) - key(a);
        return d !== 0 ? d : a.id < b.id ? -1 : 1;
      });
      const m = new Map<string, number>();
      order.forEach((s, i) => m.set(s.id, i));
      return m;
    };
    const rankP = rankOf((s) => s.p);
    const rankH = rankOf((s) => s.h);
    const combined = scored
      .map((s) => ({
        id: s.id,
        c: 0.7 * (rankP.get(s.id) ?? 0) + 0.3 * (rankH.get(s.id) ?? 0),
      }))
      .sort((a, b) => {
        const d = a.c - b.c;
        return d !== 0 ? d : a.id < b.id ? -1 : 1;
      });
    // Adaptive pick count: viral weeks have many growers (pick 10),
    // normal weeks a handful (6), quiet weeks only the top few (3) —
    // extra picks on a quiet week cost more than they can earn.
    const k = frac15 >= 0.18 ? 10 : frac15 >= 0.08 ? 6 : 3;
    ranked = combined.slice(0, k).map((s) => s.id);
  }

  fs.mkdirSync(outputDir, { recursive: true });
  fs.writeFileSync(
    path.join(outputDir, `${stem}.out`),
    JSON.stringify({ ranked }) + "\n",
    "utf8",
  );
}

main();
