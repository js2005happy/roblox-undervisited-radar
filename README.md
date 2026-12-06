# roblox-undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/js2005happy/roblox-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/js2005happy/roblox-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A breakout forecaster for make.fun's "Undervisited Radar" bounty: it reads one
snapshot of Roblox game records and writes a ranked list of at most 10 games
under 25,000 visits most likely to pass 100,000 visits within the next 30 days.

Local dev grade (kit `grade-local`, process driver): **76 of 100 points**
— ex1 plus 9 of the 12 practice snapshots pass at bar 0.4 (the three quiet-week
misses score 0.30, 0.30 and 0.31). Deterministic: the grader's L1 regrade
reproduced the outputs byte for byte.

## How it works

- **Per-game features** from the 14 daily visit counts: a spike-trimmed recent
  level, a log-linear growth slope on 3-day smoothed counts, last-day level,
  one-day-spike ratios, favorites share, session length, age, and how much
  daily traffic the game still needs to reach 100k.
- **Ranking** is a rank-average (0.7 / 0.3) of a logistic regression fitted on
  the 12 public practice snapshots and a hand-built robust-projection score
  (trimmed level + growth, minus a spike penalty). One-day spikes that fade
  are discounted; steady growers and quality new launches rank up.
- **Week-kind gate**: the platform drift of established games and the median
  game growth tell quiet/normal/viral weeks apart from no-breakout weeks.
  When both drift signals are clearly negative, the answer is the empty list
  — the only passing answer on a week where nothing breaks out.
- **Adaptive pick count**: 10 picks on viral weeks, 6 on normal weeks, 3 on
  quiet weeks — extra picks on a quiet week cost more score than they earn.

## Run it

```sh
node main.ts
```

The program takes no arguments and reads no stdin. It looks for the input
directory in this order: `$MAKEFUN_INPUT_DIR`, then `/input`, `./input`,
`input` (same order for the output directory with `$MAKEFUN_OUTPUT_DIR`).
Each run reads the single `*.in` file there and writes the answer as
`<same stem>.out` in the output directory, as `{"ranked": ["g123", ...]}`.
Node 22, stdlib only, no network, runs in well under the 2-second cap.
