# Undervisited Radar

Ranks the Roblox games in one snapshot most likely to pass 100,000 total
visits within the 30 days after the snapshot. Only games under 25,000 visits
are eligible.

## How it works

1. **Week-kind gate.** The platform-wide drift of daily visits separates
   quiet, normal, viral, and no-breakout weeks. On a no-breakout week the
   only scoring answer is the empty list, so the program outputs `[]`.
2. **Per-game score**, a blend of three rankings:
   - a logistic regression on robust features (recent daily level, growth
     slope, favorites share, session length, age, growth still needed to
     close the 100k gap, a 30-day projection margin, and a one-day-spike
     penalty), fitted on the 12 public practice snapshots;
   - a 30-day projection margin: extrapolate the game's fitted exponential
     growth rate (shrunk, capped) from its fitted recent level and compare
     visits + projection against 100,000;
   - the same projection with a prior growth rate for brand-new games (too
     little history for a slope), depending on the week kind and the game's
     quality signals.
3. **Pick count follows the week kind**: 3 on quiet weeks, 5 on normal
   weeks, 10 on viral weeks, 0 on no-breakout weeks.

The program is fully deterministic (no randomness, no clock, no network)
and runs in ~0.2s per snapshot, well inside the 2s cap.

## Run locally

```sh
# put one snapshot in an input dir, e.g. /tmp/in/p01.in
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out node main.ts
# writes /tmp/out/p01.out as {"ranked": ["g...", ...]}
```

Requires Node.js 22+. No dependencies, standard library only.
