# Loop guard

How the failure-loop guard (see the [main README](../../README.md)) decides, one tool call at a
time.

Per tool call, `turn.TurnGuard`:

1. folds the call into a `state.SpiralState` -- edits per file, files edited, error outputs,
   verification runs, and how often a failure repeats one seen before (edits made through the
   shell count too, `shell_edits.py`) -- which the judge's digest and the envelope read;
2. folds it into a `progress.ProgressTracker`, which decides: stuck means no progress (repeated
   failures, unchanged retries, re-reads, against files written or changed, commits, publishes,
   passing checks, new targets), never the call count alone -- that only as a soft cap past
   `no_progress_cap` calls with no progress in the last `no_progress_window`;
3. once the score says stuck, asks the judge (`judge.py`; in the plugin, once the repository
   has an envelope), which may spare the turn -- except at twice the score, or at the cap;
4. answers a stuck episode with a redirect (a judge-written one, or the tracker's own summary)
   and starts a fresh segment, so the agent gets a fair window to recover; if new failures make
   the same episode stuck again, an `abort` verdict, which the plugin delivers as a notice to
   the person (it never stops a turn). Progress ends the episode.

The benchmark harness (`experiments/te_bench/nudge_guard.py`) still runs the earlier cascade in
`rules.py` (`assess_abort`: a free gate, the judge, the strict `is_stuck` with the envelope).

The **envelope** (`envelope.py`) is a percentile of how long this repository's turns run when
they end well -- the agent stopped on its own and no check after its last edit failed. Only such
turns feed it, and a turn's own outcome only gates later turns. The guard's thresholds start
from a preset (`SPIRAL_LEVELS`), learn on top of it, and can be pinned by hand
(`loopguard.<name>` settings).

| Module | |
|---|---|
| `turn.py` | `TurnGuard`: the guard for one prompt-turn, persisted between hook calls |
| `progress.py` | `ProgressTracker`: progress versus no progress, call by call -- what the guard calls stuck |
| `rules.py` | thresholds and presets, the gate, `is_stuck`, `assess_abort`, the redirect text |
| `envelope.py` | `EnvelopeTracker` and its per-repository storage |
| `state.py` | `SpiralState`, `completed_calls` (one streamed line to finished calls) |
| `shell_edits.py` | files a shell command writes (`sed -i`, redirects, inline Python, ...) |
| `judge.py` | the stuck judge and redirect writer (model calls) |
