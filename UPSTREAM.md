# Work carried on `local` that is not in recursive-oss/rec

`local` = upstream release tag `v0.1.0` (`e53663b`) + the `topic/*` branches below, merged with
`--no-ff`. `main` mirrors `recursive-oss/rec` `main` (fast-forward only; it is 5 commits ahead of
v0.1.0: Anthropic `/v1/messages`, request-seeded tool-call IDs, smoke-model RAM, README; none of
them is on `local`). The random-state topic is based on `local`; the earlier topics start at `v0.1.0`.

| Topic branch | What | Upstream | Kind |
|---|---|---|---|
| `topic/host-mlx-lm-0.32` | `rec_mlx` runs on mlx-lm 0.32.x instead of the pinned 0.31.3: stop sequences + text state machine, `_serve_single(request, stream)`, worker failure reported as before; `pyproject` pin `mlx-lm>=0.32.2,<0.33`; tests | not submitted (eejd/py-rec#1). Upstream pins 0.31.3 on purpose | behaviour-preserving adaptation to a newer mlx-lm API |
| `topic/mlx-lm-local06-reader` | Adapt the scheduler to mlx-lm's reader-based text machines and decoded-text stop words, retaining the original 0.32.2 API path required by the declared bounds | not submitted; based on upstream ml-explore/mlx-lm ab7f704 and tested with eejd/py-mlx-lm v0.32.2-local06 | host mlx-lm compatibility |
| `topic/host-mlx-random-state` | Restore the exact resident sampler RNG key through `mx.random.seed` rather than assigning to the read-only MLX 0.32.4 random-state sentinel; regression test | not submitted (eejd/py-rec#1) | host MLX compatibility |
| `topic/go-gopath-godebug` | `//go:debug default=go1.25` in `cli/main.go`: a build without `go.mod` (GOPATH mode) gets Go 1.20 GODEBUG defaults, under which rec's control server (`GET /status` patterns) never matches | not submitted (eejd/macports-ports-local#1473) | packaging-only |
| `topic/updater-build-switch` | `-X main.updateDisabled=<message>`: `rec update` prints the message instead of running a downloaded installer, `rec doctor` skips the release lookup; empty = upstream behaviour | not submitted (eejd/macports-ports-local#1473) | packaging-only |
| `topic/native-build-mlx-prefix` | `engine/native/build.py` reads the MLX headers/libmlx from `MLX_PREFIX` and the compiler from `CXX` | not submitted (eejd/macports-ports-local#1473) | packaging-only |

Not changed (reported only): `rec serve` answers HTTP 400 to `stream_options` other than exactly
`{"include_usage": true}` and drops `ignore_eos` / `min_tokens` (eejd/py-rec#2).

Tags: `v0.1.0-local01` (superseded), `v0.1.0-local02` (mlx-lm compatibility tests),
`v0.1.0-local03` (adds host MLX random-state compatibility), and `v0.1.0-local04`
(current: `v0.1.0-local03` + the reader compatibility topic, commit 19669fc).

Tests-only change after local04 (not tagged; no local05 is cut): in `engine/tests/test_serving.py`,
`test_worker_failure_wakes_pending_and_marks_unhealthy` expects the active nonstreaming request to
receive HTTP 500 with `{"error": "decoder failure"}`, which is what the installed mlx-lm handler sends
for a worker exception, instead of a dropped connection (`RemoteDisconnected`). The queued request,
later request and `/health` still report 503, and the worker's original exception and traceback are
unchanged. Awaiting source integration; the overlay's `rec-local` pin is unchanged.

`topic/host-mlx-lm-0.32` does **not** merge onto fork `main` today (CONFLICT in
`engine/src/rec_mlx/scheduler.py`: upstream's "Derive tool call IDs from the request seed" commit
changes the adjacent `GenerationContext(...)` line). The next re-cut onto a release that contains
those commits needs that one manual resolution (keep `seeded_tool_parser(sampling, ids)` and the
new context fields); the three packaging topics merge onto `main` cleanly.
