# flux-trust

A table of trust scores, one per agent: a positive observation adds a
fixed step, a negative observation subtracts a larger fixed step, scores
decay multiplicatively on request, and revocation pins an agent at −1
permanently. There is no Bayesian inference here — earlier crate
documentation said "Bayesian updates"; that claim was wrong and is
withdrawn. The update is additive with clamping.

```toml
[dependencies]
flux-trust = "0.2.1"
```

## Why it exists

Who may act, based on a history of good and bad observations, when the
decision must be a single comparable number? This crate is that number
and nothing else. The negative space: it does not authenticate anyone,
does not weigh *who* reported an observation, does not model uncertainty
(a score from 2 observations looks like one from 2 000 except in the
counters), and does not propagate trust through a graph. For event-based
trust with named emitters use
[plato-trust-beacon](https://github.com/SuperInstance/plato-trust-beacon);
for a Beta-posterior belief about a success rate use
[lau-probability-theory](https://github.com/SuperInstance/lau-probability-theory)
(`BetaPosterior`).

## Theory

State per agent (`u16` id): `score`, positive/negative/observation
counters, `revoked` flag, first/last-seen timestamps (caller-supplied
`u64`, never read from a clock), and the `max_trust` last applied.

With the default `TrustConfig` (positive weight 0.1, negative weight
0.3, max trust 0.95, decay 0.01/hour, trusted threshold 0.6):

- `observe(id, true, cfg, now)`: `score ← clamp(score + 0.1, 0, 0.95)`.
  A first positive observation creates the agent at 0.1; a first
  negative creates it at 0.0 (clamped from −0.3).
- `observe(id, false, ..)`: `score ← clamp(score − 0.3, 0, 0.95)`.
  Asymmetry is deliberate: one bad observation cancels three good ones.
- `decay(cfg, hours)`: every non-revoked score is multiplied by
  $(1-0.01)^{hours}$ — exponential decay toward 0, half-life
  $\ln 2 / {-}\ln 0.99 \approx 69$ hours at the default rate. Decay
  happens when called, with elapsed hours as an argument; the table
  does not decay by itself between calls.
- `revoke(id)`: score pinned to −1.0, later observations refused, decay
  skipped. No un-revoke. Revoking an unknown id creates a revoked entry
  so future observations are still refused.
- `score(id)` returns −1.0 for an unknown agent — the same value as a
  revoked agent.
- `is_trusted(id, cfg)` is `score ≥ cfg.trusted_threshold`.

**Config safety.** `TrustConfig::new` clamps each field to a sane range
and replaces NaN/infinite fields with defaults. A struct-literal config
with non-finite or out-of-range fields fails `is_valid()`, and then
`observe`/`decay` are no-ops and `is_trusted` returns `false` — an
invalid config trusts nobody and changes nothing, rather than poisoning
scores with NaN.

## Worked example

```rust
use flux_trust::{TrustConfig, TrustTable};

let cfg = TrustConfig::default();
let mut table = TrustTable::new();
table.observe(1, true, &cfg, 100);
table.observe(1, true, &cfg, 200);
table.observe(1, false, &cfg, 300);
assert_eq!(table.score(1), 0.0); // 0.1 + 0.1 - 0.3, clamped at 0
for _ in 0..7 { table.observe(1, true, &cfg, 400); }
assert!((table.score(1) - 0.7).abs() < 1e-12);
assert!(table.is_trusted(1, &cfg)); // 0.7 >= 0.6
table.decay(&cfg, 100.0); // x 0.99^100
assert!((table.score(1) - 0.7 * 0.99f64.powi(100)).abs() < 1e-12);
table.revoke(1);
table.observe(1, true, &cfg, 500);
assert_eq!(table.score(1), -1.0); // revocation is permanent
assert_eq!(table.score(999), -1.0); // unknown reads the same
```

## API guide

| Item | Signature | Cost | Failure mode |
|---|---|---|---|
| `TrustConfig::default()`/`::new(..)`/`is_valid()` | config + validation | O(1) | `new` sanitises; literal configs may be invalid |
| `observe(id, positive, &cfg, now)` | `-> ()` | O(n) | no-op if cfg invalid or agent revoked |
| `score(id)` | `-> f64` | O(n) | −1.0 unknown/revoked/non-finite |
| `revoke(id)` | `-> ()` | O(n) | irreversible |
| `decay(&cfg, hours)` | `-> ()` | O(n) | no-op on invalid cfg or negative/NaN hours |
| `is_trusted(id, &cfg)`, `count_trusted(&cfg)` | `-> bool`/`usize` | O(n) | `false`/`0` on invalid cfg |
| `most_trusted(n)`, `least_trusted(n)` | `-> Vec<&TrustEntry>` | O(n log n) | non-finite excluded; ties in insertion order |
| `count()` | `-> usize` | O(1) | includes revoked entries |

No panics on caller input; no error type. Agent ids are `u16`.

## Honest limitations

- Linear search over a `Vec`: O(n) per observation. Fleet-sized tables
  are fine; 100 000 agents observed frequently want a map.
- No uncertainty, no reporter weighting: a Sybil that can inject
  observations can manufacture trust. Provenance is the caller's problem.
- Clamping destroys information at both ends; decay from the cap starts
  from the cap.
- Timestamps are recorded, never interpreted; decay uses the `hours`
  argument, not `last_seen`.
- Earlier documentation listed ecosystem consumers (flux-social,
  flux-simulator, flux-necropolis, flux-grimoire) that are not verified
  dependencies of this crate; those claims are removed.

## Not this? Look next

- Need trust as signed events from named emitters, with consensus over
  observers? Use
  [plato-trust-beacon](https://github.com/SuperInstance/plato-trust-beacon).
- Need a posterior over a success probability with credible intervals?
  Use `BetaPosterior` in
  [lau-probability-theory](https://github.com/SuperInstance/lau-probability-theory).
- Need population summaries over many agents' scores? Feed them into
  [flux-census](https://github.com/SuperInstance/flux-census).

## Goes with

Recipe: gate an action on `is_trusted(id, &cfg)` → record the outcome
with `observe` → call `decay` on a schedule with elapsed hours → export
`most_trusted(n)` for access lists. Companions:
[plato-trust-beacon](https://github.com/SuperInstance/plato-trust-beacon)
(event source; its `FluxTrustAdapter` is approximate, not equivalent to
this table — see its README) and
[flux-census](https://github.com/SuperInstance/flux-census) for fleet
score distributions. Handoff types: `u16` id, `f64` score.

## Help improve / expand

- Index entries by id in a `HashMap` preserving insertion-order
  tie-breaking; done when existing tests pass unchanged.
- Additive `score_opt(id) -> Option<f64>` distinguishing unknown from
  revoked; `score` keeps its −1.0 convention.
- An observation sequence disagreeing with the Theory rules falsifies
  them — submit the sequence and config.

## References

- Marsh, S. P. (1994). *Formalising Trust as a Computational Concept.*
  PhD thesis, University of Stirling.
- Jøsang, A., Ismail, R. & Boyd, C. (2007). A survey of trust and
  reputation systems for online service provision. *Decision Support
  Systems* 43(2), 618–644. (Additive reputation among the Bayesian and
  graph-based alternatives this crate does not implement.)

MIT. Zero dependencies.
