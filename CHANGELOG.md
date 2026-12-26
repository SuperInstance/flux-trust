# Changelog

## 0.2.0

- Breaking against the 0.1.0 published on crates.io, which has another API.
  Gone: `TrustLevel`, `get`, `set`, `update`, `decay_all`, `restore`, `boost`,
  `average`, `above`, `below`, `agent_count` and `level_of`. `revoke` cannot be undone.
- `revoke` on an agent not yet seen is now permanent.
- Observation counters no longer overflow.
- README no longer says "Bayesian"; package metadata added.
- A test that asserted `revoke` of an unseen agent does nothing was corrected.
