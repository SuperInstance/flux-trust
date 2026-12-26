# Changelog

## 0.2.0

- Breaking against the 0.1.0 published on crates.io, which has another API.
- `revoke` on an agent not yet seen is now permanent.
- Observation counters no longer overflow.
- README no longer says "Bayesian"; package metadata added.
- A test that asserted `revoke` of an unseen agent does nothing was corrected.
