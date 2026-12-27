use flux_trust::{TrustConfig, TrustTable};

#[test]
fn additive_asymmetric_update_and_cap() {
    let cfg = TrustConfig::default();
    let mut t = TrustTable::new();
    for _ in 0..20 {
        t.observe(1, true, &cfg, 0);
    }
    assert_eq!(t.score(1), 0.95); // capped at max_trust
    t.observe(1, false, &cfg, 1);
    assert!((t.score(1) - 0.65).abs() < 1e-12); // one bad = -0.3
}

#[test]
fn decay_half_life_and_revocation_permanence() {
    let cfg = TrustConfig::default();
    let mut t = TrustTable::new();
    for _ in 0..5 {
        t.observe(1, true, &cfg, 0);
    }
    t.decay(&cfg, 69.0);
    assert!((t.score(1) - 0.25).abs() < 0.01);
    t.revoke(2);
    t.observe(2, true, &cfg, 10);
    assert_eq!(t.score(2), -1.0);
}

#[test]
fn invalid_config_changes_nothing() {
    let cfg = TrustConfig {
        positive_weight: f64::NAN,
        ..TrustConfig::default()
    };
    let mut t = TrustTable::new();
    t.observe(1, true, &cfg, 0);
    assert_eq!(t.count(), 0);
    assert!(!t.is_trusted(1, &cfg));
}
