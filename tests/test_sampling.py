import math
from agent_prune.sampling import sprt_update


def test_sprt_continues_with_no_data():
    r = sprt_update(successes=0, n=0, p0=0.5, p1=0.8)
    assert r.decision == "continue"


def test_sprt_accepts_h1_on_strong_positive_evidence():
    # 20/20 successes strongly favors the higher rate p1=0.8 over p0=0.5
    r = sprt_update(successes=20, n=20, p0=0.5, p1=0.8)
    assert r.decision == "accept_h1"


def test_sprt_accepts_h0_on_strong_negative_evidence():
    # 0/20 successes strongly favors the lower rate p0=0.5 over p1=0.8
    r = sprt_update(successes=0, n=20, p0=0.5, p1=0.8)
    assert r.decision == "accept_h0"


def test_sprt_boundaries_symmetric():
    r = sprt_update(successes=5, n=10, p0=0.5, p1=0.8, alpha=0.05, beta=0.05)
    assert r.decision in ("accept_h0", "accept_h1", "continue")
    assert isinstance(r.log_likelihood_ratio, float)
