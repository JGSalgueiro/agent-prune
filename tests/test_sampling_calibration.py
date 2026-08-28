import random

from agent_prune.sampling import sprt_update


def _run_sprt_stream(true_p, p0, p1, max_n=500, seed=0):
    rng = random.Random(seed)
    successes = 0
    for n in range(1, max_n + 1):
        successes += 1 if rng.random() < true_p else 0
        r = sprt_update(successes, n, p0, p1)
        if r.decision != "continue":
            return r.decision, n
    return "continue", max_n


def test_sprt_type1_error_within_bound():
    # true rate = p0; should rarely wrongly accept H1. alpha=0.05 -> allow margin.
    wrong = 0
    trials = 200
    for s in range(trials):
        decision, _ = _run_sprt_stream(true_p=0.5, p0=0.5, p1=0.8, seed=s)
        if decision == "accept_h1":
            wrong += 1
    assert wrong / trials < 0.15


def test_sprt_power_detects_true_effect():
    # true rate = p1; should usually accept H1.
    correct = 0
    trials = 200
    for s in range(trials):
        decision, _ = _run_sprt_stream(true_p=0.8, p0=0.5, p1=0.8, seed=s)
        if decision == "accept_h1":
            correct += 1
    assert correct / trials > 0.85
