import math
from typing import Literal

from pydantic import BaseModel


class SprtResult(BaseModel):
    decision: Literal["accept_h0", "accept_h1", "continue"]
    log_likelihood_ratio: float
    n: int


def sprt_update(
    successes: int,
    n: int,
    p0: float,
    p1: float,
    alpha: float = 0.05,
    beta: float = 0.05,
) -> SprtResult:
    """Sequential Probability Ratio Test for a Bernoulli stream.

    Compares H0 (rate == p0) vs H1 (rate == p1). Returns accept_h0 / accept_h1 /
    continue based on the accumulated log-likelihood ratio and Wald boundaries.
    """
    if n == 0:
        return SprtResult(decision="continue", log_likelihood_ratio=0.0, n=0)
    upper = math.log((1 - beta) / alpha)  # accept H1 boundary
    lower = math.log(beta / (1 - alpha))  # accept H0 boundary
    failures = n - successes
    llr = successes * math.log(p1 / p0) + failures * math.log((1 - p1) / (1 - p0))
    if llr >= upper:
        decision: Literal["accept_h0", "accept_h1", "continue"] = "accept_h1"
    elif llr <= lower:
        decision = "accept_h0"
    else:
        decision = "continue"
    return SprtResult(decision=decision, log_likelihood_ratio=llr, n=n)
