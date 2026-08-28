/**
 * Sequential Probability Ratio Test (TypeScript port of agent_prune.sampling).
 */

export type SprtDecision = "accept_h0" | "accept_h1" | "continue";

export interface SprtResult {
  decision: SprtDecision;
  logLikelihoodRatio: number;
  n: number;
}

/**
 * Sequential Probability Ratio Test for a Bernoulli stream.
 *
 * Compares H0 (rate == p0) vs H1 (rate == p1). Returns accept_h0 / accept_h1 /
 * continue based on the accumulated log-likelihood ratio and Wald boundaries.
 */
export function sprtUpdate(
  successes: number,
  n: number,
  p0: number,
  p1: number,
  alpha = 0.05,
  beta = 0.05,
): SprtResult {
  if (n === 0) {
    return { decision: "continue", logLikelihoodRatio: 0.0, n: 0 };
  }
  const upper = Math.log((1 - beta) / alpha); // accept H1 boundary
  const lower = Math.log(beta / (1 - alpha)); // accept H0 boundary
  const failures = n - successes;
  const llr =
    successes * Math.log(p1 / p0) + failures * Math.log((1 - p1) / (1 - p0));
  let decision: SprtDecision;
  if (llr >= upper) {
    decision = "accept_h1";
  } else if (llr <= lower) {
    decision = "accept_h0";
  } else {
    decision = "continue";
  }
  return { decision, logLikelihoodRatio: llr, n };
}
