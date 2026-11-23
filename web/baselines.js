/**
 * Reference methods to compare the model against, in the browser.
 *
 * Three of them matter for the simulator:
 *
 *   Full search is the exact optimum, and it is the only method that proves
 *   optimality. It costs candidates ** K, so it runs at small router counts and
 *   simply stops being available above them. Watching it drop out as routers
 *   are added is the clearest argument the simulator can make.
 *
 *   Local search is the classical alternative: repeatedly apply the best single
 *   and pair change until nothing improves. Section 9.16 found it reaches the
 *   exact optimum at every tested K = 10 sample while costing a fraction of
 *   full search, and section 9.17 found it is unaffected by channel conditions
 *   that cost the model accuracy. It is the honest competitor, not a straw man.
 *
 *   All-max is the naive baseline: everyone transmits at full power. In an
 *   interference channel this is close to the worst thing to do.
 *
 * Ports of fullsearch.py and localsearch.py; web/verify.html checks them
 * against values recorded from the Python versions.
 */

import { sumCapacity } from "./power-control.js";

/** Above this, enumerating every power vector stops being worth doing in a tab. */
export const FULL_SEARCH_LIMIT = 500000;

export function actionCount(routers, candidateCount) {
  return candidateCount ** routers;
}

export function fullSearchFeasible(routers, candidateCount) {
  return actionCount(routers, candidateCount) <= FULL_SEARCH_LIMIT;
}

/**
 * Exact optimum by trying every power vector.
 *
 * Router 0 varies fastest, matching the ordering fullsearch.py uses.
 *
 * `onProgress(done, total)` is called between chunks, never inside the inner
 * loop, so reporting costs nothing per vector. A worker uses it to show how far
 * along an exhaustive search is; without a callback the loop is unchanged.
 */
export function fullSearch(H, candidates, noisePower, { onProgress = null, chunk = 20000 } = {}) {
  const routers = H.length;
  const total = actionCount(routers, candidates.length);
  const power = new Float64Array(routers);
  let bestCapacity = -Infinity;
  let bestPower = null;

  for (let start = 0; start < total; start += chunk) {
    const stop = Math.min(start + chunk, total);
    for (let action = start; action < stop; action += 1) {
      let remaining = action;
      for (let k = 0; k < routers; k += 1) {
        power[k] = candidates[remaining % candidates.length];
        remaining = Math.floor(remaining / candidates.length);
      }
      const capacity = sumCapacity(H, power, noisePower);
      if (capacity > bestCapacity) {
        bestCapacity = capacity;
        bestPower = Array.from(power);
      }
    }
    if (onProgress) onProgress(stop, total);
  }

  return { power: bestPower, capacity: bestCapacity };
}

/**
 * Improve one power vector until no single or pair change helps.
 *
 * Pair moves are what make this competitive. Switching a router on is usually a
 * loss unless another switches off in the same step, and single-router hill
 * climbing cannot see that: measured against the known optimum, single moves
 * alone reach 99.84% at K = 6 while adding pair moves reaches 99.98%.
 */
export function refine(H, start, candidates, noisePower, maxSweeps = 60) {
  const routers = H.length;
  const power = Array.from(start);
  let best = sumCapacity(H, power, noisePower);

  for (let sweep = 0; sweep < maxSweeps; sweep += 1) {
    let improved = false;

    for (let k = 0; k < routers; k += 1) {
      const original = power[k];
      let bestValue = original;
      for (const value of candidates) {
        power[k] = value;
        const capacity = sumCapacity(H, power, noisePower);
        if (capacity > best + 1e-12) {
          best = capacity;
          bestValue = value;
          improved = true;
        }
      }
      power[k] = bestValue;
    }

    for (let a = 0; a < routers; a += 1) {
      for (let b = a + 1; b < routers; b += 1) {
        const originalA = power[a];
        const originalB = power[b];
        let bestA = originalA;
        let bestB = originalB;
        for (const first of candidates) {
          for (const second of candidates) {
            power[a] = first;
            power[b] = second;
            const capacity = sumCapacity(H, power, noisePower);
            if (capacity > best + 1e-12) {
              best = capacity;
              bestA = first;
              bestB = second;
              improved = true;
            }
          }
        }
        power[a] = bestA;
        power[b] = bestB;
      }
    }

    if (!improved) break;
  }

  return { power, capacity: best };
}

/**
 * Best vector found from all-off plus a few random restarts.
 *
 * Seeds let the model's own answer be passed in, which makes the result an
 * upper bound on what the model left behind rather than an independent guess.
 */
export function localSearch(H, candidates, noisePower, { restarts = 5, seeds = [], random = Math.random } = {}) {
  const routers = H.length;
  let best = refine(H, new Array(routers).fill(0), candidates, noisePower);

  for (const seed of seeds) {
    const result = refine(H, seed, candidates, noisePower);
    if (result.capacity > best.capacity) best = result;
  }

  for (let attempt = 1; attempt < restarts; attempt += 1) {
    const start = Array.from({ length: routers },
      () => candidates[Math.floor(random() * candidates.length)]);
    const result = refine(H, start, candidates, noisePower);
    if (result.capacity > best.capacity) best = result;
  }

  return best;
}

/** Every router at the highest candidate power. */
export function allMax(H, candidates, noisePower) {
  const maximum = candidates[candidates.length - 1];
  const power = new Array(H.length).fill(maximum);
  return { power, capacity: sumCapacity(H, power, noisePower) };
}

/** Each router picks a candidate uniformly at random. */
export function randomPower(H, candidates, noisePower, random = Math.random) {
  const power = Array.from({ length: H.length },
    () => candidates[Math.floor(random() * candidates.length)]);
  return { power, capacity: sumCapacity(H, power, noisePower) };
}
