/**
 * Exhaustive search, off the main thread.
 *
 * The search is the one thing in the simulator that cannot be made cheap: it is
 * 5^K power vectors by definition. Running it on the main thread froze the page
 * while it ran, which is exactly the moment a visitor is trying to drag a node.
 * Here it runs in a worker, reports progress, and the page stays live.
 *
 * The physics is NOT reimplemented here. The worker imports the same
 * fullSearch the page uses, so there is one definition of the optimum.
 */
import { fullSearch } from "./baselines.js";

self.onmessage = (event) => {
  const { token, H, candidates, noisePower } = event.data;
  const started = performance.now();

  const result = fullSearch(H, candidates, noisePower, {
    onProgress: (done, total) => {
      // The page discards messages whose token is stale, so a search left over
      // from a previous layout cannot overwrite the current one.
      self.postMessage({ token, progress: done / total });
    },
  });

  self.postMessage({ token, result: { ...result, ms: performance.now() - started } });
};
