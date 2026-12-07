"""Exhaustive search over every discrete power vector, for any number of routers.

The optimal power vector is the one that maximises sum capacity, and with
discrete candidates the only exact way to find it is to try them all. That costs
len(candidates) ** k evaluations, which is fine at k = 6 and becomes the whole
job at k = 10.

Two details matter once k grows past the original six:

- The candidate table must be built with array arithmetic. Filling 9.7 million
  rows with a Python loop takes longer than the search itself.
- At k = 10 the full table is 781 MB. Above a memory budget the search runs in
  chunks instead, so a worker's footprint stays flat no matter how large k is.

`12_scalability_benchmark.py` keeps its own always-chunked copy on purpose: it
measures what chunked search costs as k grows, and the timings recorded in
section 8 of PROJECT_PROGRESS.md refer to that implementation.
"""

import numpy as np

from communication import compute_capacity_for_powers

DEFAULT_CHUNK = 500_000
DEFAULT_TABLE_BUDGET_BYTES = 256 * 1024 * 1024
# Candidate slice held in the outer loop, sized to stay resident in cache while
# every sample in a block is scored against it.
DEFAULT_SLICE_BYTES = 2 * 1024 * 1024


def action_count(k, candidates):
    return len(candidates) ** k


def action_chunk(start, stop, k, candidates):
    """Power vectors for action indices [start, stop), router 0 varying fastest."""
    count = len(candidates)
    remaining = np.arange(start, stop, dtype=np.int64)
    powers = np.empty((stop - start, k))
    for router in range(k):
        powers[:, router] = np.asarray(candidates)[remaining % count]
        remaining //= count
    return powers


class FullSearch:
    """Best discrete power vector for a channel matrix.

    Precomputes the candidate table when it fits in `table_budget_bytes`, which
    is much faster, and falls back to chunked evaluation when it does not.
    """

    def __init__(self, k, candidates, noise_power,
                 chunk=DEFAULT_CHUNK, table_budget_bytes=DEFAULT_TABLE_BUDGET_BYTES,
                 slice_bytes=DEFAULT_SLICE_BYTES):
        self.k = k
        self.candidates = np.asarray(candidates, dtype=np.float64)
        self.noise_power = noise_power
        self.chunk = chunk
        self.num_actions = action_count(k, self.candidates)
        self.slice_size = max(1, min(self.num_actions, int(slice_bytes / (k * 8))))

        table_bytes = self.num_actions * k * 8
        self.table = (
            action_chunk(0, self.num_actions, k, self.candidates)
            if table_bytes <= table_budget_bytes
            else None
        )
        if self.table is None:
            # Without a table each slice is built on the fly, so pay that cost
            # over larger slices rather than cache-sized ones.
            self.slice_size = max(self.slice_size, chunk)

    @property
    def chunked(self):
        return self.table is None

    def best(self, H):
        """Return (best sum capacity, best power vector) for one K x K channel."""
        capacity, power = self.best_many(np.asarray(H)[np.newaxis])
        return float(capacity[0]), power[0]

    def best_many(self, H_block):
        """Best capacity and power vector for each channel in a block.

        The loop order matters once the candidate table outgrows the cache. At
        K = 9 the table is 140 MB, so scoring one sample at a time streams all
        of it from memory per sample and the search becomes bandwidth bound --
        badly enough that running several such workers at once was eight times
        slower than running one. Holding a cache-sized slice of candidates in
        the outer loop and sweeping every sample against it in the inner loop
        reads each slice once per block instead of once per sample.
        """
        H_block = np.asarray(H_block)
        count = len(H_block)
        best_capacity = np.full(count, -np.inf)
        best_power = np.zeros((count, self.k))

        for start in range(0, self.num_actions, self.slice_size):
            stop = min(start + self.slice_size, self.num_actions)
            powers = (
                self.table[start:stop]
                if self.table is not None
                else action_chunk(start, stop, self.k, self.candidates)
            )
            for index in range(count):
                capacities = compute_capacity_for_powers(
                    H_block[index], powers, self.noise_power
                )
                winner = int(np.argmax(capacities))
                if capacities[winner] > best_capacity[index]:
                    best_capacity[index] = capacities[winner]
                    best_power[index] = powers[winner]

        return best_capacity, best_power
