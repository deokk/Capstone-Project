/**
 * Transmit-power control in the browser: the trained graph network, the top-N
 * decoder, and the channel maths they need.
 *
 * This is a hand-written port rather than a runtime like ONNX or TensorFlow.js.
 * The model is 95,941 parameters and sixteen small dense layers, so running it
 * directly is faster than loading a WebAssembly backend, and it leaves nothing
 * to fetch from a network that a lecture hall may not have.
 *
 * It mirrors gnn.py exactly, and web/verify.html checks that by replaying test
 * vectors recorded from PyTorch. Any change here must keep that passing.
 *
 * Shapes follow the Python side. H is K x K row-major, where H[k][m] is the
 * power gain from router m to device k, already a power gain and never squared.
 */

const NEGATIVE_INFINITY = -Infinity;

/** Dense layer: y = W x + b, with W stored row-major as [out, in]. */
function linear(layer, input, output) {
  const { in: inputSize, out: outputSize, weight, bias } = layer;
  for (let o = 0; o < outputSize; o += 1) {
    let sum = bias[o];
    const row = o * inputSize;
    for (let i = 0; i < inputSize; i += 1) sum += weight[row + i] * input[i];
    output[o] = sum;
  }
  return output;
}

/**
 * Point every layer at its slice of the shared weight buffer.
 *
 * Layers written by format 1 carry their numbers inline and are left alone, so
 * an older model.json still loads.
 */
function attachWeights(spec, all) {
  if (spec.weights_count !== undefined && all.length !== spec.weights_count) {
    throw new Error(`Weight file holds ${all.length} values, expected ${spec.weights_count}`);
  }
  const blocks = [spec.encode, spec.readout];
  for (const round of spec.message_rounds) blocks.push(round.message, round.update);
  for (const layers of blocks) {
    for (const layer of layers) {
      if (layer.weight_offset === undefined) continue;
      layer.weight = all.subarray(layer.weight_offset, layer.weight_offset + layer.in * layer.out);
      layer.bias = all.subarray(layer.bias_offset, layer.bias_offset + layer.out);
    }
  }
}

function relu(values) {
  for (let i = 0; i < values.length; i += 1) if (values[i] < 0) values[i] = 0;
  return values;
}

/** Apply a stack of dense layers with ReLU between them, as nn.Sequential does. */
function mlp(layers, input) {
  let current = input;
  for (let index = 0; index < layers.length; index += 1) {
    const output = new Float32Array(layers[index].out);
    linear(layers[index], current, output);
    current = index < layers.length - 1 ? relu(output) : output;
  }
  return current;
}

/**
 * The same layer applied to many stacked rows, writing into a caller's buffer.
 *
 * The message network runs once per ordered router pair, which is 380 calls per
 * round at twenty routers. Measured throughput is the same either way, because
 * the cost is the multiply-adds rather than the call overhead. What this buys
 * is that a drag scoring sixty times a second allocates nothing after the first
 * frame, so there are no collection pauses mid-drag. The arithmetic is
 * unchanged, which web/verify.html checks.
 */
function linearRows(layer, input, rows, output) {
  const { in: inputSize, out: outputSize, weight, bias } = layer;
  for (let row = 0; row < rows; row += 1) {
    const inputBase = row * inputSize;
    const outputBase = row * outputSize;
    for (let o = 0; o < outputSize; o += 1) {
      let sum = bias[o];
      const weightBase = o * inputSize;
      for (let i = 0; i < inputSize; i += 1) {
        sum += weight[weightBase + i] * input[inputBase + i];
      }
      output[outputBase + o] = sum;
    }
  }
}

/** Reusable scratch space, grown on demand and keyed by size. */
function buffer(store, name, size) {
  let existing = store[name];
  if (!existing || existing.length < size) {
    existing = new Float32Array(size);
    store[name] = existing;
  }
  return existing;
}

/** Stacked rows through a layer stack, ReLU between, into scratch buffers. */
function mlpRows(layers, input, rows, store, prefix) {
  let current = input;
  for (let index = 0; index < layers.length; index += 1) {
    const layer = layers[index];
    const output = buffer(store, `${prefix}${index}`, rows * layer.out);
    linearRows(layer, current, rows, output);
    if (index < layers.length - 1) {
      for (let i = 0; i < rows * layer.out; i += 1) if (output[i] < 0) output[i] = 0;
    }
    current = output;
  }
  return current;
}

export class PowerControlModel {
  constructor(spec) {
    this.spec = spec;
    this.hidden = spec.hidden_size;
    this.candidates = spec.power_candidates;
    this.noisePower = spec.noise_power;
    // Scratch buffers live on the instance so a drag that scores sixty times a
    // second allocates nothing after the first call.
    this.scratch = {};
  }

  static async load(url = "model.json") {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Could not load ${url}: ${response.status}`);
    const spec = await response.json();
    if (spec.weights_file) {
      // Format 2 keeps the numbers in a raw little-endian float32 file next to
      // the JSON, a quarter of the size of the same values as text.
      const weightsUrl = new URL(spec.weights_file, new URL(url, location.href));
      const binary = await fetch(weightsUrl);
      if (!binary.ok) throw new Error(`Could not load ${weightsUrl}: ${binary.status}`);
      attachWeights(spec, new Float32Array(await binary.arrayBuffer()));
    }
    return new PowerControlModel(spec);
  }

  /** Log-scale the gains, then standardise with the scalars training used. */
  normalize(H) {
    const routers = H.length;
    const scaled = [];
    for (let k = 0; k < routers; k += 1) {
      const row = new Float32Array(routers);
      for (let m = 0; m < routers; m += 1) {
        row[m] = (Math.log10(H[k][m] + this.spec.log_epsilon) - this.spec.input_mean)
          / this.spec.input_std;
      }
      scaled.push(row);
    }
    return scaled;
  }

  /**
   * Score every (router, power candidate) pair for one channel matrix.
   *
   * Returns a K x candidates array. Nothing here depends on K except the loop
   * bounds, which is the whole point of the architecture.
   */
  score(H) {
    const routers = H.length;
    const scaled = this.normalize(H);
    const hidden = this.hidden;
    const store = this.scratch;
    const messageWidth = 2 * hidden + 2;
    const pairCount = routers * Math.max(routers - 1, 1);

    // A router's only private feature is its own link gain.
    const state = buffer(store, "state", routers * hidden);
    for (let k = 0; k < routers; k += 1) {
      state.set(mlp(this.spec.encode, Float32Array.of(scaled[k][k])), k * hidden);
    }

    const messageInput = buffer(store, "messageInput", pairCount * messageWidth);
    const updateInput = buffer(store, "updateInput", routers * 3 * hidden);
    const nextState = buffer(store, "nextState", routers * hidden);

    for (const round of this.spec.message_rounds) {
      // One row per ordered pair (receiver k, sender m), self-pairs excluded:
      // a router does not interfere with itself, which is the mask in gnn.py.
      let row = 0;
      for (let k = 0; k < routers; k += 1) {
        for (let m = 0; m < routers; m += 1) {
          if (m === k) continue;
          const base = row * messageWidth;
          for (let h = 0; h < hidden; h += 1) {
            messageInput[base + h] = state[k * hidden + h];
            messageInput[base + hidden + h] = state[m * hidden + h];
          }
          // Interference is not symmetric, so both directions are edge features.
          messageInput[base + 2 * hidden] = scaled[k][m];
          messageInput[base + 2 * hidden + 1] = scaled[m][k];
          row += 1;
        }
      }

      const messages = row > 0
        ? mlpRows(round.message, messageInput, row, store, "msg")
        : null;

      const neighbours = Math.max(routers - 1, 1);
      for (let k = 0; k < routers; k += 1) {
        const updateBase = k * 3 * hidden;
        for (let h = 0; h < hidden; h += 1) {
          let sum = 0;
          let maximum = NEGATIVE_INFINITY;
          for (let neighbour = 0; neighbour < routers - 1; neighbour += 1) {
            const value = messages[(k * (routers - 1) + neighbour) * hidden + h];
            sum += value;
            if (value > maximum) maximum = value;
          }
          updateInput[updateBase + h] = state[k * hidden + h];
          updateInput[updateBase + hidden + h] = sum / neighbours;
          // With a single router there are no messages at all; PyTorch replaces
          // the resulting -inf with zero and so does this.
          updateInput[updateBase + 2 * hidden + h] = Number.isFinite(maximum) ? maximum : 0;
        }
      }

      const updates = mlpRows(round.update, updateInput, routers, store, "upd");
      // Residual: the round returns a correction, not a replacement.
      for (let i = 0; i < routers * hidden; i += 1) nextState[i] = state[i] + updates[i];
      state.set(nextState.subarray(0, routers * hidden));
    }

    const candidates = this.spec.num_candidates;
    const logits = mlpRows(this.spec.readout, state, routers, store, "out");
    const result = [];
    for (let k = 0; k < routers; k += 1) {
      result.push(Float32Array.from(logits.subarray(k * candidates, (k + 1) * candidates)));
    }
    return result;
  }
}

/** Sum capacity of one power vector on one channel: sum of log2(1 + SINR). */
/**
 * Per-link SINR and capacity, so a single link can be inspected on its own.
 *
 * SINR_k = P_k * H[k][k] / (N + sum_{m != k} P_m * H[k][m]).
 * H is already a power gain, so it is never squared.
 *
 * The same equation also lives inline in sumCapacity below, which runs inside
 * the full-search loop and must not allocate per call. verify.html checks that
 * the capacities here sum to sumCapacity, so the two cannot drift apart.
 */
export function linkMetrics(H, power, noisePower) {
  const routers = H.length;
  const sinr = new Float64Array(routers);
  const bits = new Float64Array(routers);
  for (let k = 0; k < routers; k += 1) {
    let interference = 0;
    for (let m = 0; m < routers; m += 1) if (m !== k) interference += power[m] * H[k][m];
    sinr[k] = Math.max((power[k] * H[k][k]) / (noisePower + interference), 0);
    bits[k] = Math.log2(1 + sinr[k]);
  }
  return { sinr, bits };
}

export function sumCapacity(H, power, noisePower) {
  const routers = H.length;
  let total = 0;
  for (let k = 0; k < routers; k += 1) {
    let interference = 0;
    for (let m = 0; m < routers; m += 1) if (m !== k) interference += power[m] * H[k][m];
    const sinr = (power[k] * H[k][k]) / (noisePower + interference);
    total += Math.log2(1 + Math.max(sinr, 0));
  }
  return total;
}

/**
 * Best `topN` candidate-index vectors by summed score, best first.
 *
 * A complete vector scores the sum of the candidate each router picks, so the
 * best ones are reachable by starting from every router's favourite and
 * demoting one router a single rank at a time. Visiting those with a heap costs
 * O(topN * routers) instead of listing all candidates ** routers of them, which
 * is what keeps decoding usable as routers are added. Mirrors topn_indices in
 * decoding.py.
 */
export function topNIndices(scores, topN) {
  const routers = scores.length;
  const candidates = scores[0].length;

  const order = scores.map((row) =>
    Array.from(row.keys()).sort((a, b) => row[b] - row[a]));
  const ranked = scores.map((row, k) => order[k].map((index) => row[index]));

  const startScore = ranked.reduce((sum, row) => sum + row[0], 0);
  const start = new Array(routers).fill(0);

  // Small heap: a sorted array is faster than a binary heap at these sizes.
  const frontier = [{ score: startScore, ranks: start }];
  const seen = new Set([start.join(",")]);
  const chosen = [];

  while (frontier.length > 0 && chosen.length < topN) {
    let bestIndex = 0;
    for (let i = 1; i < frontier.length; i += 1) {
      if (frontier[i].score > frontier[bestIndex].score) bestIndex = i;
    }
    const current = frontier.splice(bestIndex, 1)[0];
    chosen.push(current.ranks.map((rank, k) => order[k][rank]));

    for (let k = 0; k < routers; k += 1) {
      if (current.ranks[k] + 1 >= candidates) continue;
      const successor = current.ranks.slice();
      successor[k] += 1;
      const key = successor.join(",");
      if (seen.has(key)) continue;
      seen.add(key);
      const demotion = ranked[k][current.ranks[k]] - ranked[k][successor[k]];
      frontier.push({ score: current.score - demotion, ranks: successor });
    }
  }

  return chosen;
}

/**
 * Pick one power vector for a channel.
 *
 * `topN = 1` is the independent per-router argmax the training script used.
 * Above that, the best scoring vectors are checked against real sum capacity
 * and the winner kept, which is what section 9.11 found recovers most of the
 * gap. Only H is needed, never a full-search label.
 */
export function decide(model, H, topN = 10) {
  const scores = model.score(H);
  const indices = topNIndices(scores, topN);
  const candidates = model.candidates;

  let bestPower = indices[0].map((index) => candidates[index]);
  let bestCapacity = sumCapacity(H, bestPower, model.noisePower);

  for (let rank = 1; rank < indices.length; rank += 1) {
    const power = indices[rank].map((index) => candidates[index]);
    const capacity = sumCapacity(H, power, model.noisePower);
    if (capacity > bestCapacity) {
      bestCapacity = capacity;
      bestPower = power;
    }
  }

  return { power: bestPower, capacity: bestCapacity, scores };
}

/** Distance-based power gain, matching 01_generate_H.py. */
export function channelMatrix(routers, devices, pathlossExponent, minDistance) {
  return devices.map((device) =>
    Float32Array.from(routers, (router) => {
      const dx = device[0] - router[0];
      const dy = device[1] - router[1];
      const distance = Math.max(Math.hypot(dx, dy), minDistance);
      return 1 / distance ** pathlossExponent;
    }));
}
