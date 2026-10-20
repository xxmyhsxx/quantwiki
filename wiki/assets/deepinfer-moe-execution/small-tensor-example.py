"""CPU FP64 teaching arithmetic; continues the preceding Attention example.

No checkpoint, upstream imports, real collectives, low-precision rounding or GPU kernels.
The dispatch records describe logical movement, not DeepEP's physical wire protocol.
"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy

import numpy as np


def rms_norm(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True))


def projection_for(x, target):
    # Construct fixed, bias-free teaching weights, then use x @ W.T.
    return np.outer(np.asarray(target, dtype=np.float64), x) / (x @ x)


def expert(x, w1, w2, route_weight=1.0, clamp=2.0):
    gate_raw, up_raw = np.split(x @ w1.T, 2)
    gate = np.minimum(gate_raw, clamp)  # Only upper-clamp gate.
    up = np.clip(up_raw, -clamp, clamp)
    activation = gate / (1 + np.exp(-gate)) * up
    weighted = route_weight * activation
    output = weighted @ w2.T
    # In exact arithmetic the weight can move across the bias-free down GEMM.
    np.testing.assert_allclose(output, route_weight * (activation @ w2.T))
    return gate_raw, up_raw, gate, up, activation, weighted, output


attention_path = Path(__file__).resolve().parents[1] / "deepinfer-attention-execution" / "small-tensor-example.py"
with redirect_stdout(StringIO()):
    previous = runpy.run_path(str(attention_path))
a = previous["output"][0].copy()  # Reuse full precision, not rounded prose values.

# A fully specified, newly supplied mHC boundary state, not a real model state.
residual = np.tile([1.0, 0.0, 1.0, 0.0], (4, 1))
pre = np.full(4, 0.25)
post = np.full(4, 0.5)
mix = np.full((4, 4), 0.25)
# These constant coefficients can be produced with fn=0, pre/post base=-ln(3),
# post multiplier=2, residual logits=0, and zero teaching epsilons.
residual_after_attention = mix.T @ residual + post[:, None] * a
x_pre_norm = pre @ residual_after_attention
x = rms_norm(x_pre_norm)
np.testing.assert_allclose(np.mean(x * x), 1)

# Four logical experts, top-2, no replicas; one valid text token, no forced routing.
desired_scores = np.array([0.5, 1.0, 1.5, 2.0])
desired_logits = np.log(np.expm1(desired_scores ** 2))
w_router = projection_for(x, desired_logits)
logits = x @ w_router.T
scores = np.sqrt(np.logaddexp(0, logits))
bias = np.array([0.0, 1.25, -0.5, 0.0])
corrected = scores + bias
selected = np.argsort(-corrected, kind="stable")[:2]
rho = 1.5
weights = rho * scores[selected] / (scores[selected].sum() + 1e-20)
np.testing.assert_array_equal(selected, [1, 3])
np.testing.assert_allclose(weights, [0.5, 1.0])
np.testing.assert_allclose(weights.sum(), rho)
assert set(selected) != set(np.argsort(-scores)[:2])
assert not np.allclose(weights, rho * corrected[selected] / corrected[selected].sum())

# The same token feeds two routed experts and an independent shared expert.
w1 = {
    1: projection_for(x, [1, -1, 2, 1]),
    3: projection_for(x, [3, -3, -1, 4]),
}
w2 = {
    1: np.array([[1, 0], [0, 1], [1, 1], [1, -1]], dtype=float),
    3: np.array([[1, 1], [1, -1], [-1, 0], [0, 1]], dtype=float),
}
shared_w1 = projection_for(x, [0.5, -0.5, 1, 2])
shared_w2 = np.array([[1, 0], [0, 1], [0, 0], [1, 1]], dtype=float)

ep_size, experts_per_rank, teaching_alignment = 2, 2, 4
records_by_rank = [[] for _ in range(ep_size)]
for topk_slot, (logical, weight) in enumerate(zip(selected, weights)):
    physical = int(logical)  # Identity logical-to-physical mapping for this example.
    owner, local_expert = divmod(physical, experts_per_rank)
    records_by_rank[owner].append({
        "source_rank": 0, "source_row": 0, "topk_slot": topk_slot,
        "logical": int(logical), "physical": physical, "local_expert": local_expert,
        "weight": float(weight), "x": x.copy(),
    })

# Expanded per-expert input rows, with illustrative alignment gaps.
layouts = []
results = []
expert_traces = {}
for owner, records in enumerate(records_by_rank):
    records.sort(key=lambda record: record["local_expert"])
    counts = np.array([sum(r["local_expert"] == e for r in records) for e in range(experts_per_rank)])
    padded_counts = ((counts + teaching_alignment - 1) // teaching_alignment) * teaching_alignment
    psum = np.cumsum(padded_counts)
    storage = np.full((int(psum[-1]), 4), np.nan)
    layouts.append((owner, counts, padded_counts, psum))
    starts = np.concatenate(([0], psum[:-1]))
    for record in records:
        row = int(starts[record["local_expert"]])
        storage[row] = record["x"]
        e = record["logical"]
        trace = expert(storage[row], w1[e], w2[e], record["weight"])
        expert_traces[e] = trace
        results.append((record, trace[-1]))

# Return in reverse arrival order to check that combine uses identity, not order.
combined = np.zeros((1, 4))
for record, value in reversed(results):
    assert record["source_rank"] == 0
    combined[record["source_row"]] += value  # Already weighted; no second gate multiply.
shared = expert(x, shared_w1, shared_w2)[-1]
output = combined + shared
direct = sum(expert(x, w1[int(e)], w2[int(e)], w)[-1] for e, w in zip(selected, weights)) + shared
np.testing.assert_allclose(output[0], direct)
# Scaling the expert input crosses a nonlinearity and changes the function.
assert not np.allclose(expert(weights[0] * x, w1[1], w2[1])[-1], expert_traces[1][-1])
double_weighted = sum(r["weight"] * value for r, value in results) + shared
assert not np.allclose(output[0], double_weighted)
np.testing.assert_allclose(expert_traces[3][2], [2, -3])
np.testing.assert_allclose(expert_traces[3][3], [-1, 2])

np.set_printoptions(precision=6, suppress=True)
for name, value in (
    ("attention_output", a), ("post_attention_mhc_pre_norm", x_pre_norm),
    ("moe_input", x), ("router_logits", logits), ("scores", scores),
    ("corrected_selection_scores", corrected), ("selected_logical", selected),
    ("weights_including_rho", weights),
):
    print(f"{name}:\n{value}")
for owner, counts, padded, psum in layouts:
    print(f"rank {owner}: counts={counts}, teaching padded counts={padded}, psum={psum}")
for e, trace in expert_traces.items():
    for name, value in zip(("gate_raw", "up_raw", "gate_clamped", "up_clamped", "activation", "weighted_activation", "output"), trace):
        print(f"expert {e} {name}: {value}")
print(f"routed_sum: {combined[0]}\nshared_output: {shared}\nmoe_output: {output[0]}")
print("PASS: continuation, biased selection/unbiased weights, EP return mapping, clamp, single weighting, shared sum.")
