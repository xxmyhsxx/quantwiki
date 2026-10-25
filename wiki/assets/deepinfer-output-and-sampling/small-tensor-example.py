"""CPU FP64 teaching continuation: final residual -> logits -> token -> next input.

Head mixing coefficients and the CDF draw are supplied teaching values. This does
not calculate head coefficients (see head-mixing-example.py) or reproduce device RNG,
fixed-point filtering, BF16 rounding, real KV layouts, a tokenizer or a model run.
"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy

import numpy as np


def softmax(x):
    values = np.exp(x - np.max(x))
    return values / values.sum()


def filter_logits(logits, temperature, top_p, top_k):
    scaled = logits / temperature
    probs = softmax(scaled)
    order = np.argsort(-probs, kind="stable")
    # Match the reference's strict 'prefix before this token > top_p' mask.
    remove_ordered = np.cumsum(probs[order]) - probs[order] > top_p
    filtered = scaled.copy()
    filtered[order[remove_ordered]] = -np.inf
    order_after_p = np.argsort(-filtered, kind="stable")
    if top_k >= 0:
        filtered[order_after_p[top_k:]] = -np.inf
    return scaled, probs, filtered, softmax(filtered)


previous_path = Path(__file__).resolve().parents[1] / "deepinfer-moe-execution" / "small-tensor-example.py"
with redirect_stdout(StringIO()):
    previous = runpy.run_path(str(previous_path))
moe_output = previous["output"][0].copy()
old_residual = previous["residual_after_attention"].copy()

# MoE post coefficients were not specified by the preceding teaching example.
post_moe = np.array([0.25, 0.5, 0.75, 1.0])
mix_moe = np.full((4, 4), 0.25)
final_residual = mix_moe.T @ old_residual + post_moe[:, None] * moe_output
# Given-coefficient FP64 baseline; complete parameterized head is in head-mixing-example.py.
head_mix = np.array([0.1, 0.2, 0.3, 0.4])
head_output = head_mix @ final_residual
np.testing.assert_allclose(head_output, old_residual[0] + 0.75 * moe_output)
output_norm_weight = np.ones(4)
hidden = output_norm_weight * head_output / np.sqrt(np.mean(head_output ** 2))
np.testing.assert_allclose(np.mean(hidden ** 2), 1)
assert not np.allclose(hidden, moe_output)

# One real prediction row in a padded model output. Padding is deliberately NaN
# here to detect accidental projection of unused rows, not to model real padding.
model_hidden = np.full((4, 4), np.nan)
model_hidden[0] = hidden
selected_token_indices = np.array([0])
selected_hidden = model_hidden[selected_token_indices]
assert selected_hidden.shape == (1, 4) and np.isfinite(selected_hidden).all()

# Six-token illustrative vocabulary. Output and input embedding weights differ.
desired_logits = np.array([0.0, 0.5, 1.0, 1.5, -0.5, 0.25])
lm_weight = np.outer(desired_logits, hidden) / (hidden @ hidden)
logits = (selected_hidden @ lm_weight.T)[0]
np.testing.assert_allclose(logits, desired_logits)
temperature, top_p, top_k = 0.5, 0.8, 3
scaled, probabilities, filtered, filtered_probabilities = filter_logits(logits, temperature, top_p, top_k)
np.testing.assert_array_equal(np.flatnonzero(filtered_probabilities > 0), [2, 3])
np.testing.assert_allclose(filtered_probabilities[[2, 3]], [1 / (1 + np.e), np.e / (1 + np.e)])
u = 0.2  # Teaching draw; not the output of a particular device seed.
cdf = np.cumsum(filtered_probabilities)
sampled_id = int(np.searchsorted(cdf, u, side="right"))
assert sampled_id == 2 and sampled_id != int(np.argmax(logits))
assert filtered_probabilities[sampled_id] > 0

# No-MTP ordinary autoregression: input position 5 predicts token at position 6.
current_position = 5
committed_ids = [4, 1, 0, 3, 1, 4]  # Teaching context IDs, not a real tokenizer.
cached_positions_after_forward = list(range(current_position + 1))
committed_ids.append(sampled_id)
assert len(committed_ids) == 7
assert len(cached_positions_after_forward) == 6  # New output is not forwarded yet.
eos_id, max_new_tokens = 5, 16
stop = sampled_id == eos_id or 1 >= max_new_tokens
assert not stop

# ZOS continuation: current batch row 1 maps to preceding batch row 0.
prev_sampled_ids = np.array([sampled_id])
remap = np.array([-1, 0])
fresh_ids = np.array([4, -1])
next_input_ids = np.array([prev_sampled_ids[j] if j >= 0 else fresh_ids[i]
                           for i, j in enumerate(remap)])
assert next_input_ids[1] == sampled_id
input_embedding = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 1],
                            [0, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
next_embedding = input_embedding[next_input_ids[1]]
np.testing.assert_array_equal(next_embedding, [0, 1, 0, 1])
next_position = len(cached_positions_after_forward)
assert next_position == 6
cached_positions_after_next_forward = cached_positions_after_forward + [next_position]
assert len(cached_positions_after_next_forward) == 7
assert (current_position + 1) // 2 == (next_position + 1) // 2 == 3
assert (next_position + 1) % 2 != 0  # C2 keeps a partial state; no fourth full group.

# Independently exercise active top-k and stable ties; the main draw uses top-p.
_, _, _, topk_only = filter_logits(logits, 0.5, 1.0, 2)
np.testing.assert_array_equal(np.flatnonzero(topk_only > 0), [2, 3])
_, _, _, tie_probs = filter_logits(np.zeros(4), 1.0, 1.0, 2)
np.testing.assert_array_equal(np.flatnonzero(tie_probs > 0), [0, 1])

np.set_printoptions(precision=6, suppress=True)
for name, value in (
    ("MoE_output", moe_output), ("final_residual", final_residual),
    ("given_head_mix", head_mix), ("head_output", head_output),
    ("output_norm_hidden", hidden), ("selected_model_row", selected_token_indices),
    ("logits", logits), ("temperature_scaled_logits", scaled),
    ("probabilities_before_filter", probabilities), ("filtered_logits", filtered),
    ("filtered_probabilities", filtered_probabilities), ("CDF", cdf),
    ("teaching_draw_and_token", (u, sampled_id)),
    ("committed_length_and_cached_length", (len(committed_ids), len(cached_positions_after_forward))),
    ("ZOS_next_input_ids", next_input_ids), ("next_embedding", next_embedding),
    ("next_position_and_C2_count", (next_position, (next_position + 1) // 2)),
):
    print(f"{name}:\n{value}")
print("PASS: continuation, final post/head mix, norm, selected row, filters/CDF, remap and one-token KV lag.")
