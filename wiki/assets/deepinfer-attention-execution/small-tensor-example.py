"""CPU FP64 teaching arithmetic for the pinned DeepInfer V4.1 attention path.

No upstream imports, checkpoint, GPU kernels, BF16/FP8/FP4 rounding or packing.
Dimensions and RoPE frequency are chosen for explanation, not a runnable kernel config.
"""

import numpy as np


def rms_norm(x):
    # Unit learned weights and eps=0 in this teaching example only.
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True))


def softmax(x, axis=-1):
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def rope(x, position, conjugate=False):
    # One interleaved pair, theta(position)=position*pi/10.
    theta = np.asarray(position) * np.pi / 10
    if conjugate:
        theta = -theta
    c, s = np.cos(theta), np.sin(theta)
    return np.stack((c * x[..., 0] - s * x[..., 1],
                     s * x[..., 0] + c * x[..., 1]), axis=-1)


np.set_printoptions(precision=6, suppress=True)
sqrt2 = np.sqrt(2.0)
x = np.array([[1.0, 0.0, 1.0, 0.0]])  # M=1, D=4; logical mHC output
p, window, ratio = 5, 2, 2

# ReplicatedLinear convention: x @ weight.T. Fused Q_A + SWA projection.
w_a_swa = np.eye(4)
q_a_swa = x @ w_a_swa.T
q_a, swa_raw = np.split(q_a_swa, [2], axis=-1)
q_a_norm = rms_norm(q_a)

# Combined Q_B: two main heads, then two index heads, each of width 2.
w_b = np.array([[1, 0], [0, 0], [0, 0], [1, 0],
                [-1 / sqrt2, 0], [0, 0], [0, 0], [1 / sqrt2, 0]])
q_b_all = q_a_norm @ w_b.T
q_raw = q_b_all[:, :4].reshape(2, 2)
index_q_raw = q_b_all[:, 4:].reshape(2, 2)
q = rope(rms_norm(q_raw), p)
index_q = rope(index_q_raw, p)  # Index Q has no main-Q RMSNorm here.

# One merged current_hidden projection: C2 score, latent, index-head weights.
w_current = np.array([[np.log(3), 0, 0, 0], [-np.log(3), 0, 0, 0],
                      [4 / 3, 0, 0, 0], [-2, 0, 0, 0],
                      [1, 0, 0, 0], [0.5, 0, 0, 0]])
current = (x @ w_current.T)[0]
score_now, latent_now, index_weights = np.split(current, [2, 4])
score_pair = np.stack((np.zeros(2), score_now))  # token 4 read from state
latent_pair = np.stack((np.array([0.0, 2.0]), latent_now))
compression_weights = softmax(score_pair, axis=0)  # across tokens per channel
compressed_raw = np.sum(compression_weights * latent_pair, axis=0)
compressed_new = rms_norm(compressed_raw)
np.testing.assert_allclose(compression_weights, [[0.25, 0.75], [0.75, 0.25]])
np.testing.assert_allclose(compressed_new, [1, 1])
assert not np.allclose(compressed_raw, latent_pair.mean(axis=0))

# Two old main compressed latents are teaching givens; third is generated above.
compressed_pre_rope = np.array([[sqrt2, 0], [0, sqrt2], compressed_new])
compressed_positions = np.arange(3) * ratio  # source positions 0,2,4, not 1,3,5
main_kv = rope(compressed_pre_rope, compressed_positions)
index_k = rope(rms_norm(compressed_pre_rope @ np.eye(2)), compressed_positions)
index_scores = index_weights @ np.maximum(index_q @ index_k.T, 0)
selected = int(np.argmax(index_scores))  # topk=1 teaching case
assert selected == 1

# Logical compressed index 1 -> a physical slot via an illustrative block table.
compressed_block_size = 2
block_table = np.array([7, 3])
physical_slot = int(block_table[selected // compressed_block_size]
                    * compressed_block_size + selected % compressed_block_size)
assert physical_slot == 15

# SWA token 4 is a teaching given; token 5 comes from the current Q_A/SWA GEMM.
swa_pre_rope = rms_norm(np.stack((np.array([0.0, 1.0]), swa_raw[0])))
swa_positions = np.arange(max(0, p - window + 1), p + 1)
swa_kv = rope(swa_pre_rope, swa_positions)
assert len(main_kv) == (p + 1) // ratio
assert (4 + 1) // ratio == 2  # at token 4 the partial group is not readable
assert np.all(compressed_positions + ratio - 1 <= p)
assert np.all(swa_positions <= p)

# One shared normalization over SWA and selected compressed KV, plus zero-value sink.
kv = np.concatenate((swa_kv, main_kv[[selected]]), axis=0)
logits = q @ kv.T / sqrt2
sink_logits = np.zeros((2, 1))
probabilities = softmax(np.concatenate((logits, sink_logits), axis=-1))
context = probabilities[:, :3] @ kv
np.testing.assert_allclose(probabilities.sum(axis=-1), 1)
np.testing.assert_allclose(
    context,
    (np.exp(logits) @ kv) / (np.exp(logits).sum(axis=-1, keepdims=True) + 1),
)
assert not np.allclose(context, softmax(logits) @ kv)  # sink changes amplitude

# Reverse only the RoPE dimensions before Wv; actual fused path also casts output.
context_unrotated = rope(context, p, conjugate=True)
np.testing.assert_allclose(rope(context_unrotated, p), context)
w_v = np.array([[1, 0, 0, 1], [0, 1, 1, 0]])  # G=1, r_o=2, input=H*d=4
wv = context_unrotated.reshape(1, 4) @ w_v.T
w_o = np.array([[1, 0], [0, 1], [1, 1], [1, -1]])
output = wv @ w_o.T
assert output.shape == x.shape

for name, value in (
    ("q_a_norm", q_a_norm), ("main_q_after_norm_rope", q),
    ("swa_kv_after_norm_rope", swa_kv),
    ("C2_channel_weights", compression_weights), ("C2_new_pre_rope", compressed_new),
    ("compressed_main_kv", main_kv), ("index_q", index_q),
    ("index_scores", index_scores), ("top1_logical_and_physical", (selected, physical_slot)),
    ("attention_logits", logits), ("probabilities_including_sink", probabilities),
    ("context", context), ("context_after_conjugate_rope", context_unrotated),
    ("Wv_output", wv), ("attention_output", output),
):
    print(f"{name}:\n{value}")
print("PASS: teaching arithmetic, per-channel C2, index mapping, causal ranges, sink, RoPE inverse.")
