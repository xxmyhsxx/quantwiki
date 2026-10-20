"""CPU FP64 teaching example for the pinned full-vocabulary DSpark protocol.

Continue the preceding request's IDs/positions, but supply proposal/target logits
at model boundaries. No real DFlash/main forward, GPU RNG, fixed-point arithmetic,
BF16/FP8, real pool/KV packing, or scheduler/collective execution is reproduced.
"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy

import numpy as np


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


def draw(probs, u):
    probs = probs / probs.sum()
    return int(np.searchsorted(np.cumsum(probs), u, side="right"))


def finalize(drafts, raw_accept, rejects, fresh):
    verified = np.full(len(drafts) + 1, -1, dtype=int)
    final_mask = np.zeros(len(drafts) + 1, dtype=bool)
    for i, (draft, accepted) in enumerate(zip(drafts, raw_accept)):
        if not accepted:
            final_mask[i] = True
            return verified, final_mask, i, int(rejects[i])
        verified[i] = draft
    final_mask[-1] = True
    return verified, final_mask, len(drafts), int(fresh)


previous_path = Path(__file__).resolve().parents[1] / "deepinfer-output-and-sampling" / "small-tensor-example.py"
with redirect_stdout(StringIO()):
    previous = runpy.run_path(str(previous_path))
golden = previous["sampled_id"]
committed_before = list(previous["committed_ids"])
cache_before = len(previous["cached_positions_after_forward"])
assert golden == 2 and len(committed_before) == 7 and cache_before == 6

n, vocab, noise_id = 3, 6, 0
draft_init_ids = np.array([golden, noise_id, noise_id])
draft_positions = np.arange(cache_before, cache_before + n)  # seed pos6, noise pos7/8

# Fixed transformer base logits and a rank-one Markov correction example.
# Base logits are teaching givens, not computed from the earlier toy LM weights.
q = np.array([[0.1, 0.1, 0.1, 0.4, 0.2, 0.1],
              [0.1, 0.5, 0.1, 0.1, 0.1, 0.1],
              [0.1, 0.1, 0.1, 0.1, 0.5, 0.1]])
markov_embedding = np.arange(vocab, dtype=float)[:, None] / 5
markov_output = np.array([0.0, 0.1, -0.1, 0.2, -0.2, 0.05])[:, None]
expected_previous = [2, 3, 1]
base_logits = np.log(q) - np.stack([(markov_output @ markov_embedding[t]).reshape(-1)
                                    for t in expected_previous])
proposal_draws = [0.55, 0.2, 0.6]
drafts = []
saved_q = []
previous_id = golden
for i in range(n):
    logits = base_logits[i] + (markov_output @ markov_embedding[previous_id]).reshape(-1)
    proposal = softmax(logits)  # T=1, no top-p/top-k truncation in this example.
    np.testing.assert_allclose(proposal, q[i])
    previous_id = draw(proposal, proposal_draws[i])
    drafts.append(previous_id)
    saved_q.append(proposal.copy())
drafts = np.array(drafts)
saved_q = np.array(saved_q)
np.testing.assert_array_equal(drafts, [3, 1, 4])
assert not np.allclose(softmax(base_logits[1] + (markov_output @ markov_embedding[0]).reshape(-1)), q[1])

# Pool slot 2 owns rows6..8; the fresh row reads reserved padding row0.
pool_slot, next_pool_slot = 2, 3
read_rows = np.array([pool_slot * n + i for i in range(n)] + [0])
assert list(read_rows) == [6, 7, 8, 0]
next_write_rows = np.arange(next_pool_slot * n, (next_pool_slot + 1) * n)
np.testing.assert_array_equal(next_write_rows, [9, 10, 11])
pool_token_ids = np.full(12, vocab - 1, dtype=int)
pool_logprobs = np.full((12, vocab), -np.inf)
pool_logprobs[:n, vocab - 1] = 0
pool_token_ids[read_rows[:n]] = drafts
pool_logprobs[read_rows[:n]] = np.log(saved_q)

# A single main forward consumes [seed,d1,d2,d3], producing four target rows.
main_inputs = np.concatenate(([golden], drafts))
main_positions = np.arange(cache_before, cache_before + n + 1)
target = np.array([[0.1, 0.1, 0.35, 0.3, 0.1, 0.05],
                   [0.4, 0.1, 0.1, 0.1, 0.2, 0.1],
                   [0.05, 0.1, 0.1, 0.15, 0.5, 0.1],
                   [0.2, 0.1, 0.1, 0.1, 0.4, 0.1]])
is_verify = np.array([True, True, True, False])
accept_u = np.array([0.6, 0.7, 0.1])  # Teaching draws, no claimed device seed.
acceptance = np.minimum(1.0, target[np.arange(n), drafts] / saved_q[np.arange(n), drafts])
raw_accept = accept_u < acceptance
np.testing.assert_allclose(acceptance, [0.75, 0.2, 1.0])
np.testing.assert_array_equal(raw_accept, [True, False, True])
assert drafts[0] != int(np.argmax(target[0]))  # Accepted despite not being target argmax.

penalty = 5e-5
alpha = np.exp(-penalty)
residual = np.maximum(target[:n] - alpha * saved_q, 0)
residual_normalized = residual / residual.sum(axis=1, keepdims=True)
reject_ids = np.array([draw(row, 0.2) for row in residual])
fresh_id = draw(target[-1], 0.8)
verified, is_final, accepted_count, sampled_id = finalize(drafts, raw_accept, reject_ids, fresh_id)
np.testing.assert_array_equal(verified, [3, -1, -1, -1])
np.testing.assert_array_equal(is_final, [False, True, False, False])
assert accepted_count == 1 and sampled_id == 0

# Counts in finalize_verification are per draft depth; the final new sample is separate.
generated_by_depth = (verified[:n] >= 0).astype(int)
verified_by_depth = is_verify[:n].astype(int)
emitted = list(verified[verified >= 0]) + [sampled_id]
assert emitted == [3, 0] and sum(generated_by_depth) + 1 == len(emitted)
confidence = np.array([0.8, 0.25, 0.9])  # Learned-head outputs are separate teaching givens.
accept_probs_estimate = 1 - residual.sum(axis=1)
confidence_error = np.abs(accept_probs_estimate - confidence).sum()

# Exact finite-vocabulary enumeration shows the penalty differs from ideal rejection.
p, q_reject = target[1], saved_q[1]
delta = np.maximum(p - q_reject, 0).sum()
actual_one_step_distribution = np.minimum(p, q_reject) + delta * residual_normalized[1]
np.testing.assert_allclose(actual_one_step_distribution.sum(), 1)
penalty_error = np.max(np.abs(actual_one_step_distribution - p))
assert 0 < penalty_error < 1 - alpha  # Not a GPU error bound or model-quality measurement.

computed_length = cache_before + n + 1
valid_cache_length = cache_before + accepted_count + 1
committed_after = committed_before + emitted
assert computed_length == 10 and valid_cache_length == 8 and len(committed_after) == 9
assert len(committed_after) == valid_cache_length + 1
assert computed_length // 2 == 5 and valid_cache_length // 2 == 4

# Bytes of rejected main KV can remain, but the logical context excludes them.
logical_main_kv = {pos: int(t) for pos, t in enumerate(committed_before[:cache_before])}
logical_main_kv.update(zip(main_positions, map(int, main_inputs)))
assert logical_main_kv[8] == 1 and logical_main_kv[9] == 4
assert [pos for pos in sorted(logical_main_kv) if pos < valid_cache_length] == list(range(8))
logical_main_kv[8] = sampled_id  # Next forward overwrites the rejected value with corrected input.
assert logical_main_kv[8] == 0

# DFlash overwrites its invalid main-feature tail with next draft keys before reading it.
ap = main_positions[0] + accepted_count
next_draft_positions = np.arange(ap + 1, ap + 1 + n)
assert ap == 7 and list(next_draft_positions) == [8, 9, 10]
assert set([8, 9]).issubset(set(next_draft_positions))

# In-flight optimistic context10 plus next query4, corrected by N-A=2 -> 12.
next_query_length = n + 1
zos_k = computed_length + next_query_length - (n - accepted_count)
assert zos_k == valid_cache_length + next_query_length == 12

# Exercise immediate rejection and all acceptance independently of main random draws.
branch_summary = []
for decisions in ([False, True, True], [True, False, True], [True, True, True]):
    v, f, count, last = finalize(drafts, decisions, reject_ids, fresh_id)
    actual_emitted = list(v[v >= 0]) + [last]
    valid_length = cache_before + count + 1
    committed_length = len(committed_before) + len(actual_emitted)
    assert committed_length == valid_length + 1 and f.sum() == 1
    branch_summary.append((count, len(actual_emitted), valid_length, committed_length))
assert branch_summary == [(0, 1, 7, 8), (1, 2, 8, 9), (3, 4, 10, 11)]

# Rollback storage must retain prior values; masks alone cannot restore overwritten bytes.
swa_window, backtrack = 2, n + 1
swa_ring_size = swa_window + backtrack
swa_ring = np.arange(swa_ring_size)
for pos in main_positions:
    swa_ring[pos % swa_ring_size] = pos
assert swa_ring[6 % swa_ring_size] == 6  # Needed after immediate rejection (A=0).
state_ring_size = 2 + backtrack - 1
state_ring = np.arange(state_ring_size)
for pos in main_positions:
    state_ring[pos % state_ring_size] = pos
for pos in range(7, 11):  # A=0 restart, one full query batch writes its current state.
    state_ring[pos % state_ring_size] = pos
assert state_ring[6 % state_ring_size] == 6  # Old half of C2 group(6,7) survives.

np.set_printoptions(precision=8, suppress=True)
for name, value in (
    ("golden_and_initial_cache_length", (golden, cache_before)),
    ("draft_init_ids_and_positions", (draft_init_ids, draft_positions)), ("drafts", drafts),
    ("saved_proposal_Q", saved_q), ("pool_read_rows", read_rows), ("next_pool_write_rows", next_write_rows),
    ("main_input_ids_and_positions", (main_inputs, main_positions)), ("target_P", target),
    ("token_acceptance_probabilities", acceptance), ("raw_accept", raw_accept),
    ("second_row_penalized_residual", residual[1]),
    ("second_row_residual_normalized", residual_normalized[1]),
    ("verified_flat", verified), ("final_mask", is_final),
    ("accepted_count_and_final_sample", (accepted_count, sampled_id)), ("emitted", emitted),
    ("generated_and_verified_by_depth", (generated_by_depth, verified_by_depth)),
    ("overlap_estimates_and_confidence_error", (accept_probs_estimate, confidence_error)),
    ("one_step_penalty_distribution_max_error", penalty_error),
    ("computed_valid_committed_lengths", (computed_length, valid_cache_length, len(committed_after))),
    ("next_DFlash_positions", next_draft_positions), ("next_ZOS_k", zos_k),
    ("branches_A_emitted_cache_committed", branch_summary),
):
    print(f"{name}:\n{value}")
print("PASS: request continuation, Markov proposals/pool rows, ratio acceptance, prefix, correction/bonus, penalty, cache/ZOS and rollback storage.")
