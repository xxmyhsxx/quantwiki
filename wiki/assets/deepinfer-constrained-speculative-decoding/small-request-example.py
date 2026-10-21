"""CPU FP64 teaching example: force-topk, toy SO masks, EOS and commit.

Continue the same DSpark request boundary, with new given draft logits and a
finite-state toy grammar. No actual model, DeepSelect ordering, XGrammar engine,
C++ scheduler, GPU kernel/stream, fixed-point RNG or real KV is executed.
"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy

import numpy as np


def draw(probs, u):
    return int(np.searchsorted(np.cumsum(probs / probs.sum()), u, side="right"))


def topk_space(weights, ids, allowed=None):
    """Explicit valid selected IDs, not a reproduction of unsorted DeepSelect."""
    masked = weights.copy()
    if allowed is not None:
        masked[[i for i in range(len(masked)) if i not in allowed]] = 0
    other = np.delete(masked, ids)
    assert not len(other) or min(masked[ids]) >= max(other)
    assert masked[ids].sum() > 0
    return masked[ids] / masked[ids].sum()


def align_draft(q_ids, q_probs, target_ids, draft_id):
    aligned = np.array([q_probs[list(q_ids).index(t)] if t in q_ids else 0.0 for t in target_ids])
    local_id = list(target_ids).index(draft_id) if draft_id in target_ids else -1
    return aligned, local_id


class ToyMatcher:
    """S0 is AFTER confirmed history, including anchor2, was consumed."""
    def __init__(self):
        self.state, self.history = "S0", []

    def allowed(self):
        return {"S0": {2, 3}, "S1": {4, 5}, "S2": {5}, "END": set(range(6))}[self.state]

    def accept_token(self, token):
        if token not in self.allowed():
            return False
        self.history.append(self.state)
        if self.state == "S0":
            self.state = "S1" if token == 3 else "S2"
        elif token == 5 or self.state == "END":
            self.state = "END"
        else:
            self.state = "S2"
        return True

    def rollback(self, steps):
        for _ in range(steps):
            self.state = self.history.pop()


def preview_masks(matcher, drafts):
    masks = {0: matcher.allowed()}
    accepted = 0
    for j, token in enumerate(drafts):
        if not matcher.accept_token(int(token)):
            break
        masks[j + 1] = matcher.allowed()
        accepted += 1
    matcher.rollback(accepted)
    return masks


previous_path = Path(__file__).resolve().parents[1] / "deepinfer-dynamic-draft-budget" / "small-request-example.py"
with redirect_stdout(StringIO()):
    budget = runpy.run_path(str(previous_path))
golden, cache_before = budget["golden"], budget["cache_before"]
committed_before = budget["committed_before"]
assert golden == 2 and cache_before == 6 and len(committed_before) == 7

# New teaching boundary logits (log of these positive weights), force-topk=3,
# temperature=1, top_p=1, ordinary top_k=0. Column order is explicitly supplied.
draft_weights = np.array([[0.04, 0.12, 0.07, 0.50, 0.20, 0.07],
                          [0.13, 0.50, 0.10, 0.07, 0.12, 0.08],
                          [0.09, 0.07, 0.11, 0.13, 0.50, 0.10]])
draft_maps = np.array([[4, 3, 1], [0, 4, 1], [3, 2, 4]])
q_probs = np.stack([topk_space(w, ids) for w, ids in zip(draft_weights, draft_maps)])
draft_local = np.array([draw(p, u) for p, u in zip(q_probs, [0.3, 0.5, 0.5])])
drafts = draft_maps[np.arange(3), draft_local]
np.testing.assert_array_equal(drafts, budget["drafts"])
np.testing.assert_array_equal(draft_local, [1, 2, 2])

matcher = ToyMatcher()
masks = preview_masks(matcher, drafts)
assert masks == {0: {2, 3}, 1: {4, 5}}
assert matcher.state == "S0" and not matcher.history
bitmasks = {step: sum(1 << t for t in allowed) for step, allowed in masks.items()}
assert bitmasks == {0: 12, 1: 48}

# Reuse the earlier target boundary except row1: make unconstrained top3 unique.
target_weights = budget["previous"]["target"].copy()
target_weights[1] = [0.4, 0.12, 0.1, 0.08, 0.2, 0.1]
target_maps = np.array([[2, 3, 0], [5, 4, 0], [4, 3, 1], [4, 0, 1]])
target_probs = np.stack([topk_space(w, ids, masks.get(i))
                         for i, (w, ids) in enumerate(zip(target_weights, target_maps))])
np.testing.assert_allclose(target_probs[:2], [[7 / 13, 6 / 13, 0], [1 / 3, 2 / 3, 0]])
assert 5 not in np.argsort(-target_weights[1])[:3]  # Topk before SO could lose EOS.
assert target_probs[1, 0] > 0  # Actual order: SO before force-topk keeps EOS.

aligned, target_local = zip(*(align_draft(ids, p, target_maps[i], int(drafts[i]))
                            for i, (ids, p) in enumerate(zip(draft_maps, q_probs))))
aligned = np.stack(aligned)
np.testing.assert_array_equal(target_local, [1, -1, 0])
np.testing.assert_allclose(aligned[1], [0, 0.16, 0.13 / 0.75])
assert aligned[1].sum() < 1  # Missing Q mass must not be renormalized onto target space.
# The masked draft ID may instead survive as a -inf padding column: P[d]=0.
q_with_padding, padded_local = align_draft(draft_maps[1], q_probs[1], [5, 4, 1], 1)
assert padded_local == 2 and target_probs[1, padded_local] / q_with_padding[padded_local] == 0
alpha = np.exp(-5e-5)
residual = np.maximum(target_probs[:3] - alpha * aligned, 0)
np.testing.assert_allclose(residual[1], [1 / 3, 2 / 3 - alpha * 0.16, 0])
assert not np.allclose(np.maximum(target_probs[1] - alpha * aligned[1] / aligned[1].sum(), 0), residual[1])


def gpu_protocol(tokens, raw_accept, q):
    accepted = []
    for step in range(q - 1):
        if not raw_accept[step]:
            return accepted, step, int(tokens[step])
        accepted.append(int(tokens[step]))
    return accepted, q - 1, int(tokens[q - 1])


def cpu_commit(accepted, final, q, ignore_eos=False, remaining_outputs=None):
    proposed = accepted + [final]
    actual, reason = [], None
    for token in proposed:
        actual.append(token)
        if token == 5 and not ignore_eos:
            reason = "stop"
            break
        if remaining_outputs is not None and len(actual) == remaining_outputs:
            reason = "length"
            break
    logical_k = cache_before + len(actual)
    committed_len = len(committed_before) + len(actual)
    assert committed_len == logical_k + 1
    # Output builder limits payload to pushed_tokens_before_finish.
    payload = proposed[:len(actual)]
    assert payload == actual
    return actual, reason, cache_before + q, logical_k, committed_len


def run(q):
    tokens, decisions, ratios = [], [], []
    for row in range(q):
        p = target_probs[row]
        if row == q - 1:
            token = int(target_maps[row, draw(p, 0.2)])  # Fresh row.
        else:
            local = target_local[row]
            ratio = min(1.0, p[local] / aligned[row, local]) if local >= 0 else 0.0
            ratios.append(ratio)
            ok = [0.6, 0.7, 0.1][row] < ratio
            decisions.append(ok)
            token = int(drafts[row]) if ok else int(target_maps[row, draw(residual[row], 0.2)])
        tokens.append(token)
    accepted, final_row, final = gpu_protocol(tokens, decisions, q)
    gpu_emit = accepted + [final]
    stop_hit = 5 in gpu_emit
    confidence_after_stop = np.where(stop_hit, 0, [0.8, 0.25, 0.9])
    result = cpu_commit(accepted, final, q)
    return tokens, decisions, ratios, final_row, gpu_emit, confidence_after_stop, result


short = run(int(budget["gpu_q"][0]))
long = run(4)
assert short[1] == [True] and long[1] == [True, False, True]
assert short[4] == long[4] == [3, 5]
assert short[6] == ([3, 5], "stop", 8, 8, 9)
assert long[6] == ([3, 5], "stop", 10, 8, 9)
assert short[3] == long[3] == 1
np.testing.assert_array_equal(short[5], [0, 0, 0])
fresh_eos_probability = target_probs[1, 0]
reject_eos_probability = residual[1, 0] / residual[1].sum()
assert reject_eos_probability > fresh_eos_probability

# A separate legal draft branch [3,EOS,4] is given all accepted, with bonus0.
# EOS wrapper accepts trailing tokens and uses a full mask after EOS; CPU truncates.
post_eos_masks = preview_masks(ToyMatcher(), [3, 5, 4])
assert post_eos_masks[2] == post_eos_masks[3] == set(range(6))
accepted, step, final = gpu_protocol([3, 5, 4, 0], [True, True, True], 4)
assert step == 3 and accepted == [3, 5, 4] and final == 0
accepted_eos = cpu_commit(accepted, final, 4)
assert accepted_eos == ([3, 5], "stop", 10, 8, 9)
assert cpu_commit(accepted, final, 4, ignore_eos=True) == ([3, 5, 4, 0], None, 10, 10, 11)
assert cpu_commit([3], 5, 2, remaining_outputs=1) == ([3], "length", 8, 7, 8)

# EOS in a dead row after first rejection does not set emitted_stop_token.
accepted_dead, _, final_dead = gpu_protocol([3, 4, 5, 0], [True, False, True], 4)
assert 5 not in accepted_dead + [final_dead]
# With ignore_eos, the preparation's stop slots are [-1,-1], not [5,-1].
assert not any(t in [-1, -1] for t in [3, 5])

np.set_printoptions(precision=9, suppress=True)
for name, value in (
    ("draft_maps_local_ids_vocab_ids", (draft_maps, draft_local, drafts)),
    ("saved_Q_in_draft_space", q_probs), ("SO_preview_masks_and_words", (masks, bitmasks)),
    ("target_maps_and_P", (target_maps, target_probs)),
    ("aligned_Q_and_target_local_ids", (aligned, target_local)),
    ("row1_residual_and_EOS_fresh_vs_reject_probability", (residual[1], fresh_eos_probability, reject_eos_probability)),
    ("q2_tokens_decisions_ratios_finalrow_emit_confidence_commit", short),
    ("q4_tokens_decisions_ratios_finalrow_emit_confidence_commit", long),
    ("accepted_EOS_branch_commit", accepted_eos),
):
    print(f"{name}:\n{value}")
print("PASS: request continuation, SO preview/rollback and row masks, sparse vocabulary alignment, acceptance/rejection/fresh, EOS and length commit/KV/payload.")
