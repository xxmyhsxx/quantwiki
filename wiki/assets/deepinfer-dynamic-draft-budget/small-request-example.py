"""CPU FP64 teaching arithmetic for pinned DeepInfer dynamic draft budgeting.

Continue the DSpark request, supplying a second request and synthetic timing data.
No upstream import, real confidence head, C++ scheduler, GPU kernel/stream,
BF16/FP32 rounding, device RNG, graph, real cache or performance is reproduced.
"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy

import numpy as np


def ranked_prefixes(cumulative):
    """Descending score; ties use sequence then position, as GPU flat indices."""
    return sorted(((float(rate), s, j) for s, row in enumerate(cumulative)
                   for j, rate in enumerate(row)), key=lambda x: (-x[0], x[1], x[2]))


def allocate(total_q, cumulative):
    n_seq, nextn = cumulative.shape
    assert n_seq <= total_q <= n_seq * (nextn + 1)
    winners = ranked_prefixes(cumulative)[:total_q - n_seq]
    q = np.ones(n_seq, dtype=int)
    for _, s, _ in winners:
        q[s] += 1
    # Each allocation must be a contiguous prefix, including all ties.
    for s in range(n_seq):
        assert sorted(j for _, seq, j in winners if seq == s) == list(range(q[s] - 1))
    assert q.sum() == total_q
    return q


def choose_total(cumulative, curve, slope_ms, sampler_ms):
    """MTPVarlen's enumerated expected-progress / estimated-time objective."""
    n_seq = len(cumulative)
    expected, total_q = float(n_seq), n_seq
    best_score, best_q, rows = 0.0, None, []
    for extra in [None, *ranked_prefixes(cumulative)]:
        if extra is not None:
            expected += extra[0]
            total_q += 1
        fits = [(size, ms) for size, ms in curve if size >= total_q]
        if not fits:
            continue
        graph_size, baseline_ms = fits[0]
        estimated_ms = baseline_ms + max(0.0, slope_ms) * graph_size + sampler_ms
        score = expected / estimated_ms
        rows.append((total_q, graph_size, expected, estimated_ms, score))
        if score > best_score:  # Strict > retains the earlier/smaller q on a tie.
            best_score, best_q = score, total_q
    assert best_q is not None
    return best_q, np.array(rows)


def budget_rates(accept_rates, prev_accept_rates, schedule_cnt, process_cnt):
    assert process_cnt <= schedule_cnt <= process_cnt + 1
    return prev_accept_rates if schedule_cnt == process_cnt else accept_rates


previous_path = Path(__file__).resolve().parents[1] / "deepinfer-dspark-speculative-decoding" / "small-request-example.py"
with redirect_stdout(StringIO()):
    previous = runpy.run_path(str(previous_path))
golden, drafts = previous["golden"], previous["drafts"]
cache_before, committed_before = previous["cache_before"], previous["committed_before"]
assert golden == 2 and list(drafts) == [3, 1, 4]
assert cache_before == 6 and len(committed_before) == 7

# Rows A/B, columns draft depths 1..3; older data chooses the total budget.
older_confidence = np.array([[0.9, 0.8, 0.7], [0.8, 0.75, 0.5]])
older_rates = np.cumprod(older_confidence, axis=1)
latest_confidence = np.stack([previous["confidence"], [0.9, 0.8, 0.6]])
latest_rates = np.cumprod(latest_confidence, axis=1)
np.testing.assert_allclose(latest_rates, [[0.8, 0.2, 0.18], [0.9, 0.72, 0.432]])

# Both CPU counter states select the same t-2 history for total_q.
np.testing.assert_array_equal(budget_rates(latest_rates, older_rates, 7, 7), older_rates)
np.testing.assert_array_equal(budget_rates(older_rates, older_rates * 0.5, 7, 6), older_rates)

# Synthetic milliseconds, not benchmark measurements. Padding causes cost steps.
curve = [(2, 1.0), (4, 1.3), (5, 1.4), (8, 2.4)]
total_q, objectives = choose_total(older_rates, curve, slope_ms=0.02, sampler_ms=0.1)
assert total_q == 5
np.testing.assert_allclose(objectives[3, 2], 4.42)
np.testing.assert_allclose(objectives[3, 3:], [1.6, 2.7625])
assert objectives[-1, -1] < objectives[3, -1]  # Verifying all 6 candidates loses here.

# ZOS CPU is still one result behind: its latest host rates are older_rates.
cpu_q = allocate(total_q, older_rates)
np.testing.assert_array_equal(cpu_q, [3, 2])

# Previous GPU batch order was B,A; current batch is A,B.
gpu_previous_confidence = latest_confidence[[1, 0]]
remap = np.array([1, 0])
mapped_confidence = gpu_previous_confidence[remap]
gpu_q = allocate(total_q, np.cumprod(mapped_confidence, axis=1))
np.testing.assert_array_equal(gpu_q, [2, 3])
assert gpu_q.sum() == cpu_q.sum() == total_q
np.testing.assert_array_equal(allocate(total_q, latest_rates), gpu_q)  # Paired/non-ZOS CPU.

# Latest third-position confidence cannot rescue a weak second-position prefix.
changed = latest_confidence.copy()
changed[0, 2] = 1.0
np.testing.assert_array_equal(allocate(total_q, np.cumprod(changed, axis=1)), gpu_q)

# CUDA rank-counting semantics equal sorted allocation, including stable ties.
flat = latest_rates.ravel()
ranks = np.array([sum(x > value or (x == value and j < i) for j, x in enumerate(flat))
                  for i, value in enumerate(flat)])
rank_q = 1 + (ranks.reshape(latest_rates.shape) < total_q - 2).sum(axis=1)
np.testing.assert_array_equal(rank_q, gpu_q)
np.testing.assert_array_equal(allocate(5, np.ones((2, 3))), [4, 1])
np.testing.assert_array_equal(allocate(2, latest_rates), [1, 1])
np.testing.assert_array_equal(allocate(8, latest_rates), [4, 4])

# remap=-1 means zero confidence, not a hard q=1 cap when budget exhausts positives.
fresh_cumulative = np.vstack([latest_rates[0], np.zeros(3)])
np.testing.assert_array_equal(allocate(6, fresh_cumulative), [4, 2])
# An empty performance curve bypasses the objective and verifies all stored drafts.
empty_curve_q = 1 + np.array([len(drafts), len(drafts)])
np.testing.assert_array_equal(empty_curve_q, [4, 4])

# Previous step's CPU in-flight accounting reserved N+1, even if actual q was shorter.
# The A start is the same cache6 boundary; optimistic base8 - N3 + prev_accept1 = 6.
nextn = len(drafts)
optimistic_base = np.array([8, 20])
previous_accepted_gpu = np.array([2, 1])  # Previous B,A order, not current acceptance.
cpu_k_before_correction = optimistic_base + cpu_q
corrected_k = optimistic_base + gpu_q - nextn + previous_accepted_gpu[remap]
np.testing.assert_array_equal(corrected_k, [8, 22])
assert corrected_k[0] - gpu_q[0] == cache_before
assert cpu_k_before_correction[0] == 11

# Current A gets q=2: main inputs [anchor2,draft3], first candidate verify + fresh row.
candidate_count = int(gpu_q[0] - 1)
main_inputs = np.concatenate(([golden], drafts[:candidate_count]))
np.testing.assert_array_equal(main_inputs, [2, 3])
target = previous["target"][:gpu_q[0]]
acceptance = min(1.0, target[0, drafts[0]] / previous["saved_q"][0, drafts[0]])
assert previous["accept_u"][0] < acceptance
current_accepted = 1
final_id = previous["draw"](target[-1], 0.2)  # Fresh P2, not the prior rejection residual.
emitted = [int(drafts[0]), final_id]
assert emitted == [3, 0]
computed_length = cache_before + int(gpu_q[0])
valid_cache = cache_before + current_accepted + 1
committed_after = committed_before + emitted
assert computed_length == valid_cache == 8 and len(committed_after) == 9

np.set_printoptions(precision=6, suppress=True)
for name, value in (
    ("older_confidence_and_prefix_rates", (older_confidence, older_rates)),
    ("latest_confidence_and_prefix_rates", (latest_confidence, latest_rates)),
    ("Q_graph_expected_ms_throughput", objectives),
    ("total_q_cpu_q_gpu_q", (total_q, cpu_q, gpu_q)),
    ("remap_and_corrected_k", (remap, corrected_k)),
    ("current_A_input_and_acceptance", (main_inputs, acceptance)),
    ("current_A_emitted_cache_committed", (emitted, valid_cache, len(committed_after))),
):
    print(f"{name}:\n{value}")
print("PASS: two-age CPU budget, graph-cost objective, remapped GPU allocation, prefix/ties/fresh cases, KV correction and request continuation.")
