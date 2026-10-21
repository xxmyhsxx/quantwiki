"""NumPy FP64 teaching for pinned DeepInfer CP/Attention-DP/EP row ownership.

Reuse A position5's prior mHC/expert arithmetic. Other rows/B and an orthogonal
router component are supplied teaching values. No upstream/PyTorch/checkpoint,
BF16/FP8, real dispatch/combine wire layout, TMA, GPU streams/graphs or performance.
Records below express source identity, not a native communication implementation.
"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy

import numpy as np


assets = Path(__file__).resolve().parents[1]
with redirect_stdout(StringIO()):
    previous = runpy.run_path(str(assets / "deepinfer-moe-execution" / "small-tensor-example.py"))
x = previous["x"].copy()
expert = previous["expert"]
normalize = previous["rms_norm"]
projection_for = previous["projection_for"]
w1 = dict(previous["w1"])
w2 = dict(previous["w2"])
w1[0] = projection_for(x, [.25, -.5, 1, .5])
w1[2] = projection_for(x, [-.25, .75, .5, 1.5])
w2[0] = np.array([[1, 0], [0, 1], [1, -1], [.5, .5]])
w2[2] = np.array([[0, 1], [1, 0], [1, 1], [-1, 1]])
u = np.array([x[1], -x[0], 0., 0.])
u /= np.linalg.norm(u)
assert abs(u @ x) < 1e-14
# Add a fixed component invisible to the old A5 input, giving B different routes.
router = previous["w_router"] + np.outer([4., 0., 6., 0.], u)
np.testing.assert_allclose(router @ x, previous["logits"], atol=1e-13)
bias = previous["bias"]


def groups(dp=2, cp=2, ep=4):
    world = dp * cp  # No extra Engram replicas in this example.
    assert world % ep == 0
    cp_groups = [list(range(d * cp, (d + 1) * cp)) for d in range(dp)]
    dp_groups = [[d * cp + c for d in range(dp)] for c in range(cp)]
    ep_groups = [list(range(start, start + ep)) for start in range(0, world, ep)]
    return cp_groups, dp_groups, ep_groups


cp_groups, dp_groups, ep_groups = groups()
assert cp_groups == [[0, 1], [2, 3]]
assert dp_groups == [[0, 2], [1, 3]] and ep_groups == [[0, 1, 2, 3]]


def owner_global(physical, group, num_physical):
    local_count = num_physical // len(group)
    owner_ep, local_expert = divmod(physical, local_count)
    return group[owner_ep], owner_ep, local_expert


ep2 = groups(ep=2)[2]
assert ep2 == [[0, 1], [2, 3]]
assert owner_global(3, ep2[0], 4) == (1, 1, 1)
assert owner_global(3, ep2[1], 4) == (3, 1, 1)


def row(request, position, hidden):
    return {"request": request, "position": position, "x": hidden.copy()}


a_rows = [row("A", p, normalize(x + .01 * (5 - p) * u)) for p in range(6)]
# Use the exact inherited value at A5 to avoid a second normalization roundoff.
a_rows[5] = row("A", 5, x)
b_rows = [row("B", p, normalize(x + (3 + .05 * p) * u)) for p in range(4)]
prefill_rows = [[a_rows[0], a_rows[1], None, None], a_rows[2:],
                [b_rows[0], b_rows[3]], [b_rows[1], b_rows[2]]]


def route(hidden):
    scores = np.sqrt(np.logaddexp(0., router @ hidden))
    selected = np.argsort(-(scores + bias), kind="stable")[:2]
    weights = 1.5 * scores[selected] / (scores[selected].sum() + 1e-20)
    return selected, weights


def shared(hidden):
    return expert(hidden, previous["shared_w1"], previous["shared_w2"])[-1]


def run_ep(local_rows, physical_map, num_physical):
    """Source-keyed arithmetic, deliberately returning in reversed owner order."""
    messages = [[] for _ in range(4)]
    selected_by_source = {}
    for source_ep, rows in enumerate(local_rows):
        for source_row, item in enumerate(rows):
            if item is None:  # Invalid mask: source pad generates no routed tasks.
                selected_by_source[source_ep, source_row] = ([-1, -1], [0., 0.])
                continue
            selected, weights = route(item["x"])
            selected_by_source[source_ep, source_row] = (selected, weights)
            for slot, (logical, weight) in enumerate(zip(selected, weights)):
                logical = int(logical)
                copies = physical_map[logical]
                duplicate = (source_ep + source_row * 23333) % len(copies)
                physical = copies[duplicate]
                owner, owner_ep, local_expert = owner_global(physical, ep_groups[0], num_physical)
                assert owner == owner_ep  # Only because the selected EP group is the full world.
                messages[owner].append({"source": source_ep, "row": source_row, "slot": slot,
                                        "logical": logical, "physical": physical,
                                        "local_expert": local_expert, "weight": weight,
                                        "item": item})

    slots = {}
    for owner_messages in reversed(messages):
        for msg in reversed(owner_messages):
            key = msg["source"], msg["row"], msg["slot"]
            assert key not in slots
            e = msg["logical"]
            slots[key] = expert(msg["item"]["x"], w1[e], w2[e], msg["weight"])[-1]
    outputs = [np.full((len(rows), 4), np.nan) for rows in local_rows]
    for source, rows in enumerate(local_rows):
        for index, item in enumerate(rows):
            if item is None:
                continue  # No claim that native pad/shared output is zero.
            outputs[source][index] = sum(slots[source, index, k] for k in range(2)) + shared(item["x"])
            selected, weights = selected_by_source[source, index]
            direct = sum(expert(item["x"], w1[int(e)], w2[int(e)], w)[-1]
                         for e, w in zip(selected, weights)) + shared(item["x"])
            np.testing.assert_allclose(outputs[source][index], direct, atol=1e-13)
    return outputs, messages, slots, selected_by_source


identity = {e: [e] for e in range(4)}
out, messages, slots, selections = run_ep(prefill_rows, identity, 4)
assert [len(rows) for rows in prefill_rows] == [4, 4, 2, 2]
assert [len(m) for m in messages] == [4, 6, 4, 6]
assert len(slots) == 20  # 10 valid source rows times top2; two A pads are excluded.
for source, rows in enumerate(prefill_rows):
    for index, item in enumerate(rows):
        if item is None:
            assert selections[source, index] == ([-1, -1], [0., 0.])
        else:
            wanted = [1, 3] if item["request"] == "A" else [2, 0]
            np.testing.assert_array_equal(selections[source, index][0], wanted)
np.testing.assert_allclose(out[1][3], previous["output"][0], atol=1e-13)
a5_records = [m for bucket in messages for m in bucket if (m["source"], m["row"]) == (1, 3)]
assert [(m["physical"], m["local_expert"]) for m in a5_records] == [(1, 0), (3, 0)]

# CP order is restored after all layers, independently for each engine.
restored_a = np.concatenate(out[:2])[[0, 1, 4, 5, 6, 7]]
restored_b = np.concatenate(out[2:])[[0, 2, 3, 1]]
assert np.isfinite(restored_a).all() and np.isfinite(restored_b).all()
for p in range(6):
    source, index = (0, p) if p < 2 else (1, p - 2)
    np.testing.assert_array_equal(restored_a[p], out[source][index])
# Dropping source rank aliases unrelated rows/requests; packed row*K+slot is not a global ID.
bad_slots = {(row_index, slot): value for (_, row_index, slot), value in slots.items()}
assert len(bad_slots) < len(slots)
bad_a0 = bad_slots[0, 0] + bad_slots[0, 1] + shared(a_rows[0]["x"])
assert not np.allclose(bad_a0, out[0][0])

# A6/A7 are next Decode inputs [2,3]; B20's input4 is separately supplied.
a_decode = [row("A", 6, x), row("A", 7, normalize(x + .02 * u))]
b_decode = [row("B", 20, b_rows[0]["x"])]
decode_rows = [a_decode, a_decode, b_decode, b_decode]
decode, decode_messages, decode_slots, _ = run_ep(decode_rows, identity, 4)
assert [len(m) for m in decode_messages] == [2, 4, 2, 4]
assert len(decode_slots) == 12
np.testing.assert_allclose(decode[0], decode[1])
np.testing.assert_allclose(decode[2], decode[3])
assert (0, 0, 0) in decode_slots and (1, 0, 0) in decode_slots
assert not np.allclose(decode[0] + decode[1], decode[0])
driver_commits = {0: "A", 2: "B"}  # Assignment only; no scheduler/model execution.
assert len(driver_commits) == 2

# Equal logical experts can reside at different physical slots without CP summation.
replicas = {e: [e, e + 4] for e in range(4)}
replicated, replica_messages, _, _ = run_ep(decode_rows, replicas, 8)
for a, b in zip(decode, replicated):
    np.testing.assert_allclose(a, b, atol=1e-13)
copies_for_a6 = sorted((m["source"], m["physical"], owner)
                      for owner, bucket in enumerate(replica_messages) for m in bucket
                      if m["row"] == 0 and m["logical"] == 1 and m["source"] in (0, 1))
assert copies_for_a6 == [(0, 1, 0), (1, 5, 2)]

# A rank with no routed tasks must still participate in the protocol, not skip a layer.
tokens_on_one_rank = [[a_rows[5]], [], [], []]
_, sparse_messages, _, _ = run_ep(tokens_on_one_rank, identity, 4)
assert [len(m) for m in sparse_messages] == [0, 1, 0, 1]
# This is only message arithmetic, not a claim that an empty runtime input is deployable.

np.set_printoptions(precision=6, suppress=True)
print("groups CP/DP/EP:", cp_groups, dp_groups, ep_groups)
print("prefill local row counts:", [len(rows) for rows in prefill_rows])
print("prefill expert task counts:", [len(m) for m in messages])
print("A5 source=(1,3), tasks:", [(m["physical"], m["local_expert"], m["slot"]) for m in a5_records])
print("A5 MoE output:", out[1][3])
print("Decode local rows / task counts:", [len(rows) for rows in decode_rows], [len(m) for m in decode_messages])
print("Decode A6 logical1 replicas (source,physical,owner):", copies_for_a6)
print("driver commits:", driver_commits)
print("PASS: group/global-owner coordinates, local masks, source-ranked reverse routing, A5 continuation, A/B isolation, CP restore, Decode copies without CP sum, replica placement; FP64 CPU teaching only.")
