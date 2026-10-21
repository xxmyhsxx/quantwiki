"""CPU teaching: fixed A5 contributions across Mega, DeepEP and out_acc.

Given per-expert BF16 contributions isolate combine from differing GEMMs and
external TileKernels. Normal finite values only; no native TMA, BF16 intrinsics,
hardware reduction, topology, CUDA streams or runtime branch toggling.
TMA addition is represented by BF16 RNE for teaching; the reported out_acc A5
and cancellation probes have exactly representable final sums and do not test
native TMA tie/subnormal behavior. The unshared branch needs valid initialization.
"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy

import numpy as np


with redirect_stdout(StringIO()):
    previous = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  'deepinfer-mega-moe-down-combine-numerics' / 'small-token-example.py'))
bf16 = previous['bf16']


def fp32_reduce(contributions):
    total = np.zeros_like(np.asarray(contributions[0], np.float32))
    for value in contributions:
        total = (total + np.asarray(value, np.float32)).astype(np.float32)
    return total


def helper_reduce(contributions, biases=()):
    """Finite teaching model of combine_utils: bypass if no bias and <=2."""
    assert contributions
    if not biases and len(contributions) <= 2:
        first = np.asarray(contributions[0], np.float32)
        second = np.asarray(contributions[1], np.float32) if len(contributions) == 2 else np.zeros_like(first)
        # Exact sum of two BF16 numbers in FP64, then BF16 RN via this codec.
        # Selected probes remain in a range exactly representable in FP32.
        return bf16((first.astype(float) + second.astype(float)).astype(np.float32))
    return bf16(fp32_reduce([*biases, *contributions]))


def group_partials(records, key):
    """Keep the HIGHEST original top-k slot as group representative (bfind)."""
    groups = {}
    for slot, owner, value in records:
        groups.setdefault(key(owner), []).append((slot, owner, value))
    result = []
    for members in groups.values():
        members.sort(key=lambda record: record[0])
        values = [member[2] for member in members]
        partial = values[0].copy() if len(values) == 1 else helper_reduce(values)
        slot, owner, _ = members[-1]
        result.append((slot, owner, partial))
    return sorted(result, key=lambda record: record[0])


def segmented(routed, owners, shared=None, multiple=True, domains=None):
    records = [(slot, owner, bf16(value)) for slot, (owner, value) in enumerate(zip(owners, routed)) if owner >= 0]
    assert records
    if multiple:
        records = group_partials(records, lambda owner: owner)
        if domains is not None:
            records = group_partials(records, lambda owner: domains[owner])
    biases = () if shared is None else (bf16(shared),)
    return helper_reduce([record[2] for record in records], biases), records


def mega(routed, shared):
    return bf16(fp32_reduce([bf16(shared), *(bf16(value) for value in routed)]))


def out_acc(routed, shared_product32):
    # Mega without shared first materializes routed-only BF16 output.
    routed_out = bf16(fp32_reduce([bf16(value) for value in routed]))
    # SM100 Identity epilogue casts the shared product before TMA reduce-add.
    shared_bf16 = bf16(shared_product32)
    exact_final = routed_out.astype(float) + shared_bf16.astype(float)
    return bf16(exact_final.astype(np.float32)), routed_out, shared_bf16, exact_final


np.set_printoptions(precision=9, suppress=True)
slots = previous['slots']
routed = [slots['expert1'], slots['expert3']]
shared = slots['shared']
fused = mega(routed, shared)
split_single, records = segmented(routed, [1, 3], shared)
split_no_multi, _ = segmented(routed, [1, 3], shared, multiple=False)
split_hybrid, _ = segmented(routed, [1, 3], shared, domains={1: 0, 3: 1})
outside, routed_out, shared_product, exact_final = out_acc(routed, previous['traces']['shared']['down32'])
for value in [split_single, split_no_multi, split_hybrid, outside]:
    np.testing.assert_array_equal(value, fused)
np.testing.assert_array_equal(exact_final, outside.astype(float))
np.testing.assert_array_equal(fused, previous['final'])
assert [(record[0], record[1]) for record in records] == [(0, 1), (1, 3)]
print('A5 shared=', shared, '; routed-only BF16=', routed_out)
print('A5 fixed-input results: Mega = DeepEP = out_acc =', fused)

# Independent near-cancellation probe with BF16 contributions, not measured A5.
s = np.array([-1.], np.float32)
r = [np.array([1.], np.float32), np.array([2. ** -9], np.float32)]
flat = mega(r, s)
different_owners, _ = segmented(r, [1, 3], s)
# Enlarged physical pool E8/EP4 permits two different logical experts at owner1.
same_owner, _ = segmented(r, [1, 1], s)
no_multi, _ = segmented(r, [1, 1], s, multiple=False)
same_domain, _ = segmented(r, [0, 1], s, domains={0: 0, 1: 0})
unfused, route_probe, shared_probe, exact_probe_sum = out_acc(r, s)
assert flat[0] == different_owners[0] == no_multi[0] == 2. ** -9
assert same_owner[0] == same_domain[0] == unfused[0] == 0.
assert exact_probe_sum[0] == 0.  # Final TMA addition is exact in this probe.
print('near cancellation: flat/different-owner/no-multi=', flat,
      '; same-owner/same-domain/out_acc=', same_owner)
print('  routed subtotal before/after BF16=', fp32_reduce(r), route_probe)

# A group is represented by its LAST matching top-k lane, not first or rank ID.
order_r = [np.array([0.], np.float32), np.array([-2. ** 24], np.float32), np.array([1.], np.float32)]
order_s = np.array([2. ** 24], np.float32)
ordered, records = segmented(order_r, [0, 1, 0], order_s)
assert [(v[0], v[1]) for v in records] == [(1, 1), (2, 0)]
wrong_first_representative = helper_reduce([records[1][2], records[0][2]], (order_s,))
assert ordered[0] == 1. and wrong_first_representative[0] == 0.
print('last-lane dedup order=', [(v[0], v[1]) for v in records],
      '; actual-order teaching=', ordered, '; wrong first-lane order=', wrong_first_representative)

# Grouping can also improve this particular sum. More boundaries do not imply
# universally larger error: the FP32 flat order loses the middle unit here.
group_r = [np.array([2. ** 24], np.float32), np.array([1.], np.float32), np.array([-2. ** 24], np.float32)]
group_s = np.array([0.], np.float32)
grouped, _ = segmented(group_r, [0, 1, 0], group_s)
assert mega(group_r, group_s)[0] == 0. and grouped[0] == 1.
print('independent grouping can help: flat=', mega(group_r, group_s), '; grouped=', grouped)

# out_acc does not keep a full FP32 shared product through the final add.
given_shared32 = np.array([1.0039], np.float32)
negative_route = [np.array([-1.], np.float32)]
rounded_shared_result, _, _, exact_sum = out_acc(negative_route, given_shared32)
hypothetical_fp32_shared = bf16(given_shared32 - np.float32(1.))
assert rounded_shared_result[0] == 0. and hypothetical_fp32_shared[0] > .0038
assert exact_sum[0] == 0.
print('prescribed shared product: actual boundary=', rounded_shared_result,
      '; hypothetical FP32 shared add=', hypothetical_fp32_shared)

# Bias disables the BF16 two-input bypass. A zero bias also selects FP32 path.
np.testing.assert_array_equal(helper_reduce(r), helper_reduce(r, (np.array([0.], np.float32),)))
print('PASS: fixed A5 equality, multi-stage BF16 loss, last-lane order and out_acc boundaries')
