"""CPU teaching continuation of A5: down error propagation and combine rounding.

Reuses prescribed accumulators, host exp reference and finite codecs from the
SwiGLU example. Exact toy dot products are NOT a simulation of tcgen05 MMA.
Independent probes change prescribed weights/outputs and are not checkpoints.
No PyTorch/CUDA/native collectives, hardware timing or model-quality experiment.
"""

from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
from pathlib import Path
import runpy

import numpy as np


with redirect_stdout(StringIO()):
    previous = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  'deepinfer-mega-moe-swiglu-numerics' / 'small-token-example.py'))
bf16 = previous['bf16_rne']
traces, old = previous['traces'], previous['old']
order = ['shared', 'expert1', 'expert3']
weights = {'shared': old['shared_w2'], 'expert1': old['w2'][1], 'expert3': old['w2'][3]}


def combine(slots, slot_order):
    reduced = np.zeros_like(np.asarray(slots[slot_order[0]], dtype=np.float32))
    steps = []
    for label in slot_order:
        reduced = (reduced + np.asarray(slots[label], dtype=np.float32)).astype(np.float32)
        steps.append(reduced.copy())
    return reduced, bf16(reduced), steps


np.set_printoptions(precision=9, suppress=True)
total_delta = np.zeros(4, dtype=float)
slots = {}
for label in order:
    t = traces[label]
    w = np.asarray(weights[label], dtype=float)  # [output, intermediate]
    h0 = t['reference']                          # FP64 clamped-function reference
    h32 = t['state']['h'].astype(float)         # prescribed CPU arithmetic
    hq = t['quant']['restored'].astype(float)   # decoded E4M3 times scale
    # In this example W == decoded W; no weight quantization is inserted.
    reference = w @ h0
    after_input = w @ hq
    from_arithmetic = w @ (h32 - h0)
    from_requant = w @ (hq - h32)
    np.testing.assert_allclose(after_input - reference, from_arithmetic + from_requant,
                               rtol=0., atol=1e-15)
    # Here binary fractions and 0/+1/-1 weights give exact short sums.
    np.testing.assert_array_equal(after_input, t['down32'].astype(float))
    np.testing.assert_array_equal(t['slot'], t['down32'])
    total_delta += after_input - reference
    slots[label] = t['slot']
    print(label, 'reference=', reference, '; after FP8=', after_input,
          '; input delta=', hq - h32)
    print('  through W: arithmetic=', from_arithmetic, '; requant=', from_requant)

sum32, final, steps = combine(slots, order)
np.testing.assert_array_equal(final, previous['output_bf16'])
np.testing.assert_array_equal(final, sum32)
for permutation in permutations(order):
    permuted32, permuted_final, _ = combine(slots, permutation)
    np.testing.assert_array_equal(permuted32, sum32)
    np.testing.assert_array_equal(permuted_final, final)
np.testing.assert_allclose(final.astype(float) - old['output'][0], total_delta,
                           rtol=0., atol=1e-15)
print('A5 shared->slot0->slot1 steps=', steps)
print('A5 final=', final, '; delta from original FP64=', total_delta)

# Independent direction probe: equal-sized channel errors can amplify or cancel.
delta_h = np.array([1. / 64., -1. / 64.])
direction_w = np.array([[8., -8.], [1., 1.]])
np.testing.assert_array_equal(direction_w @ delta_h, [.25, 0.])
print('direction probe=', direction_w @ delta_h)

# Independent representation probe, not a claim about an exporter/scale picker.
# Prescribe ideal down row [1.1,1] and decoded row [1,1] (valid E2M1/SF=1).
h0 = traces['expert1']['reference']
hq = traces['expert1']['quant']['restored'].astype(float)
w0, wq = np.array([1.1, 1.]), np.array([1., 1.])
dh, dw = hq - h0, wq - w0
terms = np.array([w0 @ dh, dw @ h0, dw @ dh])
np.testing.assert_allclose(wq @ hq - w0 @ h0, terms.sum(), rtol=0., atol=1e-15)
print('prescribed W-error probe: W*dh, dW*h, dW*dh=', terms,
      '; total=', terms.sum())

# A5 restored expert1 input, independent down row [3,.5], valid E2M1/SF=1.
# The exact short dot is halfway between adjacent BF16 values near 2.18.
down_probe = np.float32(np.array([3., .5]) @ hq)
assert float(down_probe) == 2.1796875
assert float(bf16(down_probe)) == 2.1875
print('down slot midpoint=', down_probe, '->', bf16(down_probe),
      '; delta=', float(bf16(down_probe) - down_probe))

# Per-expert BF16 loss cannot be repaired by later FP32 cancellation.
prescribed_z32 = {'shared': np.array([0.], np.float32),
                  'expert1': np.array([1.0039], np.float32),
                  'expert3': np.array([-1.], np.float32)}
rounded_slots = {k: bf16(v) for k, v in prescribed_z32.items()}
_, lost_result, _ = combine(rounded_slots, order)
_, late_round_only, _ = combine(prescribed_z32, order)
assert lost_result[0] == 0. and late_round_only[0] > .0038
print('prescribed z32, early slots vs final-only rounding=', lost_result, late_round_only)

# BF16 inputs are widened, not BF16-accumulated. These three add exactly in FP32.
small_slots = {'shared': np.array([1.], np.float32),
               'expert1': np.array([2. ** -8], np.float32),
               'expert3': np.array([2. ** -8], np.float32)}
small32, small_final, _ = combine(small_slots, order)
wrong_bf16_each_add = np.array([0.], np.float32)
for label in order:
    wrong_bf16_each_add = bf16(wrong_bf16_each_add + small_slots[label])
assert small32[0] == small_final[0] == 1.0078125
assert wrong_bf16_each_add[0] == 1.
print('FP32 accumulation vs erroneous BF16 per add=', small_final, wrong_bf16_each_add)

# Final BF16 RNE alone discards a midpoint. No earlier loss in this probe.
final_slots = dict(small_slots)
final_slots['expert3'] = np.array([0.], np.float32)
final32, final_bf16, _ = combine(final_slots, order)
assert final32[0] == 1.00390625 and final_bf16[0] == 1.
print('final-only BF16 midpoint=', final32, '->', final_bf16)

# Independent large-dynamic-range BF16 slots; not an A5 observed activation.
# This models the explicit RN adds in combine, NOT the internal MMA sum order.
large_slots = {'shared': np.array([2. ** 24], np.float32),
               'expert1': np.array([1.], np.float32),
               'expert3': np.array([-2. ** 24], np.float32)}
for value in large_slots.values():
    np.testing.assert_array_equal(bf16(value), value)
ordered32, ordered, ordered_steps = combine(large_slots, order)
reordered32, reordered, reordered_steps = combine(large_slots, ['shared', 'expert3', 'expert1'])
assert ordered32[0] == ordered[0] == 0.
assert reordered32[0] == reordered[0] == 1.
print('order probe: source order steps=', ordered_steps, '; reordered steps=', reordered_steps)
print('PASS: A5 error decomposition, amplification/cancellation, down slot and combine boundaries')
