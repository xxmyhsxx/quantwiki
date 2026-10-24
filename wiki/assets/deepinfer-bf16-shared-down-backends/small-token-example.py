"""CPU teaching for pinned BF16 shared down dispatch and linear-combination ABI.

Continue A5 with BF16 intermediate activation, not prior FP8 restored values.
Given CPU SwiGLU references/short exact dot products are NOT MMA observations.
The FP32-product-plus-C reference is hypothetical: it is not cuBLASLt output,
and the pin's BF16 + FAST_TF32 descriptor is absent from the archived type table.
No PyTorch, CUDA, native TMA, heuristic query or actual runtime branch execution.
"""

from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
import runpy

import numpy as np


with redirect_stdout(StringIO()):
    prior = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                               'deepinfer-mega-moe-swiglu-numerics' / 'small-token-example.py'))
bf16 = prior['bf16_rne']
old, traces = prior['old'], prior['traces']


def choose_dispatch(m=1, n=4, k=2, deterministic=False, sms=148,
                    physical_sms=148, epilogue_alpha=1., arch_major=10):
    # This is the host decision, not a claim of successful library execution.
    if m == 0 or n == 0 or k == 0:
        return 'early-return'
    if not deterministic and sms == physical_sms and epilogue_alpha is not None:
        return 'attempt-cuBLASLt'
    if arch_major in (9, 10):
        return f'custom-SM{arch_major}0'
    return 'unsupported-custom-arch'


for det, full, simple in product([False, True], repeat=3):
    selected = choose_dispatch(deterministic=det, sms=148 if full else 132,
                               epilogue_alpha=1. if simple else None)
    assert (selected == 'attempt-cuBLASLt') == (not det and full and simple)
assert choose_dispatch(k=0) == choose_dispatch(m=0) == 'early-return'
assert choose_dispatch(sms=132) == 'custom-SM100'
assert choose_dispatch(deterministic=True) == 'custom-SM100'
print('dispatch truth table: 3 conditions -> attempt; zero shape/K -> early return')


def add32(a, b):
    return (np.asarray(a, np.float32) + np.asarray(b, np.float32)).astype(np.float32)


def reduce32(values):
    out = np.zeros_like(values[0], dtype=np.float32)
    for value in values:
        out = add32(out, value)
    return out


np.set_printoptions(precision=9, suppress=True)
weights = {'shared': old['shared_w2'], 'expert1': old['w2'][1], 'expert3': old['w2'][3]}
states = {}
for label in ['shared', 'expert1', 'expert3']:
    h_bf16 = bf16(traces[label]['state']['h'])
    # Exact for these two-channel binary fractions and 0/+1/-1 weights.
    z64 = np.asarray(weights[label], float) @ h_bf16.astype(float)
    z32 = z64.astype(np.float32)
    np.testing.assert_array_equal(z64, z32.astype(float))
    states[label] = dict(h=h_bf16, z32=z32, slot=bf16(z32))
    print(label, 'BF16 h=', h_bf16, '; exact short down32=', z32,
          '; BF16 slot=', states[label]['slot'])

routed = [states['expert1']['slot'], states['expert3']['slot']]
c_before = bf16(reduce32(routed))  # Prescribed routed-only BF16 accumulator.
shared32 = states['shared']['z32']
shared_bf16 = states['shared']['slot']
tma_exact_sum = c_before.astype(float) + shared_bf16.astype(float)
tma_reference = bf16(tma_exact_sum.astype(np.float32))
fp32_combo_reference = bf16(add32(shared32, c_before))
np.testing.assert_array_equal(tma_exact_sum, tma_exact_sum.astype(np.float32).astype(float))
np.testing.assert_array_equal(tma_reference, fp32_combo_reference)
fused_mega_reference = bf16(reduce32([shared_bf16, *routed]))
np.testing.assert_array_equal(c_before, [-1.3125, -1.6015625, 2.34375, .58203125])
np.testing.assert_array_equal(tma_reference, [-1., -1.9765625, 2.34375, .515625])
np.testing.assert_array_equal(fused_mega_reference, [-1.0078125, -1.984375, 2.34375, .515625])
print('A5 BF16 routed-only C=', c_before)
print('A5 custom TMA reference=', tma_reference,
      '; hypothetical FP32 product+C reference=', fp32_combo_reference)
print('A5 BF16 fused Mega reference=', fused_mega_reference)

# C/D alias and pre-copy model. Real ReplicatedLinear out_acc returns same storage.
d_alias = c_before.copy()
c_alias = d_alias.view()
assert np.shares_memory(d_alias, c_alias)
snapshot = c_alias.copy()
d_alias[:] = bf16(add32(shared32, snapshot))
np.testing.assert_array_equal(d_alias, fp32_combo_reference)
c_separate, d_separate = c_before.copy(), np.full_like(c_before, 99.)
d_separate[:] = c_separate  # Host early_return copies distinct C before compute.
np.testing.assert_array_equal(d_separate, c_separate)
np.testing.assert_array_equal(c_separate, c_before)

# Row-major X @ W.T + C is passed as column-major W @ X.T + C.T.
x = np.array([[1., 2.]], np.float32)
w = np.array([[3., 4.], [5., 6.]], np.float32)
c = np.array([[10., 20.]], np.float32)
library_a = w.ravel().reshape((2, 2), order='F')
library_b = x.ravel().reshape((2, 1), order='F')
for alpha, has_c in [(1., True), (2., True), (1., False)]:
    beta = 1. if has_c else 0.
    expected = alpha * (x @ w.T) + beta * c
    column_d = alpha * (library_a.T @ library_b) + beta * c.T
    np.testing.assert_array_equal(column_d.T, expected)
np.testing.assert_array_equal((x @ w.T) + c, [[21., 37.]])
assert 2. * (x @ w.T)[0, 0] + c[0, 0] == 32.
assert 2. * ((x @ w.T)[0, 0] + c[0, 0]) == 42.  # Wrong: alpha must not scale C.
print('column-major operand swap: alpha1/beta1 -> [21,37]; alpha2 first output32, not42')

# Independent given accumulator, obtainable from exact BF16 operands.
# (1 * 1) + (2^-9 * 1) = 1.001953125; this is NOT an A5 observation.
given_product = np.float32(1. + 2. ** -9)
given_c = np.float32(-1.)
assert bf16([1., 2. ** -9]).tolist() == [1., 2. ** -9]
product_slot = bf16(given_product)
native_exact_sum = np.float64(product_slot) + np.float64(given_c)
assert native_exact_sum == 0.  # No ambiguity in final TMA rounding for this probe.
custom_probe = bf16(native_exact_sum)
late_cast_reference = bf16(add32(given_product, given_c))
assert custom_probe == 0. and late_cast_reference == 2. ** -9
print('given BF16 dot: product=', given_product, '; early BF16 product=', product_slot,
      '; TMA reference=', custom_probe, '; hypothetical later cast=', late_cast_reference)

# Compatibility statement is separate from the dispatch truth table.
assert choose_dispatch() == 'attempt-cuBLASLt'
print('Compatibility: archived regular-layout table lists BF16 with 32F/PEDANTIC;')
print('the pin requests FAST_TF32. No library acceptance/result is asserted.')
print('PASS: A5 BF16 continuation, dispatch conditions, C/D alias and alpha/beta ABI references')
