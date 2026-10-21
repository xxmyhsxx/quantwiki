"""CPU teaching of the pinned Mega MoE FP4 storage/type/scale contract.

Prescribed codes and exactly representable FP8 activation values test byte and
coordinate relationships, not checkpoint quantization. SMEM below is conceptual
pre-bank-swizzle storage. No TMA, real descriptor, MMA, BF16 epilogue, native
barrier, GPU or numerical/performance reproduction is performed.
"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy

import numpy as np


MAGNITUDE = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])


def decode(code):
    c = np.asarray(code, dtype=np.uint8)
    return np.where((c & 8) != 0, -MAGNITUDE[c & 7], MAGNITUDE[c & 7])


def pack(code):
    return (code[..., ::2] | code[..., 1::2] << 4).astype(np.uint8)


def unpack(byte):
    out = np.empty((*byte.shape[:-1], byte.shape[-1] * 2), dtype=np.uint8)
    out[..., ::2], out[..., 1::2] = byte & 15, byte >> 4
    return out


def pack_sf(e):
    return sum(e[..., i].astype(np.uint32) << (8 * i) for i in range(4))


def unpack_sf(word):
    return np.stack([(word >> (8 * i)) & 255 for i in range(4)], axis=-1).astype(int)


def interleave_order(n):
    # mega/_interleave_weights default gran=8: gate8, up8, ...
    f = n // 2
    return np.stack([np.arange(f).reshape(-1, 8),
                     np.arange(f, n).reshape(-1, 8)], axis=1).reshape(-1)


def sf_row(n):
    return (n & ~127) + (n & 31) * 4 + ((n >> 5) & 3)


E, N, K = 1, 256, 128
codes = ((np.arange(N)[:, None] + np.arange(K)[None, :] + 2) % 16).astype(np.uint8)[None]
weights_gmem = pack(codes)
assert weights_gmem.shape == (E, N, K // 2)
np.testing.assert_array_equal(unpack(weights_gmem), codes)
assert decode(2) == 1 and decode(7) == 6
assert int(pack(np.array([2, 7], dtype=np.uint8))[0]) == 0x72
assert np.signbit(decode(8)) and decode(8) == 0
# int8 changes the displayed signed byte, not the nibble bit patterns.
signed = weights_gmem.view(np.int8)
np.testing.assert_array_equal(unpack(signed.view(np.uint8)), codes)

# A single token (A5 label) with prescribed E4M3-representable q values.
qa = np.zeros(K)
qa[[0, 1, 32, 64, 96]] = [1., 2., 3., 4., 1.]
ea = np.array([127, 126, 128, 127])
eb = (126 + np.arange(N)[:, None] % 3 + np.arange(4)[None, :] % 2)[None]
sb_word = pack_sf(eb)
np.testing.assert_array_equal(unpack_sf(sb_word), eb)
x = qa * np.repeat(2. ** (ea - 127), 32)
real_w = decode(codes) * np.repeat(2. ** (eb - 127), 32, axis=-1)
y_reference = np.einsum('k,enk->en', x, real_w)
assert y_reference[0, 0] == 8.5

# L1 weight row permutation and SF permutation must move together.
order = interleave_order(N)
assert order[:16].tolist() == list(range(8)) + list(range(128, 136))
runtime_weight = weights_gmem[:, order].copy()
runtime_sf = np.empty_like(sb_word)
for n in range(N):
    runtime_sf[:, sf_row(n)] = sb_word[:, order[n]]

# The default nonlocalized tensor map splits N into two locality domains.
# Dims are logical elements; strides remain bytes of compressed GMEM.
domains = 2
gmem_dims = (K, N // domains, domains, E)
gmem_strides = (K // 2, (N // domains) * K // 2, N * K // 2)
assert gmem_dims == (128, 128, 2, 1)
assert gmem_strides == (64, 8192, 16384)
for n, k in [(0, 0), (127, 127), (128, 32), (255, 126)]:
    domain, local_n = divmod(n, N // domains)
    offset = domain * gmem_strides[1] + local_n * gmem_strides[0] + k // 2
    assert runtime_weight.reshape(-1)[offset] == runtime_weight[0, n, k // 2]

# b4x16_p64: each 8B payload occupies a 16B segment, with 8B undefined pad.
smem = np.full((E, N, K), 0xA5, dtype=np.uint8)
for chunk in range(K // 16):
    smem[..., chunk * 16:chunk * 16 + 8] = runtime_weight[..., chunk * 8:chunk * 8 + 8]
assert runtime_weight.nbytes == E * N * K // 2
assert smem.nbytes == E * N * K


def read_padded(s):
    logical_k = np.arange(K)
    address = (logical_k // 16) * 16 + (logical_k % 16) // 2
    return (s[..., address] >> ((logical_k % 2) * 4)) & 15


decoded_codes = read_padded(smem)
np.testing.assert_array_equal(decoded_codes, codes[:, order])
# Padding is not promised zero, and no consumer value may depend on it.
changed_pad = smem.copy()
for chunk in range(K // 16):
    changed_pad[..., chunk * 16 + 8:chunk * 16 + 16] = 0x5A
np.testing.assert_array_equal(read_padded(changed_pad), decoded_codes)
# Treating one byte as one FP4 code reads padding and corrupts the sequence.
assert not np.array_equal(smem & 15, decoded_codes)

restored_sf = np.stack([unpack_sf(runtime_sf[:, sf_row(n)]) for n in range(N)], axis=1)
restored_w = decode(decoded_codes) * np.repeat(2. ** (restored_sf - 127), 32, axis=-1)
y_runtime = np.einsum('k,enk->en', x, restored_w)
np.testing.assert_array_equal(y_runtime, y_reference[:, order])
np.testing.assert_array_equal(y_runtime[:, np.argsort(order)], y_reference)
wrong_sf = unpack_sf(runtime_sf)
assert not np.array_equal(
    np.einsum('k,enk->en', x, decode(decoded_codes) * np.repeat(2. ** (wrong_sf - 127), 32, axis=-1)),
    y_runtime)
# A single post-dot scale cannot replace four distinct K-group scale products.
assert len(np.unique(2. ** (ea + eb[0, 0] - 254))) > 1
wrong_postscale = (qa @ decode(codes[0, 0])) * 2. ** (ea[0] + eb[0, 0, 0] - 254)
assert wrong_postscale != y_reference[0, 0]

# Four K32 UMMA steps use logical offsets0/32/64/96 in the padded row.
assert [(k, k // 2, (k // 16) * 16) for k in [0, 32, 64, 96]] == \
       [(0, 0, 0), (32, 16, 32), (64, 32, 64), (96, 48, 96)]

# Weight loader's expected transaction bytes, for the pair; excludes A/SFA.
tile_n, tile_k, sf_bytes_per_cta = 128, 128, 512
allocation_per_cta = tile_n * tile_k
payload_per_cta = allocation_per_cta // 2
fp4_weight_tx_pair = 2 * payload_per_cta + 2 * sf_bytes_per_cta
fp8_weight_tx_pair = 2 * allocation_per_cta + 2 * sf_bytes_per_cta
assert (allocation_per_cta, payload_per_cta, fp4_weight_tx_pair) == (16384, 8192, 17408)
assert fp8_weight_tx_pair - fp4_weight_tx_pair == 16384

with redirect_stdout(StringIO()):
    resources = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  'deepinfer-mega-moe-shared-fp8-resources' / 'small-request-example.py'))
b = resources['budget'](240, 24, 8)
assert b['stages'] == 6
false_per_stage = b['per_stage'] - allocation_per_cta // 2
false_stages = (232448 - b['fixed']) // false_per_stage
assert false_stages == 8  # Incorrect allocation; NOT a usable alternate kernel.

print('0x72 -> E2M1 [1,6]; all16 codes and signed zero checked')
print('GMEM dims/byte strides:', gmem_dims, gmem_strides)
print('128 FP4 row: 64B payload -> 128B padded SMEM, before bank swizzle')
print('scaled dot row0:', y_reference[0, 0], '; row/scale permutation preserves every output')
print('weight stage per CTA: allocation16384B / payload8192B; pair expected_tx17408B incl SFB')
print('host stages: actual6; incorrect half-size allocation would claim8')
print('PASS: code, packing, scale/row identity, padding independence, coordinates and resource arithmetic')
