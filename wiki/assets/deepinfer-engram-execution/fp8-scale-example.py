"""CPU arithmetic/layout probes for Engram FP8, without upstream or GPU imports.

Given checkpoint-format q/scales, not a reproduction of its unknown quantizer.
Only finite normal power-of-two scales and finite E4M3 values are used.
Shapes illustrate individual contracts, not an executable native configuration.
"""
import math
import struct


def pack_scales(scales):
    assert len(scales) % 4 == 0
    words = []
    for start in range(0, len(scales), 4):
        word = 0
        for byte, scale in enumerate(scales[start:start + 4]):
            bits = struct.unpack('<I', struct.pack('<f', scale))[0]
            assert bits > 0 and bits & 0x7fffff == 0
            exponent = bits >> 23
            assert 1 <= exponent <= 254
            word |= exponent << (8 * byte)
        words.append(word)
    return words


def unpack_scale(word, byte):
    return math.ldexp(1.0, ((word >> (8 * byte)) & 255) - 127)


def e4m3_positive(code):
    exponent, mantissa = code >> 3, code & 7
    assert code < 127  # 0x7f is NaN in E4M3FN.
    return (mantissa / 8) * 2**(-6) if exponent == 0 else (1 + mantissa / 8) * 2**(exponent - 7)


def e4m3_rne_positive(x):
    # Finite in-range probe only; ties select the even low significand bit.
    assert 0 <= x <= 448
    code = min(range(127), key=lambda c: (abs(e4m3_positive(c) - x), c & 1))
    return e4m3_positive(code)


def bf16_rne(x):
    bits = struct.unpack('<I', struct.pack('<f', x))[0]
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack('<f', struct.pack('<I', rounded))[0]


# Same token/history/multipliers as the BF16 example. Change the second table
# length to 331 so every one of four rank shards has at least one valid row.
history, multipliers, sizes = [2, 4, 1], [3, 5, 129], [257, 331]
h2 = (history[0] * multipliers[0]) ^ (history[1] * multipliers[1])
h3 = h2 ^ (history[2] * multipliers[2])
ids = [h2 % sizes[0], h3 % sizes[1] + sizes[0]]
assert ids == [18, 404]
ranks, local_peers, shard_rows = 4, 2, 192
owners_per_sf_shard = ranks // local_peers
assert 0 < sum(sizes) - 3 * shard_rows <= shard_rows
owners = [(g // shard_rows, g % shard_rows) for g in ids]
sf_locations = [(g // (owners_per_sf_shard * shard_rows),
                 g % (owners_per_sf_shard * shard_rows)) for g in ids]
assert owners == [(0, 18), (2, 20)]
assert sf_locations == [(0, 18), (1, 20)]
# Second layer SF has a Q*S_0 prefix in each local SF shard.
assert owners_per_sf_shard * shard_rows + sf_locations[1][1] == 404

width, entries, packs = 256, 2, 2
exponents = [list(range(125, 133)), list(range(128, 120, -1))]
scales = [[math.ldexp(1.0, e - 127) for e in row] for row in exponents]
packed = [pack_scales(row) for row in scales]
assert packed == [[0x807f7e7d, 0x84838281], [0x7d7e7f80, 0x797a7b7c]]
assert width // 32 // 4 == packs and packs % 2 == 0
# Values 1..8 and -1..-8 are exactly representable E4M3 payloads.
q = [[sign * (g + 1) for g in range(8) for _ in range(32)] for sign in (1, -1)]
assert all(e4m3_rne_positive(abs(x)) == abs(x) for row in q for x in row)

# Fetch writes SFA[M, E*P] as an aligned column-major view. A is row t=1.
rows, token, aligned_rows = 3, 1, 4
layer_words = entries * packs * aligned_rows
backing = [None] * layer_words
offsets = [token + col * aligned_rows for col in range(entries * packs)]
for offset, word in zip(offsets, packed[0] + packed[1]):
    backing[offset] = word
assert offsets == [1, 5, 9, 13] and layer_words * 4 == 64
decoded = []
for j in range(entries):
    for k in range(width):
        group, channel = divmod(k, 32)
        col, byte = j * packs + group // 4, group % 4
        scale = unpack_scale(backing[token + col * aligned_rows], byte)
        assert scale == scales[j][group]
        decoded.append(q[j][32 * group + channel] * scale)
representatives = [[decoded[j * width + 32 * g] for g in range(8)] for j in range(entries)]
assert representatives == [[.25, 1, 3, 8, 20, 48, 112, 256],
                           [-2, -2, -1.5, -1, -.625, -.375, -.21875, -.125]]
# One sparse output row: qW[0]=4, qW[256]=.5; every weight scale is 1.
projected = 4 * decoded[0] + .5 * decoded[width]
wrong_scale = 4 * q[0][0] * .5 + .5 * decoded[width]
assert projected == 0 and wrong_scale == 1

# Independent assumed upstream RNE probe, not the checkpoint's known producer.
original, scale = .265625, .25
quantized = e4m3_rne_positive(original / scale) * scale
assert original / scale == 1.0625 and quantized == .25
assert 4 * (quantized - original) == -.0625
assert 4 * original - 1 == .0625 and 4 * quantized - 1 == projected
assert bf16_rne(1.00390625) == 1

# Retaining old SFA cannot snapshot fixed data: next fetch may overwrite q.
old_scale, new_scale, new_q = .25, .5, 2
assert new_q * old_scale == .5 and new_q * new_scale == 1
print('token/history', 2, history, 'IDs', ids)
print('data owner/local', owners, 'local SF peer/row', sf_locations)
print('packed words', [[f'{word:08x}' for word in row] for row in packed])
print('SFA shape/strides', (rows, entries * packs), (1, aligned_rows),
      'A word offsets', offsets, 'layer bytes', layer_words * 4)
print('decoded group representatives', representatives)
print('sparse projection', projected, 'wrong scale', wrong_scale)
print('assumed upstream RNE', original, '->', quantized,
      'projected error', 4 * (quantized - original), 'BF16 tie', bf16_rne(1.00390625))
print('PASS: pack/row/group/stride correspondence, sparse projection, rounding probes and tuple mismatch')
