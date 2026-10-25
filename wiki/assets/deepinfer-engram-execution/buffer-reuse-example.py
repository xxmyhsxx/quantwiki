"""CPU alias/dependency example, not a CUDA/NCCL/Graph simulator.

Two layer regions, four row slots, two entries per token, two BF16 elements per
entry. Completion labels below are teaching markers, not production epoch checks.
The small shapes are not valid native launch configurations.
"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import struct

with redirect_stdout(StringIO()):
    prior = runpy.run_path(str(Path(__file__).with_name('small-token-example.py')))

MAX_ROWS, WIDTH, LAYERS = 4, 4, 2
LAYER_BYTES = MAX_ROWS * WIDTH * 2
storage = bytearray(LAYERS * LAYER_BYTES)


def view(layer, rows=1):
    start = layer * LAYER_BYTES
    return memoryview(storage)[start:start+rows*WIDTH*2]


def arrive(layer, values):
    # Model data arrival, not host fetch() or launch completion.
    for col, value in enumerate(values):
        bits = struct.unpack('<I',struct.pack('<f',float(value)))[0]
        assert bits & 0xFFFF == 0  # All chosen values are exactly BF16.
        struct.pack_into('<H',storage,layer*LAYER_BYTES+col*2,bits>>16)


def load(blob):
    return [struct.unpack('<f',struct.pack('<I',bits<<16))[0]
            for (bits,) in struct.iter_unpack('<H',blob)]


def project(blob):
    # This CPU event models all projection reads being finished.
    values = load(blob)
    return [sum(a*b for a,b in zip(row,values)) for row in prior['w']]


def precedes(before, after, edges):
    seen, pending = set(), [before]
    while pending:
        node = pending.pop()
        if node == after:
            return True
        if node not in seen:
            seen.add(node)
            pending.extend(dst for src,dst in edges if src == node)
    return False


old_ids = prior['hash_entries']([2,4,1],[3,5,129],[257,263])
new_ids = prior['hash_entries']([0,2,4],[3,5,129],[257,263])
assert old_ids == [18,404] and new_ids == [10,257]
old_payload, new_payload = [1,0,0,1], [2,0,0,3]
old_view, second_layer = view(0), view(1)
arrive(0,old_payload)
arrive(1,[10,0,0,10])
old_copy = bytes(old_view)
old_projection = project(old_view)
assert old_projection == [1,0,0,-1,2,-2]
# After all old reads complete, next arrival may overwrite the same storage.
arrive(0,new_payload)
assert load(old_view) == new_payload  # Retaining a view does not freeze data.
assert load(old_copy) == old_payload
assert old_projection == [1,0,0,-1,2,-2]  # Projection owns its output.
assert project(old_view) == [2,0,0,-3,4,-6]
assert load(second_layer) == [10,0,0,10]  # Layer regions are disjoint.
# Same-stream order protects both consumed layer regions before an all-layer fetch.
edges = [('arrive0','wait0'),('wait0','project0'),('project0','wait1'),
         ('arrive1','wait1'),('wait1','project1'),('project1','next_fetch')]
assert precedes('arrive0','project0',edges)
assert precedes('project0','next_fetch',edges)
assert precedes('project1','next_fetch',edges)
assert not precedes('arrive1','project0',edges)  # wait0 need not drain layer1.
# A cross-stream arrival-ready wait is not a consumer-complete dependency.
wrong_edges=[('arrive0','wait0'),('wait0','project0'),('wait0','next_fetch')]
assert not precedes('project0','next_fetch',wrong_edges)
fixed_edges=wrong_edges+[('project0','consumer_event'),('consumer_event','next_fetch')]
assert precedes('project0','next_fetch',fixed_edges)
# Counterexample: after old data is ready, overwrite before old projection reads.
arrive(0,old_payload)
arrive(0,new_payload)
wrong_projection=project(old_view)
assert wrong_projection != project(old_copy)
# A fixed-reference CPU analogy for graph inputs: update contents, retain objects.
# Actual CUDA Graph replay runs device nodes, not this Python function.
fixed_tokens=[2,4,1]
fixed_input_id=id(fixed_tokens)

def fixed_reference_example():
    ids=prior['hash_entries'](fixed_tokens,[3,5,129],[257,263])
    payload={tuple(old_ids):old_payload,tuple(new_ids):new_payload}[tuple(ids)]
    arrive(0,payload)
    return ids,project(old_view)

first=fixed_reference_example()
fixed_tokens[:]=[0,2,4]
second=fixed_reference_example()
assert id(fixed_tokens)==fixed_input_id and first != second
assert first == (old_ids,[1,0,0,-1,2,-2])
assert second == (new_ids,[2,0,0,-3,4,-6])
print('fixed receive layer stride:',LAYER_BYTES,'bytes; layer offsets:',[0,LAYER_BYTES])
print('A pos6:',first,'; next pos7:',second)
print('retained old view now reads:',load(old_view),'; retained copy:',load(old_copy))
print('overwrite-before-old-read counterexample:',wrong_projection)
print('PASS: alias vs copy, layer offsets, readiness vs consumption, cross-stream edge and fixed-input analogy')
