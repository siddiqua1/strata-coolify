#!/usr/bin/env python3
"""Inspect GGUF headers/offsets without reading model tensor payloads.

Storage spans include alignment. Effective pass totals are a roofline input,
not exact traffic: expert selection, cache hits and scale reads still matter.
Format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import struct


def inspect(path):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with path.open('rb') as f:
        def value(fmt):
            return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]

        def string():
            return f.read(value('Q')).decode('utf-8')

        def skip(kind):
            if kind in sizes:
                f.seek(sizes[kind], 1)
            elif kind == 8:
                f.seek(value('Q'), 1)
            elif kind == 9:
                subtype, length = value('I'), value('Q')
                if subtype in sizes:
                    f.seek(sizes[subtype] * length, 1)
                else:
                    for _ in range(length):
                        skip(subtype)
            else:
                raise ValueError('Unknown GGUF metadata type')

        if f.read(4) != b'GGUF' or value('I') != 3:
            raise ValueError('Expected GGUF v3')
        tensor_count, metadata_count = value('Q'), value('Q')
        metadata = {}
        for _ in range(metadata_count):
            key, kind = string(), value('I')
            if key in ('general.architecture', 'general.name') and kind == 8:
                metadata[key] = string()
            elif key == 'general.alignment' and kind == 4:
                metadata[key] = value('I')
            else:
                skip(kind)
        tensors = []
        for _ in range(tensor_count):
            name, dimensions = string(), value('I')
            shape = [value('Q') for _ in range(dimensions)]
            kind, offset = value('I'), value('Q')
            tensors.append((name, shape, kind, offset))
        alignment = metadata.get('general.alignment', 32)
        data_start = ((f.tell() + alignment - 1) // alignment) * alignment
    offsets = sorted({t[3] for t in tensors})
    ends = offsets[1:] + [path.stat().st_size - data_start]
    spans = {start: end - start for start, end in zip(offsets, ends)}
    if any(n <= 0 for n in spans.values()):
        raise ValueError('Invalid tensor offsets')

    def category(name):
        if 'exps' in name:
            return 'expert'
        if name.startswith('token_embd'):
            return 'embedding'
        if name == 'output.weight':
            return 'lm_head'
        return 'other_dense'

    layer_re = re.compile(r'^blk\.(\d+)\.')
    layer_ids = [int(m.group(1)) for t in tensors if (m := layer_re.match(t[0]))]
    expanded = max(layer_ids, default=-1) >= 47
    physical, effective = defaultdict(int), defaultdict(int)
    counted = set()
    for name, shape, kind, offset in tensors:
        group = category(name)
        if offset not in counted:
            physical[group] += spans[offset]
            counted.add(offset)
        match = layer_re.match(name)
        repeat = 3 if not expanded and match and 6 <= int(match.group(1)) < 18 else 1
        effective[group] += spans[offset] * repeat
    return {'metadata': metadata, 'tensor_count': tensor_count,
            'unique_storage_offsets': len(offsets), 'layer_ids': sorted(set(layer_ids)),
            'expanded_layer_names': expanded, 'tensor_payload_and_padding_bytes': sum(spans.values()),
            'physical_bytes_by_category': dict(physical),
            'effective_pass_bytes_by_category': dict(effective),
            'expert_selection_top_k': 8, 'expert_count': 128,
            'note': 'Offset spans include padding; effective totals count layer passes, not actual reads/cache misses.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.model), indent=2))
