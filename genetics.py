import numpy as np
import pandas as pd

CALLS = {a+b: ''.join(sorted(a+b)) for a in 'ACGT' for b in 'ACGT'}

def encode(frame, alleles=None):
    """Count copies of a fixed reference allele for each unphased diploid call."""
    values = np.empty(frame.shape, dtype=np.float32)
    refs = [] if alleles is None else alleles
    for j, name in enumerate(frame):
        raw = frame[name].astype(str).str.upper()
        observed = raw.unique()
        if any(call not in CALLS for call in observed):
            raise ValueError(f'Invalid DNA call at {name}. Expected two letters from A, C, G, T.')
        if alleles is None:
            refs.append(min(''.join(observed)))
        counts = {call: call.count(refs[j]) for call in observed}
        values[:, j] = raw.map(counts)
    return values, refs
