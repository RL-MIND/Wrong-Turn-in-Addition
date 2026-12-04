import numpy as np


def escape_ratio(reference, query, paired_indices, k=5):
    reference = np.asarray(reference, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    paired = np.asarray(paired_indices)
    if reference.ndim != 2 or query.ndim != 2 or reference.shape[1] != query.shape[1]:
        raise ValueError("Reference and query dimensions differ")
    if paired.shape != (len(query),) or not np.issubdtype(paired.dtype, np.integer):
        raise ValueError("Each query requires its paired clean-reference index")
    if k < 1 or len(reference) <= k or np.any(paired < 0) or np.any(paired >= len(reference)):
        raise ValueError("Invalid neighbor count or paired-reference index")

    def unit(values):
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if not np.isfinite(values).all() or np.any(norms == 0):
            raise ValueError("States must be finite and nonzero")
        return values / norms

    reference, query = unit(reference), unit(query)
    output = np.empty(len(query))
    for start in range(0, len(query), 256):
        local = paired[start : start + 256]
        reference_distances = np.clip(1 - reference[local] @ reference.T, 0, 2)
        query_distances = np.clip(1 - query[start : start + 256] @ reference.T, 0, 2)
        for distances in (reference_distances, query_distances):
            distances[np.arange(len(local)), local] = np.inf
        scales = np.partition(reference_distances, k - 1, axis=1)[:, :k].mean(axis=1)
        distances = np.partition(query_distances, k - 1, axis=1)[:, :k].mean(axis=1)
        if np.any(scales <= 0):
            raise ValueError("Paired clean manifold has zero local scale")
        output[start : start + len(local)] = distances / scales
    return output
