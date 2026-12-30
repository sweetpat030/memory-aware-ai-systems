import numpy as np


def sample(length, dim, seed):
    rng = np.random.default_rng(seed)
    return tuple(rng.standard_normal(shape, dtype=np.float32)
                 for shape in ((dim,), (length, dim), (length, dim)))


def example():
    # logits [0, ln(2), ln(4)] so global weights are [1,2,4] / 7.
    return (np.array([1.]), np.log([[1.], [2.], [4.]]),
            np.array([[1.], [4.], [10.]]), np.array([0, 0, 1]))
