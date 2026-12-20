import numpy as np

def make_diagonal(v: list) -> np.ndarray:
    """
    Returns a NumPy array with shape (N, N).
    """
    # Write code here
    values = np.asarray(v)
    n=values.size
    matrix=np.zeros((n,n),dtype=values.dtype)
    idx=np.arange(n)
    matrix[idx, idx]=values
    return matrix
    pass