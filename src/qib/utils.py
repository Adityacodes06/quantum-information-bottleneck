import numpy as np

def partial_trace_Y(operator: np.ndarray, dim_T: int, dim_Y: int) -> np.ndarray:
    """
    Partial trace over Y subsystem.
    """
    op = operator.reshape(dim_T, dim_Y, dim_T, dim_Y)
    return np.einsum("ijik->jk", op)
