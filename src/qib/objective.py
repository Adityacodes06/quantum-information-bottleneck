import numpy as np

def von_neumann_entropy(rho: np.ndarray) -> float:
    eigvals = np.linalg.eigvalsh(rho)
    eigvals = eigvals[eigvals > 1e-12]
    return -np.sum(eigvals * np.log2(eigvals))


def mutual_information(rho_XY: np.ndarray, dim_X: int, dim_Y: int) -> float:
    rho_X = np.trace(
        rho_XY.reshape(dim_X, dim_Y, dim_X, dim_Y),
        axis1=1, axis2=3
    )
    rho_Y = np.trace(
        rho_XY.reshape(dim_X, dim_Y, dim_X, dim_Y),
        axis1=0, axis2=2
    )
    return (
        von_neumann_entropy(rho_X)
        + von_neumann_entropy(rho_Y)
        - von_neumann_entropy(rho_XY)
    )
