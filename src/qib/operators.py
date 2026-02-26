import numpy as np
from scipy.linalg import logm
from .utils import partial_trace_Y

def compute_F_alpha(
    sigma_T_x,
    rho_Y_x,
    P_X,
    x,
    alpha,
    beta
):
    dim_T = sigma_T_x[0].shape[0]
    dim_Y = rho_Y_x[0].shape[0]

    sigma_T = sum(P_X[i] * sigma_T_x[i] for i in range(len(P_X)))
    sigma_YT = sum(
        P_X[i] * np.kron(sigma_T_x[i], rho_Y_x[i])
        for i in range(len(P_X))
    )
    rho_Y = sum(P_X[i] * rho_Y_x[i] for i in range(len(P_X)))

    eps = 1e-10
    sigma_T += eps * np.eye(dim_T)
    sigma_YT += eps * np.eye(dim_T * dim_Y)

    F = -logm(sigma_T) + alpha * logm(sigma_T_x[x])

    log_diff = logm(sigma_YT) - logm(np.kron(sigma_T, rho_Y))
    F += beta * partial_trace_Y(log_diff, dim_T, dim_Y)

    return F
