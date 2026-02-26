import numpy as np
from scipy.linalg import expm, logm
from .operators import compute_F_alpha
from .objective import von_neumann_entropy, mutual_information

class QuantumInformationBottleneck:
    """
    Paper-faithful implementation of Quantum Information Bottleneck
    (Hayashi & Yang, 2023)
    """

    def __init__(self, alpha=1.0, beta=5.0, gamma=1.0, verbose=True):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.verbose = verbose

    def update(self, sigma_T_x, rho_Y_x, P_X):
        new_sigma = []
        for x in range(len(P_X)):
            F = compute_F_alpha(
                sigma_T_x, rho_Y_x, P_X, x,
                self.alpha, self.beta
            )
            updated = expm(logm(sigma_T_x[x]) - (1 / self.gamma) * F)
            updated /= np.trace(updated)
            new_sigma.append(updated)
        return new_sigma

    def objective(self, sigma_T_x, rho_Y_x, P_X):
        dim_X = len(P_X)
        dim_T = sigma_T_x[0].shape[0]
        dim_Y = rho_Y_x[0].shape[0]

        sigma_T = sum(P_X[i] * sigma_T_x[i] for i in range(dim_X))
        H_T = von_neumann_entropy(sigma_T)
        H_T_given_X = sum(
            P_X[i] * von_neumann_entropy(sigma_T_x[i])
            for i in range(dim_X)
        )

        I_TX = H_T - H_T_given_X

        sigma_TY = sum(
            P_X[i] * np.kron(sigma_T_x[i], rho_Y_x[i])
            for i in range(dim_X)
        )
        I_TY = mutual_information(sigma_TY, dim_T, dim_Y)

        return (1 - self.alpha) * H_T + self.alpha * I_TX - self.beta * I_TY

    def run(self, rho_Y_x, P_X, dim_T, max_iter=100, tol=1e-6):
        sigma_T_x = []
        for _ in range(len(P_X)):
            A = np.random.randn(dim_T, dim_T) + 1j * np.random.randn(dim_T, dim_T)
            rho = A @ A.conj().T
            rho /= np.trace(rho)
            sigma_T_x.append(rho)

        history = []
        for i in range(max_iter):
            obj = self.objective(sigma_T_x, rho_Y_x, P_X)
            history.append(obj)

            if self.verbose:
                print(f"Iter {i}: f_alpha = {obj:.6f}")

            if i > 0 and abs(history[-1] - history[-2]) < tol:
                break

            sigma_T_x = self.update(sigma_T_x, rho_Y_x, P_X)

        return sigma_T_x, history
