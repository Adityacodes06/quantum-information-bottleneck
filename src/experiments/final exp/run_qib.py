import numpy as np
from src.qib.algorithm import QuantumInformationBottleneck

def main():
    dim_X = 2
    dim_Y = 4
    dim_T = 2

    P_X = np.array([0.5, 0.5])
    rho_Y_x = []

    for _ in range(dim_X):
        A = np.random.randn(dim_Y, dim_Y) + 1j * np.random.randn(dim_Y, dim_Y)
        rho = A @ A.conj().T
        rho /= np.trace(rho)
        rho_Y_x.append(rho)

    qib = QuantumInformationBottleneck(alpha=1.0, beta=10.0, gamma=1.0)
    sigma_T_x, history = qib.run(rho_Y_x, P_X, dim_T)

    print("\nFinal compressed states:")
    for i, s in enumerate(sigma_T_x):
        print(f"σ_T|{i}:\n{s}\n")

if __name__ == "__main__":
    main()
