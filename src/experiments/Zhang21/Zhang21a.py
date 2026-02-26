from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
import numpy as np

# Parameters and classical data

bits = [1, 0, 1, 1]
N = len(bits)
f = 1
t = np.arange(N)

# Build masked sinusoid
wave = np.array([bits[k] * np.sin(2 * np.pi * f * k / N) for k in range(N)], dtype=complex)

# Fallback if zero vector
if np.allclose(wave, 0):
    wave = np.array([1.0] + [0.0]*(N-1), dtype=complex)

print("Bits:      ", bits)
print("Wave vec:  ", wave)

# Normalize
norm = np.linalg.norm(wave)
alpha = wave / norm
print("Alpha (normed):", alpha)
print("Norm check (should be 1):", np.sum(np.abs(alpha)**2))

n_qubits = int(np.log2(N))
qc = QuantumCircuit(n_qubits)

qc.initialize(alpha, qc.qubits)


sv_in = Statevector.from_instruction(qc)
print("\n=== Verified input statevector ===")
for idx, amp in enumerate(sv_in.data):
    print(f"|{idx:0{n_qubits}b}> : {amp}")

def qft(circ, qubits):
    n = len(qubits)
    for j in range(n):
        circ.h(qubits[j])
        for k in range(j+1, n):
            angle = np.pi / (2**(k-j))
            circ.cp(angle, qubits[k], qubits[j])
    for i in range(n//2):
        circ.swap(qubits[i], qubits[n-1-i])

# Apply QFT
qft(qc, list(range(n_qubits)))

# Get final statevector
sv_out = Statevector.from_instruction(qc)
print("\n=== Verified output (after QFT) ===")
for idx, amp in enumerate(sv_out.data):
    print(f"|{idx:0{n_qubits}b}> : {amp}")

print("Output norm check (should be 1):", np.sum(np.abs(sv_out.data)**2))


print("\n=== Analytic QFT check (if input is single basis state) ===")

nonzero_indices = np.where(np.abs(alpha) > 1e-8)[0]
if len(nonzero_indices) == 1:
    x = nonzero_indices[0]
    print("Detected basis input index x =", x)
    # compute analytic QFT(x)
    analytic = []
    for k in range(N):
        phase = np.exp(2j * np.pi * x * k / N) / np.sqrt(N)
        analytic.append(phase)
    analytic = np.array(analytic, dtype=complex)

    # adjust analytic by global phase so it matches simulation better
    # (global phase doesn't matter physically)
    # pick first non-zero component to match phase
    nz = np.where(np.abs(sv_out.data) > 1e-8)[0][0]
    phase_factor = sv_out.data[nz] / analytic[nz]
    analytic *= phase_factor

    print("Analytic QFT amplitudes (up to global phase):")
    for idx, amp in enumerate(analytic):
        print(f"|{idx:0{n_qubits}b}> : {amp}")

    print("\nDifference sim - analytic:")
    for idx in range(N):
        print(f"|{idx:0{n_qubits}b}> : {sv_out.data[idx] - analytic[idx]}")
else:
    print("Input is not a single basis state; analytic check skipped.")
