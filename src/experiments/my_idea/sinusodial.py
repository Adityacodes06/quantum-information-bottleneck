from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
import numpy as np

# Step 1: classical bits

bits = [1, 0, 1, 1]   # example 4-bit pattern

# Interpret bits as time samples for a sinusoid
# eg: A[k] = bits[k] * sin(2π f k / N)
N = len(bits)
f = 1  # frequency index
t = np.arange(N)
wave = np.array([bits[k] * np.sin(2 * np.pi * f * k / N) for k in range(N)], dtype=complex)


if np.allclose(wave, 0):
    wave = np.array([1.0] + [0.0]*(N-1), dtype=complex)


# Step 2: normalize for amplitude encoding

norm = np.linalg.norm(wave)
alpha = wave / norm   # amplitudes for |ψ⟩ = Σ α[k] |k⟩


# Step 3: build circuit and initialize with sinusoidal amplitudes

n_qubits = int(np.log2(N))
qc = QuantumCircuit(n_qubits)

# load sinusoidal "wave" into amplitudes
qc.initialize(alpha, qc.qubits)

# Step 4: QFT implementation

def qft(circ, qubits):
    n = len(qubits)
    for j in range(n):
        circ.h(qubits[j])
        for k in range(j+1, n):
            angle = np.pi / (2**(k-j))
            circ.cp(angle, qubits[k], qubits[j])
    # reverse qubit order
    for i in range(n//2):
        circ.swap(qubits[i], qubits[n-1-i])

qft(qc, list(range(n_qubits)))


# Step 5: inspect final state

sv = Statevector.from_instruction(qc)

print("Classical bits:      ", bits)
print("Sinusoidal samples:  ", wave)
print("\nStatevector after QFT:")
for idx, amp in enumerate(sv.data):
    print(f"|{idx:0{n_qubits}b}> : {amp}")

#apply hadamard to all qubits and measure and get the circuit
for q in range(n_qubits):
    qc.h(q)
qc.measure_all()
print("\nFinal Quantum Circuit:")
print(qc)


