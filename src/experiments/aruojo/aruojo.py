from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
import numpy as np

# ---------- same sinusoidal preprocessing ----------
bits = [1, 0, 1, 1]
N = len(bits)
f = 1

wave = np.array([bits[k] * np.sin(2*np.pi*f*k/N) for k in range(N)], dtype=float)
if np.allclose(wave, 0):
    wave[0] = 1.0

alpha = wave / np.linalg.norm(wave)
print("Target amplitudes alpha:", alpha)

# ---------- compute divide-and-conquer angles ----------
x = alpha

r0 = np.sqrt(x[0]**2 + x[1]**2)
r1 = np.sqrt(x[2]**2 + x[3]**2)

theta_leaf0 = 0 if r0==0 else 2*np.arcsin(x[1]/r0)
theta_leaf1 = 0 if r1==0 else 2*np.arcsin(x[3]/r1)

rroot = np.sqrt(r0**2 + r1**2)
theta_root = 0 if rroot==0 else 2*np.arcsin(r1/rroot)

print("Angles:", theta_root, theta_leaf0, theta_leaf1)

# ---------- build circuit ----------
# q0=root, q1=left leaf, q2=right leaf
qc = QuantumCircuit(3)

# leaf rotations (bottom of tree)
qc.ry(theta_leaf0, 1)
qc.ry(theta_leaf1, 2)

# root rotation
qc.ry(theta_root, 0)

# controlled swap to stitch branches
qc.cswap(0, 1, 2)

print("\nDivide-and-conquer circuit:")
print(qc)

# ---------- inspect full 3-qubit state ----------
sv = Statevector.from_instruction(qc)

print("\nFull 3-qubit statevector:")
for i,a in enumerate(sv.data):
    print(f"|{i:03b}> : {a}")

# ---------- extract data amplitudes ----------
# these four entries correspond to the encoded data branches
encoded = np.array([sv.data[0], sv.data[1], sv.data[2], sv.data[3]])

print("\nExtracted data amplitudes (Araujo):", np.real_if_close(encoded))
print("Direct alpha:                       ", alpha)
print("Difference:                         ", np.real_if_close(encoded-alpha))
