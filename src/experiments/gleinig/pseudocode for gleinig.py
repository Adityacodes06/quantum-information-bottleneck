from qiskit import QuantumCircuit
from qiskit.circuit.library import RYGate
import numpy as np


def greedy_split_bit(T, n):
    """
    Find a qubit b such that T0 and T1 are maximally unequal
    but neither is empty.

    T: list of bitstrings (strings like "0101")
    """
    best_b = None
    best_imbalance = -1

    for b in range(n):
        T0 = [x for x in T if x[b] == '0']
        T1 = [x for x in T if x[b] == '1']

        if len(T0) == 0 or len(T1) == 0:
            continue

        imbalance = abs(len(T0) - len(T1))
        if imbalance > best_imbalance:
            best_imbalance = imbalance
            best_b = b

    return best_b


def controlled_merge_gate(c_x1, c_x2):
    """
    Returns a 1-qubit gate G such that:
        |0> -> c_x2|0> + c_x1|1>
    implemented as RY(theta).

    Assumes c_x1, c_x2 are real and normalized.
    """
    # Normalize for safety
    norm = np.sqrt(c_x1**2 + c_x2**2)
    c_x1, c_x2 = c_x1 / norm, c_x2 / norm

    # Avoid division issues
    # cos(theta/2) = c_x2
    # sin(theta/2) = c_x1
    theta = 2 * np.arctan2(c_x1, c_x2)

    return RYGate(theta)


def build_circuit_from_pseudocode(S, n, coeffs=None):
    """
    Implements the pseudocode you provided.

    S: list of bitstrings (strings length n)
    n: number of qubits
    coeffs: dict mapping bitstring -> amplitude (optional)
            if None, assume uniform coefficients.
    """

    # Default: uniform amplitudes
    if coeffs is None:
        coeffs = {x: 1.0 for x in S}

    C = QuantumCircuit(n)

    dif_qubits = []
    dif_values = []

    # Step 4
    T = list(S)

    # Step 5-13: greedy shrinking to find x1
    while len(T) > 1:
        b = greedy_split_bit(T, n)
        if b is None:
            raise ValueError("No valid split bit found. Input S may be degenerate.")

        T0 = [x for x in T if x[b] == '0']
        T1 = [x for x in T if x[b] == '1']

        dif_qubits.append(b)

        if len(T0) < len(T1):
            T = T0
            dif_values.append(0)
        else:
            T = T1
            dif_values.append(1)

    # Step 14-16
    dif = dif_qubits.pop()
    dif_values.pop()
    x1 = T[0]

    # Step 17-18
    T = [
        x for x in S
        if all(int(x[dif_qubits[i]]) == dif_values[i] for i in range(len(dif_qubits)))
    ]
    T = [x for x in T if x != x1]

    # Step 19-27: greedy shrinking to find x2
    while len(T) > 1:
        b = greedy_split_bit(T, n)
        if b is None:
            raise ValueError("No valid split bit found in second stage.")

        T0 = [x for x in T if x[b] == '0']
        T1 = [x for x in T if x[b] == '1']

        dif_qubits.append(b)

        if len(T0) < len(T1):
            T = T0
            dif_values.append(0)
        else:
            T = T1
            dif_values.append(1)

    # Step 28
    x2 = T[0]

    # Step 29-31
    if x1[dif] == '1':
        C.x(dif)

    # Step 32-36
    for b in range(n):
        if b == dif:
            continue
        if x1[b] == x2[b]:
            C.cx(dif, b)

    # Step 37-41
    for idx, b in enumerate(dif_qubits):
        if x2[b] == '1':
            C.x(b)

    # Step 42: Apply controlled merge gate
    c_x1 = coeffs.get(x1, 1.0)
    c_x2 = coeffs.get(x2, 1.0)

    base_gate = controlled_merge_gate(c_x1, c_x2)

    # Controlled on all qubits in dif_qubits
    if len(dif_qubits) == 0:
        # no controls
        C.append(base_gate, [dif])
    else:
        ctrl_gate = base_gate.control(len(dif_qubits))
        C.append(ctrl_gate, dif_qubits + [dif])

    return C, (x1, x2, dif, dif_qubits, dif_values)


# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    S = ["000", "010", "110", "111"]  # example set
    n = 3

    # uniform
    qc, debug = build_circuit_from_pseudocode(S, n)

    print("Selected (x1, x2, dif, dif_qubits, dif_values):")
    print(debug)
    print(qc.draw("text"))
