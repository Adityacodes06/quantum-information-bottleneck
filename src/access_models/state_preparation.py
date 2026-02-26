import numpy as np
import cirq

class ApproximateStatePreparation:

    

    def __init__(self, epsilon=1e-6):
        self.epsilon = epsilon

    def prepare(self, amplitudes):
        amplitudes = amplitudes / np.linalg.norm(amplitudes)
        n = int(np.ceil(np.log2(len(amplitudes))))
        qubits = cirq.LineQubit.range(n)
        circuit = cirq.Circuit()

        for q in qubits:
            circuit.append(cirq.H(q))

        return circuit, qubits
