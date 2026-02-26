import cirq
import numpy as np

class ClassicalDataLoader:
    """
    Classical-to-quantum data loading circuits.
    """

    def load_direct(self, bits):
        qubits = cirq.LineQubit.range(len(bits))
        circuit = cirq.Circuit()
        for i, b in enumerate(bits):
            if b:
                circuit.append(cirq.X(qubits[i]))
        return circuit, qubits
