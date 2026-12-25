"""Experiment 001: entanglement with a Bell state.

Two qubits start at |00>. A Hadamard puts the first one in superposition, a CNOT
ties the second one to it. Measured 4,000 times, we should only ever see 00 or 11,
about half each: the two qubits always agree, although each result alone is random.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

HERE = pathlib.Path(__file__).parent
SHOTS = 4000

bell = QuantumCircuit(2)
bell.h(0)
bell.cx(0, 1)
probs = Statevector(bell).probabilities_dict()
print("Probabilities before measuring:", {str(k): round(float(v), 3) for k, v in probs.items()})

measured = bell.copy()
measured.measure_all()
sim = AerSimulator()
counts = sim.run(transpile(measured, sim), shots=SHOTS, seed_simulator=7).result().get_counts()
counts = {k: counts.get(k, 0) for k in ("00", "01", "10", "11")}
print("Counts:", counts)

measured.draw("mpl", style="iqp").savefig(HERE / "circuit.png", dpi=160, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6, 3.4))
fig.patch.set_facecolor("#0d1117"); ax.set_facecolor("#0d1117")
bars = ax.bar(list(counts), list(counts.values()), color=["#2fbf71", "#3b4252", "#3b4252", "#8b5cf6"])
ax.bar_label(bars, color="#e8edf2")
ax.set_title(f"Bell state, {SHOTS} shots", color="#e8edf2")
ax.tick_params(colors="#9aa7b4")
for s in ax.spines.values():
    s.set_visible(False)
fig.savefig(HERE / "counts.png", dpi=160, bbox_inches="tight")
