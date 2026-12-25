"""Experiment 001, part 2: the same Bell state on a real IBM Quantum computer.

Needs an IBM Quantum API key in the IBM_QUANTUM_TOKEN environment variable
(free account at https://quantum.cloud.ibm.com). Picks the least busy real device,
runs the circuit 4,000 times, and compares the result with the ideal simulator:
on real hardware, noise lets some 01 and 10 slip in.
"""
import json
import os
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

HERE = pathlib.Path(__file__).parent
SHOTS = 4000
KEYS = ("00", "01", "10", "11")

token = os.environ.get("IBM_QUANTUM_TOKEN")
if not token:
    raise SystemExit("Set IBM_QUANTUM_TOKEN to your IBM Quantum API key first.")
service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token,
                               instance=os.environ.get("IBM_QUANTUM_INSTANCE") or None)
backend = service.least_busy(operational=True, simulator=False, min_num_qubits=2)
print("Running on", backend.name)

bell = QuantumCircuit(2)
bell.h(0)
bell.cx(0, 1)
bell.measure_all()
isa = generate_preset_pass_manager(backend=backend, optimization_level=1).run(bell)

job = SamplerV2(mode=backend).run([isa], shots=SHOTS)
print("Job", job.job_id(), "queued; waiting for the result...")
raw = job.result()[0].data.meas.get_counts()
counts = {k: raw.get(k, 0) for k in KEYS}
errors = counts["01"] + counts["10"]
print("Counts:", counts, f"· disagreements {errors} ({errors / SHOTS:.1%})")

(HERE / "hardware_result.json").write_text(json.dumps(
    {"backend": backend.name, "job_id": job.job_id(), "shots": SHOTS, "counts": counts}, indent=2))

ideal = {"00": SHOTS / 2, "01": 0, "10": 0, "11": SHOTS / 2}
fig, ax = plt.subplots(figsize=(7, 3.6))
fig.patch.set_facecolor("#0d1117"); ax.set_facecolor("#0d1117")
x = range(len(KEYS))
ax.bar([i - 0.2 for i in x], [ideal[k] for k in KEYS], 0.4, label="ideal (simulator)", color="#3b4252")
bars = ax.bar([i + 0.2 for i in x], [counts[k] for k in KEYS], 0.4, label=backend.name, color="#8b5cf6")
ax.bar_label(bars, color="#e8edf2")
ax.set_xticks(list(x), KEYS)
ax.set_title(f"Bell state on real hardware, {SHOTS} shots", color="#e8edf2")
ax.tick_params(colors="#9aa7b4")
ax.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e8edf2")
for s in ax.spines.values():
    s.set_visible(False)
fig.savefig(HERE / "counts_hardware.png", dpi=160, bbox_inches="tight")
