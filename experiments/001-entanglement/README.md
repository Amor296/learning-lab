# 001 · Entanglement with a Bell state

**Field:** ⚛️ Quantum computing · **Date:** 2026-12-25 · **Tools:** Qiskit 2.6, Qiskit Aer

## The question

Two qubits are "entangled". What does that actually look like when you measure them?

## What I built

The smallest entangling circuit there is: a **Hadamard** on the first qubit (50/50 superposition), then a **CNOT**
that copies its value onto the second one.

<img src="circuit.png" width="520" alt="Bell circuit: H on q0, CNOT from q0 to q1, then measure both">

Before measuring, the state is (|00⟩ + |11⟩) / √2: half 00, half 11, nothing else.

## Result

Measured 4,000 times on the simulator:

<img src="counts.png" width="520" alt="1998 times 00, 2002 times 11, 01 and 10 never">

| 00 | 01 | 10 | 11 |
|:--:|:--:|:--:|:--:|
| 1998 | 0 | 0 | 2002 |

## What I learned

- Each qubit alone looks like a fair coin, yet the two **always agree**. That agreement is the entanglement.
- 01 and 10 never appear: not rarely, never. That is what separates it from two random coins.
- In Grover's search (my [quantum cryptanalysis project](https://github.com/Amor296/AND-Grover-Quantum-Cryptanalysis))
  the same two gates, H and CNOT, are the building blocks of the oracle and the diffuser.

## Next

Run it on real IBM Quantum hardware and see how much noise puts 01 and 10 back in.

## Run it

```bash
pip install -r requirements.txt
python experiments/001-entanglement/bell.py
```
