<div align="center">

<img src="assets/header.svg" width="100%" alt="Learning Lab: one small experiment for every new thing">

**Learning in public.** Every time something new comes out in football analytics, AI or quantum computing,
I build the smallest experiment that shows how it works, and write down what I learned.

![Experiments](https://img.shields.io/badge/experiments-3-2fbf71?style=for-the-badge)
![News](https://img.shields.io/badge/news-every_Sunday-3b82f6?style=for-the-badge)
[![Try it](https://img.shields.io/badge/try_it-in_your_browser-f0b43c?style=for-the-badge)](https://amor296.github.io/learning-lab/)
![Fields](https://img.shields.io/badge/fields-football_·_AI_·_quantum_·_data-8b5cf6?style=for-the-badge)

</div>

## 🧪 Experiments

| # | Experiment | Field | Date | What I learned |
|:-:|---|:-:|:-:|---|
| 003 | [Search by meaning, Arabic & English](experiments/003-search-by-meaning) | AI | 2026-12-25 | Gemini finds the right drill 90% of the time in either language; keyword search 23%, a free small model 40% |
| 002 | [Who is on the ball?](experiments/002-who-is-on-the-ball) · [**try it**](https://amor296.github.io/learning-lab/002/) | Football | 2026-12-25 | Knowing the player improves the forecast of his next action (up to 3%), and a player's style stays stable for years |
| 001 | [Entanglement with a Bell state](experiments/001-entanglement) | Quantum | 2026-12-25 | Two qubits that each look random, yet always agree |

## 📰 This week

A GitHub Action reads the main feeds every Sunday and writes a digest: football analytics papers and tools,
AI labs, Qiskit releases and quantum papers, data tools. I pick one item and turn it into the next experiment.

<!-- NEWS:START -->
**[Digest of 2026-12-25](news/2026-12-25.md)** · [all digests](news/README.md) · [all 20 news so far](news/all-news.csv) ([Excel](news/all-news.xlsx))

- **⚽ Football analytics:** [Structured Kinematic Routing for Unified Action Difference Reasoning](https://arxiv.org/abs/2612.38162v1)
- **🤖 AI:** [Bringing real-time security oversight to AI agents](https://deepmind.google/blog/bringing-real-time-security-oversight-to-ai-agents/)
- **⚛️ Quantum computing:** [Trading qubit count for runtime in fermionic quantum computation and simulation](https://arxiv.org/abs/2612.41324v1)
<!-- NEWS:END -->

## 🔁 How it works

```mermaid
flowchart LR
    A[📰 Weekly digest<br/>every Sunday] --> B[Pick one new thing]
    B --> C[🧪 Small experiment<br/>experiments/NNN-name]
    C --> D[📝 What I learned]
    D -->|it grows| E[🚀 Its own repo<br/>pinned on my profile]
    D --> A
```

1. Copy [`TEMPLATE.md`](TEMPLATE.md) into `experiments/NNN-short-name/README.md`.
2. Build the smallest thing that answers one question.
3. Add a row to the table above.
4. If it grows into a real project, it moves to its own repository.

## Run the experiments

```bash
pip install -r requirements.txt
python experiments/001-entanglement/bell.py
python experiments/003-search-by-meaning/experiment.py
python experiments/002-who-is-on-the-ball/experiment.py
```

<div align="center"><sub>by <a href="https://github.com/Amor296">Amr Alaa</a></sub></div>
