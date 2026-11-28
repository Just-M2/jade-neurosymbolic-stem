# JADE — Neuro-Symbolic Structural Engineering & STEM Knowledge Engine

[![Python](https://img.shields.io/badge/Core-Python_3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Julia](https://img.shields.io/badge/Computation-Julia-9558B2?logo=julia&logoColor=white)](https://julialang.org/)
[![Lean 4](https://img.shields.io/badge/Formal_Proofs-Lean_4-blueviolet)](https://lean-lang.org/)
[![SymPy](https://img.shields.io/badge/Symbolic-SymPy-3B5526)](https://www.sympy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **A local-first neuro-symbolic agent framework combining hybrid RAG (`SQLite FTS5` + Semantic LSA + Knowledge Graph), deterministic symbolic/numerical verification (`Julia` + `SymPy`), formal theorem proving (`Lean 4`), and cognitive mastery modeling (`FSRS` / `SM-2` + `FIRe`) for structural engineering and applied mathematics.**

---

## Overview

Large Language Models excel at explaining scientific concepts, yet they frequently hallucinate algebraic derivations, drop sign conventions in statics/mechanics of materials, or cite non-existent textbook equations.

**JADE** solves this by decoupling **natural-language reasoning** from **epistemic memory and mathematical verification**:

1. **Hybrid Local RAG & Epistemic Graph (`indexar_boveda.py`, `jade_vectores_pdf.py`, `jade_sinapsis.py`):**
   - Incremental $O(1)$ indexing over atomic Markdown/YAML knowledge notes (`SQLite FTS5` + TF-IDF/LSA semantic retrieval + 1-hop prerequisite & interdisciplinary *synapse* graph).
   - Strict source traceability: every concept, formula, and symbol is anchored to exact textbook editions, chapters, and page ranges.
2. **Tri-Layer Deterministic Verification (`run_lean.py`, `verificar_formulas.py`, `verificar_respuesta.py`, `run_julia.py`):**
   - **SymPy:** Symbolic equivalence checking, algebraic rearrangements, and dimensional consistency verification.
   - **Julia:** High-speed numerical evaluation and engineering case simulations.
   - **Lean 4:** Formal machine-checked proofs (zero `sorry`) for algebraic identities, inequalities, and structural/mathematical postulates.
3. **Cognitive Mastery & Prerequisite Propagation (`jade_state.py`, `banco_ejercicios.py`):**
   - Tracks mastery using **SM-2** and **FSRS** forgetting curves with **FIRe** (*Fractional Implicit Repetition*) propagating credit across the prerequisite DAG.
   - Co-evolutionary epistemic frontier separates verified studied material from unread reference chapters to prevent spoilers and enforce conceptual scaffolding.
4. **Model Context Protocol (`jade_mcp_server.py`):**
   - Exposes JADE's retrieval, verification, and state-management pipeline as structured MCP tools for autonomous research and tutoring agents.

---

## Repository Structure

```text
jade-neurosymbolic-stem/
├── scripts/
│   ├── jade_config.py           # Portable path & YAML schema contracts
│   ├── jade_mcp_server.py       # MCP server exposing RAG, verification & state tools
│   ├── indexar_boveda.py        # Hybrid SQLite FTS5 + LSA + 1-hop graph indexer & auditor
│   ├── jade_vectores_pdf.py     # Local semantic vector retrieval over scientific PDFs
│   ├── jade_sinapsis.py         # Interdisciplinary knowledge-bridge detector
│   ├── jade_state.py            # FSRS / SM-2 mastery state & FIRe DAG propagation
│   ├── verificar_formulas.py    # SymPy symbolic & dimensional formula verifier
│   ├── verificar_respuesta.py   # Automated student/agent solution verifier
│   ├── run_lean.py              # Lean 4 formal proof runner (zero-sorry enforcement)
│   ├── banco_ejercicios.py      # Structured engineering problem bank manager
│   ├── hook_autopilot.py        # Event-driven pipeline automation hooks
│   ├── yaml_utils.py            # Strict YAML frontmatter serializer/validator
│   └── tests/
│       └── test_jade_pipeline.py # End-to-end automated pipeline tests
├── templates/                   # Atomic note templates (concepts, formulas, procedures)
└── architecture/
    └── AGENT_SPEC.md            # Formal agent operating specification & epistemic rules
```

*(Note: Personal study vaults, copyrighted textbooks/PDFs, local `.env` files, and binary caches are intentionally excluded from this public repository.)*

---

## Configuration & Testing

Set the path to your local Markdown/Obsidian knowledge vault via environment variable:

```bash
export JADE_VAULT_ROOT="/path/to/your/knowledge-vault"
python scripts/tests/test_jade_pipeline.py
```

---

## Human-Directed AI-Assisted Engineering

Designed and maintained by **Yeltsin Jaitovich Martínez Martínez** (Architecture Program, National Autonomous University of Mexico — UNAM, FES Aragón). JADE was co-developed using human-directed agentic software engineering workflows (**Gemini / Antigravity**, **Codex / ChatGPT**, and **DeepSeek Harness**), with every mathematical verification script validated deterministically via `SymPy`, `Julia`, `Lean 4`, and automated unit tests.

**Research Roadmap:** Scaling JADE's neuro-symbolic ingestion, formal Lean 4 proof synthesis, and cross-disciplinary structural mechanics graph construction using high-throughput long-context reasoning APIs.

---

## License

Released under the [MIT License](LICENSE).
