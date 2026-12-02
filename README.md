# AI Security Purple Lab

## Overview

AI Security Purple Lab is an independent research project focused on understanding, testing, and securing AI-powered systems, with a particular emphasis on agentic AI and Large Language Models (LLMs).

The project combines offensive security research, defensive engineering, detection engineering, and automated AI evaluation through practical and reproducible laboratory scenarios.

The primary goal is not only to demonstrate vulnerabilities, but also to understand their root causes, implement effective security controls, and evaluate both security effectiveness and functional reliability.

## Research Areas

- AI Red Teaming & Blue Teaming
- Agentic AI Security
- LLM Vulnerability Research
- AI Security Testing & Evaluation
- Secure Agent Architecture
- Trust Boundaries & Authorization
- Security Observability & Execution Tracing
- Detection Engineering

## Research Methodology

Each module follows a Purple Team-oriented research methodology:

1. **Threat Modeling** — Identify attack surfaces, trust boundaries, and potential security weaknesses.
2. **Attack Simulation** — Reproduce vulnerabilities in controlled laboratory environments.
3. **Security Engineering** — Implement and evaluate defensive mechanisms.
4. **Observability** — Investigate model behavior, execution flows, and security-relevant events.
5. **Detection Engineering** — Develop behavioral detection and event correlation strategies.
6. **Testing & Evaluation** — Measure security effectiveness, functional reliability, and control limitations.
7. **Documentation** — Publish reproducible experiments, technical findings, and research articles.

## Research Principles

- Model behavior and application-level authorization should be evaluated independently.
- System prompts should not be treated as deterministic security boundaries.
- Security effectiveness does not necessarily guarantee functional reliability.
- Security findings should be supported by observable evidence and reproducible experiments.
- Experimental limitations should be documented transparently.

## Technologies

- **Development:** Python, uv, OpenAI SDK
- **AI Infrastructure:** Ollama, Local LLMs
- **Testing & Evaluation:** Pytest, Automated Security Evaluation
- **Observability:** Structured Telemetry, Execution Tracing, Context Source Mapping
- **Detection Engineering:** Sigma, Elastic EQL

## Research Publications

Detailed technical analyses, experimental results, and security findings are published on Medium as part of the **AI Security Purple Lab** series.

- [Module 01 — Agent File Access (Path Traversal)](https://github.com/AbdulkadirSadi/ai-security-purple-lab/tree/main/module01_agentic_path_traversal)
- [Module 02 — Indirect Prompt Injection](https://github.com/AbdulkadirSadi/ai-security-purple-lab/tree/main/module02_indirect_prompt_injection)

Follow the ongoing research series on [Medium](https://medium.com/@abdulkadirsady).

## Security References

- [OWASP GenAI Security Project](https://genai.owasp.org/)
- [MITRE ATLAS](https://atlas.mitre.org/)
- [MITRE ATT&CK](https://attack.mitre.org/)
- [Common Weakness Enumeration (CWE)](https://cwe.mitre.org/)

## Disclaimer

This project is intended for security research, education, and defensive development. All experiments are conducted in controlled laboratory environments using synthetic data.

The findings are specific to the evaluated models, datasets, and experimental configurations and should not be interpreted as universal security guarantees.

## Contributions & Feedback

Technical feedback, research discussions, and suggestions are always welcome.

AI Security Purple Lab is an ongoing research project, with new modules and experiments added progressively.
