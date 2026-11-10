# LLM4Teach re-implementation (CS 5100 research pathway)

This is a from-scratch re-implementation of *Large Language Model as a Policy Teacher for Training Reinforcement Learning Agents* (Zhou et al., IJCAI 2024, [arXiv 2311.13373](https://arxiv.org/abs/2311.13373)). It uses small local LLMs as the teacher.

The scope, decisions, phases and experiment matrix are in [PLAN.md](PLAN.md).

## Setup (Windows, Python 3.12, NVIDIA GPU)

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

Check the install:

```bash
.venv/Scripts/python.exe scripts/check_setup.py
```
