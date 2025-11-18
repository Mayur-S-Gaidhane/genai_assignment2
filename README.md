# Foundation Models & GenAI - Assignment (Complete)

This repository contains a complete implementation for **Part 1: SISA Machine Unlearning** (Purchase-100 synthetic) and **Part 2: Research Paper Reviewer (Multi-Agent System)** that meets the assignment requirements.

## Quick setup (WSL + Conda)
1. Create environment:
   ```bash
   conda env create -f environment.yml -n sisa_env
   conda activate sisa_env
   ```
2. Run quick baseline (short debug):
   ```bash
   python3 -m code.sisa.run_quick_debug
   ```
3. Run full SISA experiments (may take time on CPU):
   ```bash
   python3 -m code.sisa.run_full_experiment
   python3 -m code.sisa.plot_results
   ```
4. Start agents for Part 2 (in separate terminals):
   ```bash
   python3 -m code.agents.reader_server
   python3 -m code.agents.summarizer_server
   python3 -m code.agents.critic_server
   ```
   Or start all with `bash run_agents.sh` (provided).
5. Run orchestrator / evaluation harness:
   ```bash
   python3 -m code.agents.orchestrator --input eval/tests_arxiv/arxiv_test_1.json
   python3 -m eval.run_eval
   ```

See `ARCH.md`, `repro.md`, `research_note.md` and `report.pdf` for more details.
