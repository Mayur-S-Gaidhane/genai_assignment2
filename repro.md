# Repro Instructions (detailed)

1. Create Conda env:
   ```bash
   conda env create -f environment.yml -n sisa_env
   conda activate sisa_env
   ```

2. Quick debug SISA:
   ```bash
   python3 -m code.sisa.run_quick_debug
   ```

3. Full SISA experiments (configure `code/sisa/config.yaml`, then run):
   ```bash
   python3 -m code.sisa.run_full_experiment
   python3 -m code.sisa.plot_results
   ```

4. Start Part 2 agents (three terminals or use run_agents.sh):
   ```bash
   bash run_agents.sh
   ```
   This launches three Flask servers on ports 5100 (Reader), 5200 (Summarizer), 5300 (Critic).

5. Run the orchestrator on a single input (example):
   ```bash
   python3 -m code.agents.orchestrator --input eval/tests_arxiv/arxiv_test_1.json
   ```

6. Run evaluation harness (runs 6 JSON testcases and produces `eval/results.csv`):
   ```bash
   python3 -m eval.run_eval
   cat eval/results.csv
   ```

Notes:
- The code is written to run on CPU; adjust config if you have GPU-enabled PyTorch.
- All scripts are runnable as modules (use `python3 -m ...` from project root).
