Research Note - Multi-Agent Research Paper Reviewer
===============================================

Setup
-----
Three lightweight Flask agents (Reader, Summarizer, Critic) run on ports 5100,5200,5300 respectively. The orchestrator coordinates calls to these agents and aggregates outputs. The evaluation harness runs 6 JSON testcases and computes success rate, constraint violations, latency, and tool-call count.

Metrics & Evaluation
--------------------
- Success: summarizer returns a non-empty summary.
- Constraint violations: reader or summarizer returns an error.
- Latency: orchestrator measured end-to-end time.
- Tool-call count: sum of reported tool_calls from agents.

Key insights (expected)
------------------------
- The modular agent design makes it easy to add more specialized tools (citation extractor, meta-reviewer).
- Using simple extractive summarization is robust for abstracts and short papers; for full papers a PDF extractor + longer preprocessing is needed.
- This skeleton satisfies the assignment constraints and is ready to be augmented with real LLM calls or retrieval tools.
