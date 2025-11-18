# ARCH.md - Research Paper Reviewer (1 page)

Agents (3):
- Reader (port 5100): ingests raw text or PDF (base64), extracts sections. Tool: PyPDF2 PDF extraction, file I/O.
- Summarizer (port 5200): extractive summarizer using TF-IDF (scikit-learn). Tool: TfidfVectorizer.
- Critic (port 5300): heuristic critic that checks presence of 'method'/'results' keywords, returns critique and score. Tool: heuristic checks (text analysis).

Message schema (JSON):
- Input to Reader: {"text": "..."} or {"pdf_b64": "..."}
- Reader output: {"sections": [...], "tool_calls": {...} }
- Summarizer input: {"text": "..."}
- Summarizer output: {"summary": "...", "tool_calls": {...} }
- Critic input: {"text": "..."}
- Critic output: {"critique": [...], "score": float, "tool_calls": {...} }

Orchestration flow:
1. Client sends paper text to orchestrator.
2. Orchestrator calls Reader -> Summarizer -> Critic (sequential).
3. Aggregated JSON returned with timings and tool_call counts.
