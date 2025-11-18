#!/usr/bin/env python3
import os, json, time, csv
ROOT = os.path.dirname(os.path.dirname(__file__))  # project root
TEST_DIR = os.path.join(ROOT, 'eval', 'tests')
ARXIV_DIR = os.path.join(ROOT, 'eval', 'tests_arxiv')
OUT = os.path.join(ROOT, 'eval', 'results.csv')

def discover_tests():
    tests = []
    if os.path.exists(TEST_DIR):
        tests += [os.path.join('tests', f) for f in sorted(os.listdir(TEST_DIR)) if f.endswith('.json')]
    if os.path.exists(ARXIV_DIR):
        tests += [os.path.join('tests_arxiv', f) for f in sorted(os.listdir(ARXIV_DIR)) if f.endswith('.json')]
    return tests

print("Discovering tests...")
tests = discover_tests()
for t in tests:
    print(" -", t)

rows = []
import code.agents.orchestrator as orch

for t in tests:
    full = os.path.join(ROOT, 'eval', t)   # FIX: ensure path points inside eval/
    try:
        with open(full) as f:
            inp = json.load(f)
    except Exception as e:
        print("FAILED to open", full, ":", e)
        rows.append([t, 0, 1, -1, 0])
        continue
    try:
        t0 = time.time()
        res = orch.orchestrate(inp)
        elapsed = res.get('elapsed', -1)
        success = 1 if ('summarizer' in res and res['summarizer'].get('summary')) else 0
        violations = 0
        if 'error' in res.get('reader', {}):
            violations += 1
        tool_calls = 0
        for k in ['reader','summarizer','critic','cite']:
            c = res.get(k, {}).get('tool_calls', {})
            for v in c.values():
                if isinstance(v, int):
                    tool_calls += v
        rows.append([t, success, violations, elapsed, tool_calls])
        print("OK:", t, " success=", success, " violations=", violations, " elapsed=", elapsed, " tool_calls=", tool_calls)
    except Exception as e:
        print("EXCEPTION while running orchestrator on", t)
        import traceback
        traceback.print_exc()
        rows.append([t, 0, 1, -1, 0])

with open(OUT,'w',newline='') as f:
    w = csv.writer(f)
    w.writerow(['test','success','violations','elapsed','tool_calls'])
    w.writerows(rows)

print("Wrote", OUT)
