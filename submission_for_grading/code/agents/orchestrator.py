# code/agents/orchestrator.py
import requests, json, time, argparse, os

def call_reader(text):
    r = requests.post('http://127.0.0.1:5100/read', json={'text': text}, timeout=20)
    return r.json()

def call_summarizer(text):
    r = requests.post('http://127.0.0.1:5200/summarize', json={'text': text}, timeout=20)
    return r.json()

def call_critic(text):
    r = requests.post('http://127.0.0.1:5300/critic', json={'text': text}, timeout=20)
    return r.json()

def call_cite_once(query, timeout=10):
    try:
        r = requests.post('http://127.0.0.1:5400/cite', json={'query': query}, timeout=timeout)
        try:
            return r.json()
        except Exception:
            return {'raw': r.text, 'status_code': r.status_code}
    except Exception as e:
        return {'error': str(e)}

def call_cite_with_retry(query, attempts=2):
    last = None
    for i in range(attempts):
        res = call_cite_once(query, timeout=15)
        last = res
        if isinstance(res, dict) and (res.get('results') or not res.get('error')):
            return res
        time.sleep(1)
    return last

def orchestrate(input_json, use_cite=True):
    txt = input_json.get('text','')
    out = {'reader':None,'summarizer':None,'critic':None,'cite':None}
    t0 = time.time()
    try:
        out['reader'] = call_reader(txt)
    except Exception as e:
        out['reader'] = {'error': str(e)}
    try:
        out['summarizer'] = call_summarizer(txt)
    except Exception as e:
        out['summarizer'] = {'error': str(e)}
    try:
        out['critic'] = call_critic(txt)
    except Exception as e:
        out['critic'] = {'error': str(e)}
    if use_cite:
        q = ' '.join(txt.split()[:12]) or ''
        out['cite'] = call_cite_with_retry(q, attempts=2)
    out['elapsed'] = time.time()-t0
    return out

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True)
    args = parser.parse_args()
    with open(args.input) as f:
        inp = json.load(f)
    res = orchestrate(inp)
    print(json.dumps(res, indent=2))