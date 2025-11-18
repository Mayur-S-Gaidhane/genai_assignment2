# code/agents/cite_server.py
from flask import Flask, request, jsonify
import requests, xml.etree.ElementTree as ET
app = Flask(__name__)
tool_calls = {'arxiv_api':0}

@app.route('/cite', methods=['POST'])
def cite():
    data = request.json or {}
    query = data.get('query','')
    if not query:
        return jsonify({'error':'no query provided'}), 400
    # call arXiv API (simple search)
    params = {'search_query': query, 'start':0, 'max_results':3}
    try:
        r = requests.get('http://export.arxiv.org/api/query', params=params, timeout=10)
    except Exception as e:
        return jsonify({'error':'arxiv_fetch_error','details': str(e)}), 502
    if r.status_code != 200:
        return jsonify({'error':'arxiv fetch failed','status': r.status_code}), 502
    tool_calls['arxiv_api'] += 1
    # parse titles from XML feed
    try:
        root = ET.fromstring(r.text)
        ns = {'atom':'http://www.w3.org/2005/Atom'}
        entries = []
        for entry in root.findall('atom:entry', ns):
            title_el = entry.find('atom:title', ns)
            id_el = entry.find('atom:id', ns)
            title = title_el.text.strip() if title_el is not None else ''
            idn = id_el.text.strip() if id_el is not None else ''
            entries.append({'title': title, 'id': idn})
        return jsonify({'results': entries, 'tool_calls': tool_calls.copy()})
    except Exception as e:
        return jsonify({'error':'parse_error','details': str(e) }), 500

if __name__=='__main__':
    app.run(host='0.0.0.0', port=5400)
