from flask import Flask, request, jsonify
import io, os, json
from PyPDF2 import PdfReader
app = Flask(__name__)
tool_calls = {'pdf_read':0, 'text_read':0}

def extract_text_from_pdf_bytes(b):
    try:
        reader = PdfReader(io.BytesIO(b))
        txt = []
        for p in reader.pages:
            txt.append(p.extract_text() or '')
        tool_calls['pdf_read'] += 1
        return '\n'.join(txt)
    except Exception as e:
        return ''

@app.route('/read', methods=['POST'])
def read():
    data = request.json or {}
    text = data.get('text', None)
    pdf_b64 = data.get('pdf_b64', None)
    out = {}
    if pdf_b64:
        import base64
        b = base64.b64decode(pdf_b64)
        text = extract_text_from_pdf_bytes(b)
    if text:
        tool_calls['text_read'] += 1
        # simple split into sections by double newlines
        sections = [s.strip() for s in text.split('\n\n') if s.strip()][:10]
        out['sections'] = sections
        out['tool_calls'] = tool_calls.copy()
        return jsonify(out)
    return jsonify({'error':'no text provided'}), 400

if __name__=='__main__':
    app.run(host='0.0.0.0', port=5100)
