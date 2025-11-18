from flask import Flask, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
app = Flask(__name__)
tool_calls = {'tfidf':0}

def simple_extractive_summary(text, max_sents=3):
    sents = [s.strip() for s in text.split('.') if s.strip()]
    if len(sents)<=max_sents:
        return '. '.join(sents)
    vec = TfidfVectorizer().fit_transform(sents)
    scores = np.asarray(vec.sum(axis=1)).ravel()
    top = scores.argsort()[-max_sents:][::-1]
    summary = '. '.join([sents[i] for i in sorted(top)])
    tool_calls['tfidf'] += 1
    return summary

@app.route('/summarize', methods=['POST'])
def summarize():
    data = request.json or {}
    text = data.get('text','')
    if not text:
        return jsonify({'error':'no text'}), 400
    summary = simple_extractive_summary(text, max_sents=3)
    return jsonify({'summary':summary, 'tool_calls': tool_calls.copy()})
if __name__=='__main__':
    app.run(host='0.0.0.0', port=5200)
