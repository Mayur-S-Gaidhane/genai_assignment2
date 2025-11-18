from flask import Flask, request, jsonify
app = Flask(__name__)
tool_calls = {'heuristic_checks':0}

def simple_critic(text):
    tool_calls['heuristic_checks'] += 1
    critique = []
    score = 0.5
    if len(text.split()) < 50:
        critique.append('Too short; lacks detail')
        score -= 0.2
    if 'results' not in text.lower():
        critique.append('No results section found')
        score -= 0.1
    if 'method' not in text.lower() and 'approach' not in text.lower():
        critique.append('Methodology not described')
        score -= 0.1
    return {'critique': critique, 'score': max(0.0, score), 'tool_calls': tool_calls.copy()}

@app.route('/critic', methods=['POST'])
def critic():
    data = request.json or {}
    text = data.get('text','')
    if not text:
        return jsonify({'error':'no text'}), 400
    return jsonify(simple_critic(text))
if __name__=='__main__':
    app.run(host='0.0.0.0', port=5300)
