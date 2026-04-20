import os
from flask import Flask, request, jsonify, Response
import requests, json, time
from dotenv import load_dotenv

load_dotenv()

CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY", "")
CEREBRAS_MODEL = os.getenv("CEREBRAS_MODEL", "llama3.1-8b")

app = Flask(__name__)

def normalize_messages(messages):
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list): c = "\n".join(i.get("text", "") for i in c if i.get("type") == "text")
        out.append({"role": m.get("role"), "content": c})
    return out

def forward(data):
    data.pop("tools", None)
    data.pop("tool_choice", None)

    msgs = normalize_messages(data["messages"]) if "messages" in data else [{"role": "user", "content": data.get("prompt", "")}]
    if not any(m["role"] == "system" for m in msgs):
        msgs.insert(0, {"role": "system", "content": "Respond in plain text only."})

    payload = {
        "model": CEREBRAS_MODEL,
        "messages": msgs,
        "max_tokens": data.get("max_tokens") or data.get("max_completion_tokens", 800),
        "stream": False
    }

    try:
        return requests.post(
            "https://api.cerebras.ai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {CEREBRAS_API_KEY}",
                "Content-Type": "application/json"
            },
            json=payload
        ).json()
    except Exception as e:
        return {"error": str(e)}

@app.route("/v1/chat/completions", methods=["POST"])
@app.route("/chat/completions", methods=["POST"])
def chat():
    data = request.json
    r = forward(data)
    if "error" in r: return jsonify(r), 500
    content = r["choices"][0]["message"].get("content", "")
    now = int(time.time())
    model = CEREBRAS_MODEL
    if not data.get("stream", False):
        return jsonify({
            "id": f"gen-{now}",
            "object": "chat.completion",
            "created": now,
            "model": model,
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "native_finish_reason": "stop",
                "message": {"role": "assistant", "content": content}
            }],
            "usage": {
                "prompt_tokens": r.get("usage", {}).get("prompt_tokens", 0),
                "completion_tokens": r.get("usage", {}).get("completion_tokens", 0),
                "total_tokens": r.get("usage", {}).get("total_tokens", 0)
            }
        })

    def gen():
        for w in content.split():
            yield f"data: {json.dumps({'id':f'gen-{now}','object':'chat.completion.chunk','created':now,'model':model,'choices':[{'index':0,'delta':{'content':w+' '},'finish_reason':None}]})}\n\n"
            time.sleep(0.01)
        yield f"data: {json.dumps({'id':f'gen-{now}','object':'chat.completion.chunk','created':now,'model':model,'choices':[{'index':0,'delta':{},'finish_reason':'stop'}]})}\n\n"
        yield "data: [DONE]\n\n"

    return Response(gen(), mimetype="text/event-stream")

@app.route("/v1/models", methods=["GET"])
def models():
    return jsonify({"object": "list", "data": [{"id": CEREBRAS_MODEL, "object": "model"}]})

@app.route("/v1/completions", methods=["POST"])
def completions():
    r = forward(request.json)
    if "error" in r:
        return jsonify(r), 500
    return jsonify({
        "id": f"gen-{int(time.time())}",
        "object": "text_completion",
        "choices": [{"text": r["choices"][0]["message"]["content"], "index": 0, "finish_reason": "stop"}]
    })

if __name__ == "__main__":
    app.run(port=11434, threaded=True)
