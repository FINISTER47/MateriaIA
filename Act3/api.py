from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
import json

app = Flask(__name__)

# ── Cargar metadatos ─────────────────────────────────────────────────────────
with open("metadata_rnn.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

block_size = meta["block_size"]
stoi = meta["stoi"]
itos = {int(k): v for k, v in meta["itos"].items()}

# ── Cargar modelo ────────────────────────────────────────────────────────────
model = tf.keras.models.load_model("modelo_rnn_c.keras")
print("Modelo cargado correctamente.")

# ── Helpers ──────────────────────────────────────────────────────────────────
def encode(s):
    # Ignora caracteres fuera del vocabulario (robustez)
    return [stoi[c] for c in s if c in stoi]

def decode(ids):
    return "".join(itos.get(i, "?") for i in ids)

def complete(prompt, max_new_tokens=80, temperature=0.7):
    ids = encode(prompt)
    if not ids:
        return prompt
    for _ in range(max_new_tokens):
        contexto = ids[-block_size:]
        if len(contexto) < block_size:
            contexto = [ids[0]] * (block_size - len(contexto)) + contexto
        x = np.array(contexto, dtype=np.int64).reshape(1, block_size)
        logits = model(x, training=False).numpy()[0, -1, :]
        logits = logits / max(temperature, 1e-6)
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        next_id = int(np.random.choice(len(probs), p=probs))
        ids.append(next_id)
    return decode(ids)

# ── Endpoint principal ────────────────────────────────────────────────────────
@app.route("/complete", methods=["POST"])
def complete_endpoint():
    """
    Recibe JSON: { "prompt": "int calc", "max_tokens": 80, "temperature": 0.7 }
    Devuelve  : { "completion": "int calcular_promedio..." }
    """
    data = request.get_json()
    prompt      = data.get("prompt", "")
    max_tokens  = int(data.get("max_tokens", 80))
    temperature = float(data.get("temperature", 0.7))

    result = complete(prompt, max_new_tokens=max_tokens, temperature=temperature)
    return jsonify({"completion": result})

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "vocab_size": len(stoi)})

if __name__ == "__main__":
    print("API iniciada en http://localhost:5000")
    print("Endpoint: POST /complete")
    app.run(host="0.0.0.0", port=5000, debug=False)