# app.py
import os
import tempfile
import base64
import traceback
from flask import Flask, request, jsonify
from flask_cors import CORS
import requests

# gradio_client (used for convenience); keep as optional fallback
from gradio_client import Client, handle_file

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# Configure via env vars
SPACE_ID = os.environ.get("SPACE_ID", "mohamed12ahmed/Ilaria_Upscaler")
HF_TOKEN = os.environ.get("HF_TOKEN")  # if private space, set this in host's secrets

# convenience: build space host URL like: username-spacename.hf.space
def space_host_from_id(space_id: str) -> str:
    # convert "user/Space_Name" -> "user-space-name.hf.space"
    host = space_id.replace("/", "-").replace("_", "-").lower()
    return f"https://{host}.hf.space"

SPACE_HOST = space_host_from_id(SPACE_ID)
# API endpoint for the realesrgan API (as per your Colab client.predict api_name="/realesrgan")
SPACE_REALESRGAN_URL = f"{SPACE_HOST}/run/realesrgan"

# --- helper to call the space via gradio_client (preferred) ---
def call_space_via_gradio(temp_path, model_name, denoise_strength, face_enhance, outscale):
    client = Client(SPACE_ID)
    # note: argument names must match what the Space expects; we follow your colab example
    res = client.predict(
        img=handle_file(temp_path),
        model_name=model_name,
        denoise_strength=denoise_strength,
        face_enhance=face_enhance,
        outscale=outscale,
        api_name="/realesrgan"
    )
    return res

# --- fallback direct HTTP call to the Space endpoint (useful for private with token) ---
def call_space_via_requests(image_b64, model_name, denoise_strength, face_enhance, outscale):
    payload = {
        "data": [
            f"data:image/png;base64,{image_b64}",
            model_name,
            denoise_strength,
            face_enhance,
            outscale
        ]
    }
    headers = {"Content-Type": "application/json"}
    if HF_TOKEN:
        headers["Authorization"] = f"Bearer {HF_TOKEN}"
    resp = requests.post(SPACE_REALESRGAN_URL, json=payload, headers=headers, timeout=120)
    resp.raise_for_status()
    return resp.json()

# --- Utility: normalize result into base64 string ---
def normalize_result_to_base64(result):
    """
    result can be:
      - a base64 data URI string like "data:image/png;base64,...."
      - a dict with 'data' or 'path' depending on Space response
      - a raw path (string) (gradio_client may return a local path)
    We try to return a base64 string (without data:... prefix) or None.
    """
    try:
        # if it's a data URI:
        if isinstance(result, str) and result.startswith("data:image"):
            return result.split(",", 1)[1]
        # if response is a dict or list:
        if isinstance(result, dict):
            # maybe has "data" or "path"
            if "data" in result and isinstance(result["data"], str) and result["data"].startswith("data:image"):
                return result["data"].split(",", 1)[1]
            if "path" in result:
                # try to read file if exists locally
                p = result["path"]
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        return base64.b64encode(f.read()).decode()
        if isinstance(result, list) and len(result) > 0:
            # typical: ["data:image/png;base64,...."]
            first = result[0]
            if isinstance(first, str) and first.startswith("data:image"):
                return first.split(",", 1)[1]
            if isinstance(first, dict) and "data" in first and first["data"].startswith("data:image"):
                return first["data"].split(",", 1)[1]
        # if it's a plain file path string:
        if isinstance(result, str) and os.path.exists(result):
            with open(result, "rb") as f:
                return base64.b64encode(f.read()).decode()
    except Exception:
        app.logger.error("normalize_result_to_base64 failed:\n" + traceback.format_exc())
    return None

# --- Endpoint for Flutter to call ---
@app.route("/upscale", methods=["POST"])
def upscale():
    try:
        # Accept multipart file (key: 'img') or JSON with base64 under 'img'
        # also accept optional form fields: model_name, denoise_strength, face_enhance, outscale
        model_name = request.form.get("model_name", "RealESRGAN_x4plus_anime_6B")
        denoise_strength = float(request.form.get("denoise_strength", 0.5))
        face_enhance = request.form.get("face_enhance", "false").lower() in ("1", "true", "yes")
        outscale = int(request.form.get("outscale", 4))

        # get file
        if "img" in request.files:
            f = request.files["img"]
            suffix = os.path.splitext(f.filename)[1] or ".png"
            tmpf = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            f.save(tmpf.name)
            tmpf.close()

            # Try gradio_client first (works like your Colab)
            try:
                result = call_space_via_gradio(tmpf.name, model_name, denoise_strength, face_enhance, outscale)
            except Exception as e_gr:
                app.logger.warning("gradio_client call failed, trying direct HTTP. error: %s", str(e_gr))
                # fallback: read bytes and do requests call (useful if need token)
                with open(tmpf.name, "rb") as rb:
                    image_b64 = base64.b64encode(rb.read()).decode()
                resp_json = call_space_via_requests(image_b64, model_name, denoise_strength, face_enhance, outscale)
                result = resp_json.get("data", [None])[0] if isinstance(resp_json, dict) else resp_json

            # normalize and return base64
            b64 = normalize_result_to_base64(result)
            if not b64:
                return jsonify({"error": "Could not parse model response", "raw": str(result)}), 500
            return jsonify({"image_base64": b64})

        else:
            # maybe JSON with base64 provided
            data = request.get_json(silent=True) or {}
            img_b64 = data.get("img") or data.get("image") or data.get("image_base64")
            if img_b64:
                # if data uri present, strip prefix
                if img_b64.startswith("data:image"):
                    img_b64 = img_b64.split(",", 1)[1]
                resp_json = call_space_via_requests(img_b64, model_name, denoise_strength, face_enhance, outscale)
                result = resp_json.get("data", [None])[0] if isinstance(resp_json, dict) else resp_json
                b64 = normalize_result_to_base64(result)
                if not b64:
                    return jsonify({"error": "Could not parse model response", "raw": str(result)}), 500
                return jsonify({"image_base64": b64})
            return jsonify({"error": "No image provided"}), 400

    except Exception as e:
        app.logger.error("upscale error: %s\n%s", str(e), traceback.format_exc())
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    # debug False on production
    app.run(host="0.0.0.0", port=port, debug=False)
