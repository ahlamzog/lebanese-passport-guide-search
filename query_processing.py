"""Notebook query routing with a corrected app-only quantity-preservation check."""
import json
from pathlib import Path
import unicodedata
from notebook_query_functions import basic_query_clean, detect_query_variety, preprocess_query_like_passages
from number_validation import number_signature

CONFIG_PATH = Path(__file__).resolve().parent / "data/query_config.json"
VALIDATION_VERSION = "arabic-english-quantities-v2"


def load_query_config(path=CONFIG_PATH):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    for name in ["GEMINI_MODEL_ID", "QUERY_PROMPT_VERSION", "QUERY_SYSTEM_PROMPT"]:
        if not isinstance(config.get(name), str) or not config[name].strip():
            raise ValueError("Invalid question configuration")
    return config


def create_gemini_client(api_key):
    from google import genai
    from google.genai import types
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60000,
        retry_options=types.HttpRetryOptions(attempts=3, initial_delay=1.0,
            max_delay=8.0, http_status_codes=[408, 429, 500, 502, 503, 504])))


def gemini_to_msa(question, variety, client, config):
    from google.genai import types
    response = client.models.generate_content(model=config["GEMINI_MODEL_ID"],
        contents=json.dumps({"detected_variety": variety, "query": question}, ensure_ascii=False),
        config=types.GenerateContentConfig(system_instruction=config["QUERY_SYSTEM_PROMPT"],
            temperature=0, max_output_tokens=512))
    candidates = response.candidates or []
    if not candidates or not str(candidates[0].finish_reason).endswith("STOP"):
        raise ValueError("Incomplete question reformulation")
    msa = (response.text or "").strip()
    if not msa or not any(c.isalpha() and "ARABIC" in unicodedata.name(c, "") for c in msa):
        raise ValueError("No Arabic question returned")
    if "```" in msa or len(msa.splitlines()) > 3:
        raise ValueError("Question reformulation requires review")
    return msa, "gemini"


def prepare_question(question, dialect_model, rewrite, config):
    detection = detect_query_variety(question, dialect_model)
    needed = detection["detected_variety"] != "MSA" or detection["mixed_script"]
    msa, provider = (rewrite(basic_query_clean(question), detection["detected_variety"])
                     if needed else (question, "unchanged-MSA"))
    processed = preprocess_query_like_passages(msa)
    before, after = number_signature(question), number_signature(msa)
    changed = before != after
    return {"question_original": question, **detection, "msa_question": msa,
        "rewrite_provider": provider, "rewrite_model": config["GEMINI_MODEL_ID"] if needed else None,
        "prompt_version": config["QUERY_PROMPT_VERSION"] if needed else None,
        "numeric_review_required": changed, "original_number_signature": before,
        "rewritten_number_signature": after, "validation_version": VALIDATION_VERSION,
        "mixed_script_warning": detection["mixed_script"],
        "status": "needs_review" if changed else "ready", **processed}
