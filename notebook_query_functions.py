import re
import unicodedata
from preprocessing import FORMAT_CONTROLS_RE, preprocess_for_search

def basic_query_clean(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Question must be a nonempty string")
    return re.sub(r"\s+", " ", FORMAT_CONTROLS_RE.sub("", unicodedata.normalize("NFKC", text))).strip()

def detect_query_variety(text, dialect_model):
    clean = basic_query_clean(text)
    arabic_letters = [c for c in clean if c.isalpha() and "ARABIC" in unicodedata.name(c, "")]
    latin_letters = [c for c in clean if c.isalpha() and "LATIN" in unicodedata.name(c, "")]
    other_letters = [c for c in clean if c.isalpha() and not any(name in unicodedata.name(c, "") for name in ["ARABIC", "LATIN"])]
    if other_letters or not (arabic_letters or latin_letters):
        raise ValueError("Unsupported or unidentifiable query script")
    if not arabic_letters:
        return {"detected_variety": "English", "detector": "latin-script-project-scope", "camel_label": None,
                "camel_scores": {}, "top_score_margin": None, "mixed_script": False}
    if dialect_model is None:
        raise RuntimeError("Arabic input requires the loaded CAMeL dialect model")
    prediction = dialect_model.predict([clean])[0]
    scores = {str(k): float(v) for k, v in prediction.scores.items()}
    ranked_scores = sorted(scores.values(), reverse=True)
    return {"detected_variety": "MSA" if prediction.top == "MSA" else "dialect",
            "detector": "CAMeL-DIDModel26", "camel_label": str(prediction.top), "camel_scores": scores,
            "top_score_margin": ranked_scores[0]-ranked_scores[1] if len(ranked_scores)>1 else None,
            "mixed_script": bool(latin_letters)}

def preprocess_query_like_passages(msa_question):
    result = preprocess_for_search(msa_question)
    if not result["tokens"]:
        raise ValueError("Question has no lexical tokens after preprocessing")
    return {"question_normalized": result["normalized"], "query_tokens": result["tokens"],
            "query_lexical": result["lexical"]}
