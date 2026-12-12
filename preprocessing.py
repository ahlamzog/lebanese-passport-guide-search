"""Final notebook preprocessing with lazy, locked CAMeL access."""
import threading
_MORPHOLOGY_LOCK = threading.RLock()
_MORPHOLOGY_MODEL_INSTANCE = None

def _get_disambiguator():
    global _MORPHOLOGY_MODEL_INSTANCE
    with _MORPHOLOGY_LOCK:
        if _MORPHOLOGY_MODEL_INSTANCE is None:
            from setup_models import load_morphology_model
            _MORPHOLOGY_MODEL_INSTANCE = load_morphology_model()
        return _MORPHOLOGY_MODEL_INSTANCE

import re

import unicodedata

from collections import Counter

PREPROCESSING_CONFIG = {
    "version": "arabic-morphology-v2",
    "unicode_form": "NFKC",
    "normalize_alef": True,
    "normalize_alef_maksura": False,
    "normalize_teh_marbuta": False,
    "remove_stopwords": False,
    "morphological_segmentation": True,
    "lemmatization": True,
    "preserve_line_breaks": True,
}

ARABIC_DIACRITICS_RE = re.compile(r"[\u064b-\u0652\u0670]")

FORMAT_CONTROLS_RE = re.compile(r"[\u061c\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]")

DIGIT_MAP = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬",
    "01234567890123456789.,"
)

ALEF_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})

def normalize_arabic_for_lexical(text):
    """Return a search copy; never mutate original source strings."""
    if not isinstance(text, str):
        raise TypeError("Expected a string; inspect missing values instead of replacing them silently.")
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = FORMAT_CONTROLS_RE.sub("", text)
    text = text.replace("ـ", "")
    text = ARABIC_DIACRITICS_RE.sub("", text)
    text = text.translate(ALEF_MAP).translate(DIGIT_MAP).lower()
    return "\n".join(re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")).strip()

TOKEN_RE = re.compile(r"[0-9]+(?:[.,/:-][0-9]+)*|[^\W_]+|[^\w\s]", re.UNICODE)

def tokenize_lexical(text):
    """Tokenize an already normalized string without splitting Arabic clitics."""
    return TOKEN_RE.findall(text)

def lexical_tokens(tokens):
    return [token for token in tokens
            if any(ch.isalnum() for ch in token) or token in {"×", "%"}]

from functools import lru_cache

from camel_tools.disambig.mle import MLEDisambiguator

from camel_tools.morphology.database import MorphologyDB

from camel_tools.morphology.analyzer import Analyzer

from camel_tools.utils.charmap import CharMapper

from importlib.metadata import version as package_version

MORPHOLOGY_MODEL = "calima-msa-r13"

PROTECTED_MORPH_WORDS = {
    "لا", "لم", "لن", "لما", "ليس", "ليست", "غير", "دون",
    "صفر", "واحد", "واحدة", "احد", "احدى", "اثنان", "اثنين", "اثنتان", "اثنتين",
    "اثنا", "اثني", "اثنتا", "اثنتي", "ثلاث", "ثلاثة", "اربع", "اربعة",
    "خمس", "خمسة", "ست", "ستة", "سبع", "سبعة", "ثمان", "ثماني", "ثمانية",
    "تسع", "تسعة", "عشر", "عشرة", "عشرون", "عشرين", "ثلاثون", "ثلاثين",
    "اربعون", "اربعين", "خمسون", "خمسين", "ستون", "ستين", "سبعون", "سبعين",
    "ثمانون", "ثمانين", "تسعون", "تسعين", "مئة", "مائة", "مئتان", "مئتين",
    "الف", "الفان", "الفين", "الاف", "مليون", "ملايين", "مليار", "مليارات"
}

def _search_piece(text):
    """Apply the project's normalization to one model-produced piece."""
    return lexical_tokens(tokenize_lexical(normalize_arabic_for_lexical(text)))

def _analysis_word_tokens(text):
    """Tokenize before alef normalization so analysis sees the Arabic spelling."""
    clean = unicodedata.normalize("NFKC", text)
    clean = FORMAT_CONTROLS_RE.sub("", clean).replace("ـ", "")
    clean = ARABIC_DIACRITICS_RE.sub("", clean).translate(DIGIT_MAP)
    return lexical_tokens(tokenize_lexical(clean))

def _is_arabic_word(token):
    return bool(token) and all(
        ch.isalpha() and "ARABIC" in unicodedata.name(ch, "") for ch in token
    )

@lru_cache(maxsize=20000)
def morphology_record(token):
    """Analyze a word once and retain the actual segmentation/lemma for review."""
    surface_tokens = tuple(_search_piece(token))
    record = {"surface": token, "segmented_tokens": surface_tokens,
              "tokens": surface_tokens, "d3tok": None, "lemma": None}
    if not _is_arabic_word(token):
        return {**record, "analysis_status": "non_arabic_preserved"}
    if normalize_arabic_for_lexical(token) in PROTECTED_MORPH_WORDS:
        return {**record, "analysis_status": "protected"}
    with _MORPHOLOGY_LOCK:
        prediction = _get_disambiguator().disambiguate([token])[0]
    if not prediction.analyses:
        return {**record, "analysis_status": "no_analysis_surface_fallback"}
    analysis = prediction.analyses[0].analysis
    d3 = analysis.get("d3tok", "")
    lemma = re.sub(r"_\d+$", "", analysis.get("lex", ""))
    if not d3 or d3 in {"na", "NOAN"}:
        return {**record, "d3tok": d3, "lemma": lemma,
                "analysis_status": "no_d3_surface_fallback"}
    # D3 uses '_' between parts and '+' to mark attached clitics.
    # Keep the clitics; remove only these annotation markers.
    pieces = [piece for piece in d3.split("_") if piece]
    cores = [i for i, piece in enumerate(pieces)
             if not piece.startswith("+") and not piece.endswith("+")]
    segmented = tuple(t for piece in pieces for t in _search_piece(piece.replace("+", "")))
    lemma_pieces = list(pieces)
    status = "segmented_and_lemmatized"
    # Use the lemma and segmentation from the SAME analysis. Replacing only
    # its core keeps the surrounding conjunctions, prepositions and pronouns.
    if len(cores) == 1 and _search_piece(lemma) and lemma not in {"na", "NOAN"}:
        core = pieces[cores[0]]
        if normalize_arabic_for_lexical(core) in PROTECTED_MORPH_WORDS:
            lemma = core
        lemma_pieces[cores[0]] = lemma
    else:
        status = "lemma_unavailable_keep_segmentation"
    tokens = tuple(t for piece in lemma_pieces for t in _search_piece(piece.replace("+", "")))
    return {"surface": token, "segmented_tokens": segmented or surface_tokens,
            "tokens": tokens or segmented or surface_tokens,
            "d3tok": d3, "lemma": lemma, "analysis_status": status}

def preprocess_for_search(text):
    """Shared single pipeline for passage titles/bodies, queries and sentences."""
    normalized = normalize_arabic_for_lexical(text)
    tokens = [part for token in _analysis_word_tokens(text)
              for part in morphology_record(token)["tokens"]]
    return {"normalized": normalized, "tokens": tokens, "lexical": " ".join(tokens)}

PREPROCESSING_CONFIG.update({
    "version": "arabic-morphology-v2", "mode": "clitic_lemma",
    "morphological_segmentation": True, "lemmatization": True,
    "morphology_model": MORPHOLOGY_MODEL, "segmentation_scheme": "d3tok",
    "lemma_feature": "lex", "lemma_sense_suffix_removed": True,
    "analysis_before_alef_normalization": True,
    "analyzer_lookup_normalization": "tatweel-only",
    "clitics_retained": True, "unknown_word_policy": "keep_normalized_surface",
    "protected_morph_words": sorted(PROTECTED_MORPH_WORDS),
    "camel_tools_version": package_version("camel-tools"),
})
