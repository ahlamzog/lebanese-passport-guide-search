"""Run with streamlit run app.py on Python 3.11 / Linux."""
import hashlib
import json
import os
from pathlib import Path
import threading
import unicodedata
from html import escape
import streamlit as st
from search_engine import SearchEngine, DATA_DIR, resource_revision
from query_processing import (load_query_config, prepare_question, create_gemini_client,
                              gemini_to_msa, VALIDATION_VERSION)
from setup_models import load_model

BUILD_ID = "passport-guide-final-2026-12-12-v1"
st.set_page_config(page_title="Lebanese Passport Guide", page_icon="🇱🇧", layout="wide")

st.markdown("""
<style>
.stApp { background: #ffffff; color: #163b2b; }
[data-testid="stSidebar"] { background: #f2f8f4; border-right: 3px solid #007a3d; }
[data-testid="stHeader"] { background: #ffffff; }
h1, h2, h3 { color: #006b36; }
.passport-banner { height: 6px; background: #ce1126; border-radius: 4px; margin-bottom: 20px; }
.passage-title { font-size: clamp(1.5rem, 3vw, 1.9rem); font-weight: 700;
    line-height: 1.6; color: #006b36; margin: 12px 0; overflow-wrap: anywhere; }
.stApp mark { background: #e2f3e7 !important; color: #16452d !important;
    padding: 2px 4px; border-bottom: 2px solid #ce1126; }
[data-testid="stFormSubmitButton"] button { background: #ce1126; color: white; border-color: #ce1126; }
[data-testid="stLinkButton"] a { color: #006b36; border-color: #007a3d; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_engine(data_path, revision):
    # Cache the FULL resource, not metadata from a function setting module globals.
    return SearchEngine(Path(data_path))


class LockedDialectModel:
    def __init__(self, model):
        self.model = model
        self.lock = threading.Lock()

    def predict(self, texts):
        with self.lock:
            return self.model.predict(texts)


@st.cache_resource
def load_dialect_resource():
    return LockedDialectModel(load_model())


def read_api_key():
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GEMINI_API_KEY")
    except FileNotFoundError:
        return None


class PipelineError(Exception):
    def __init__(self, stage, error):
        self.stage = stage
        self.error_type = type(error).__name__
        candidate = getattr(error, "name", None)
        self.missing_name = candidate if isinstance(error, NameError) and isinstance(candidate, str) and candidate.isidentifier() else None
        code = getattr(error, "code", None)
        self.provider_code = code if isinstance(code, int) else None
        super().__init__(f"{stage} ({self.error_type})")


class MissingKeyError(Exception):
    pass


def process_question(question, engine, config, dialect_factory=None, client_factory=None):
    """Pass the index explicitly through retrieval; never rely on notebook globals."""
    from notebook_query_functions import basic_query_clean
    stage, client = "input validation", None
    try:
        clean = basic_query_clean(question)
        is_arabic = any(c.isalpha() and "ARABIC" in unicodedata.name(c, "") for c in clean)
        model = None
        if is_arabic:
            stage = "CAMeL model loading"
            model = (dialect_factory or load_dialect_resource)()

        def rewrite(text, variety):
            nonlocal stage, client
            stage = "Gemini key configuration"
            key = read_api_key()
            if not key:
                raise MissingKeyError()
            stage = "Gemini translation / reformulation"
            client = (client_factory or create_gemini_client)(key)
            return gemini_to_msa(text, variety, client, config)

        stage = "language identification and question preprocessing"
        prepared = prepare_question(clean, model, rewrite, config)
        if prepared["status"] != "ready":
            return {"prepared": prepared, "search": None, "highlight": None}
        stage = "TF-IDF retrieval"
        search = engine.retrieve_top3(prepared["query_lexical"])
        stage = "sentence highlighting"
        highlight = engine.highlight_best_sentence(prepared["query_lexical"], search["hits"][0]) if search["hits"] else None
        return {"prepared": prepared, "search": search, "highlight": highlight}
    except MissingKeyError:
        raise
    except Exception as error:
        raise PipelineError(stage, error) from None
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                # Closing an SDK client must not hide a result or the original failure.
                print("Gemini client cleanup could not complete.", flush=True)


def source_html(hit, highlight=None):
    text = hit["text"]
    if highlight and highlight.get("span") is not None:
        lo, hi = highlight["span"]
        content = escape(text[:lo]) + "<mark>" + escape(text[lo:hi]) + "</mark>" + escape(text[hi:])
    else:
        content = escape(text)
    return '<div dir="rtl" lang="ar" style="white-space:pre-wrap;line-height:1.9">' + content + '</div>'


st.markdown('<div class="passport-banner"></div>', unsafe_allow_html=True)
st.title("🇱🇧 ✈️ Lebanese Passport Guide")
st.write("اكتب سؤالك بالفصحى أو باللهجة اللبنانية أو بالإنجليزية.")
st.caption("Search official Arabic passport procedures. Results are source excerpts; no new answer is generated.")

REQUIRED_DATA = ("passages.json", "sources.json", "passage_rows.csv", "passage_vectors.npz",
                 "vectorizer_state.json", "features.csv", "preprocessing_config.json", "query_config.json")
missing_files = ["data/" + name for name in REQUIRED_DATA if not (DATA_DIR / name).is_file()]
if missing_files:
    st.error("Application files are missing: " + ", ".join(missing_files))
    st.info("Upload these files inside the data folder next to app.py, then reboot the app.")
    st.stop()

try:
    revision = resource_revision(DATA_DIR)
    with st.spinner("Preparing the search service… First startup may take a few minutes."):
        engine = load_engine(str(DATA_DIR), revision)
    config = load_query_config()  # Read JSON on each rerun, not at module import time.
    active_revision = hashlib.sha256((revision + json.dumps(config, sort_keys=True) + VALIDATION_VERSION + BUILD_ID).encode()).hexdigest()
except Exception as error:
    st.error("Search is temporarily unavailable. Please try again shortly.")
    print(f"Application setup failed ({type(error).__name__}).", flush=True)
    st.stop()

if st.session_state.get("configuration_revision") != active_revision:
    st.session_state.pop("result", None)
    st.session_state["configuration_revision"] = active_revision

with st.sidebar:
    st.header("🇱🇧 ✈️ دليل جواز السفر")
    st.write("ابحث عن إجراءات جواز السفر اللبناني والمستندات المطلوبة.")
    st.write("Ask in Arabic, Lebanese dialect or English.")
    st.caption("Open the official source below each result for full details.")
    st.divider()
    st.caption("Independent student project. Not an official government service.")

with st.form("passport_search"):
    question = st.text_area("سؤالك / Your question", max_chars=1000,
                            placeholder="شو المستندات المطلوبة لتجديد باسبور بيومتري لعشر سنين؟")
    submitted = st.form_submit_button("بحث / Search", type="primary")

if submitted:
    st.session_state.pop("result", None)
    if not question.strip() or not any(c.isalpha() for c in question):
        st.warning("Enter a question containing Arabic or English words.")
    else:
        try:
            with st.spinner("Searching… Please wait."):
                st.session_state["result"] = process_question(question.strip(), engine, config)
        except MissingKeyError:
            st.error("Translation is temporarily unavailable. Please contact the application owner.")
        except PipelineError as error:
            message = f"Processing failed at {error.stage} ({error.error_type})."
            if error.missing_name:
                message += " Undefined Python name: " + error.missing_name + "."
            if error.provider_code is not None:
                message += f" Provider code: {error.provider_code}."
            st.error("Search is temporarily unavailable. Please try again shortly.")
            print(message, flush=True)  # No raw provider exception, query or API key.

if "result" in st.session_state:
    result = st.session_state["result"]
    prepared, search = result["prepared"], result["search"]
    st.subheader("Your question / سؤالك")
    st.write("Detected variety:", prepared["detected_variety"])
    st.write("Arabic question used:", prepared["msa_question"])
    if prepared["mixed_script_warning"]:
        st.caption("Mixed Arabic/Latin input detected; names and acronyms may remain in Latin script.")
    if prepared["numeric_review_required"]:
        st.warning("Search stopped: quantities could not be verified as equivalent. Check the original and Arabic questions. Complex written numbers may require digits.")
    elif search and not search["hits"]:
        st.info("No indexed terms matched this question. Try more specific passport-procedure wording.")
    elif search:
        st.subheader("Top 3 passages / أفضل ثلاث نتائج")
        st.caption("Cosine scores measure lexical similarity, not probabilities of correctness.")
        for hit in search["hits"]:
            safe_title = escape(str(hit["title"]))
            st.markdown(f'<h3 class="passage-title" dir="auto">{hit["rank"]}. {safe_title}</h3>', unsafe_allow_html=True)
            st.markdown(f"**Similarity score / درجة التشابه: {hit['score']:.4f}**")
            st.caption(f"Passage ID: {hit['passage_id']}")
            if hit["rank"] == 1:
                highlight = result["highlight"]
                st.markdown(source_html(hit, highlight), unsafe_allow_html=True)
                if not highlight or highlight["span"] is None:
                    st.caption("No sentence has positive similarity to highlight.")
                else:
                    st.caption("The suggested answer sentence is highlighted. Read the full passage for context.")
            else:
                with st.expander("Read original passage / عرض المقطع"):
                    st.markdown(source_html(hit), unsafe_allow_html=True)
            st.link_button("Official source / المصدر الرسمي", hit["source_url"])
            st.divider()

st.divider()
st.markdown(
    "[![Developed by Ahlam Al Zoghbi]"
    "(https://img.shields.io/badge/Developed%20by-Ahlam%20Al%20Zoghbi-006b36?logo=github&logoColor=white)]"
    "(https://github.com/ahlamzog)"
)
