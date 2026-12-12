"""Offline regression checks. No real API key, model download or provider call."""
from pathlib import Path
import importlib
import sys
from types import SimpleNamespace, ModuleType
import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from number_validation import numbers_preserved
from search_engine import SearchEngine
from query_processing import load_query_config, prepare_question, create_gemini_client


@pytest.fixture(scope="module")
def index():
    return SearchEngine(ROOT / "data")


@pytest.mark.parametrize("original,rewritten,equal", [
    ("شو المستندات المطلوبة لتجديد باسبور بيومتري لعشر سنين", "ما المستندات المطلوبة لتجديد جواز سفر بيومتري لـ 10 سنوات", True),
    ("لعشر سنين", "لخمس سنوات", False),
    ("10 سنوات", "عشر سنوات", True),
    ("١٠ سنوات", "۱۰ سنوات", True),
    ("خمسة سنوات", "5 سنوات", True),
    ("اثنتا عشرة سنة", "12 سنة", True),
    ("ثلاث عشرة سنة", "13 سنة", True),
    ("ثلاث عشرة سنة", "10 سنوات", False),
    ("ثلاث وعشرة", "13", False),
    ("خمسة وعشرون سنة", "25 سنة", True),
    ("خمسة و عشرين سنة", "25 سنة", True),
    ("twenty-five years", "25 سنة", True),
    ("ten years", "عشر سنوات", True),
    ("fifty years", "50 سنة", True),
    ("4.50 × 3.50", "٤٫٥ × ٣٫٥", True),
    ("6,000,000", "٦٠٠٠٠٠٠", True),
    ("10 سنوات و5 سنوات", "5 سنوات و10 سنوات", False),
    ("لا يوجد عدد", "10 سنوات", False),
    ("10 سنوات", "بلا مدة", False),
    ("مئة وعشر سنوات", "10 سنوات", False),
    ("one hundred years", "10 سنوات", False),
    ("12/09/2023", "12/09/2024", False),
])
def test_quantity_comparison(original, rewritten, equal):
    assert numbers_preserved(original, rewritten) is equal


def test_index_state_and_all_passages(index):
    assert index.summary == {"passages":56, "terms":686, "nonzero_weights":2261}
    assert np.allclose(index.vectorizer.transform(index.documents).toarray(), index.vectors.toarray())
    for pid, document in zip(index.passage_ids, index.documents):
        search = index.retrieve_top3(document)
        assert len(search["hits"]) == 3
        assert search["hits"][0]["score"] > .999999
        highlight = index.highlight_best_sentence(document, index.passages[pid])
        if highlight["span"]:
            lo, hi = highlight["span"]
            assert index.passages[pid]["text"][lo:hi] == highlight["sentence"]
        assert all(hit["source_url"].startswith("https://www.general-security.gov.lb/") for hit in search["hits"])
    assert index.retrieve_top3("")["search_status"] == "empty_query"
    assert index.retrieve_top3("zzzz_nonexistent_999xyz")["search_status"] == "zero_vector"


def test_no_notebook_index_globals_after_reload(index):
    import search_engine
    before = index.retrieve_top3("جواز السفر")
    reloaded = importlib.reload(search_engine)
    assert not any(hasattr(reloaded, n) for n in ["tfidf_vectorizer", "X_passages_tfidf", "tfidf_passage_ids", "passage_lookup"])
    assert index.retrieve_top3("جواز السفر") == before
    assert reloaded.SearchEngine(ROOT / "data").retrieve_top3("جواز السفر") == before


class FakeDialect:
    def predict(self, texts):
        label = "BEI" if "شو" in texts[0] else "MSA"
        return [SimpleNamespace(top=label, scores={"MSA":.1 if label=="BEI" else .9, "BEI":.9 if label=="BEI" else .1})]


def test_routing_numeric_review_and_no_msa_rewrite():
    config = load_query_config()
    did = FakeDialect()
    original = "شو المستندات المطلوبة لتجديد باسبور بيومتري لعشر سنين"
    rewritten = "ما المستندات المطلوبة لتجديد جواز سفر بيومتري لـ 10 سنوات"
    p = prepare_question(original, did, lambda *_:(rewritten,"mock"), config)
    assert p["status"] == "ready"
    assert p["original_number_signature"] == p["rewritten_number_signature"] == ["value:10"]
    bad = prepare_question(original, did, lambda *_:("ما المستندات المطلوبة لمدة 5 سنوات؟","mock"), config)
    assert bad["status"] == "needs_review"
    p = prepare_question("ما قياس الصورة؟", did, lambda *_:pytest.fail("MSA should not be rewritten"), config)
    assert p["rewrite_provider"] == "unchanged-MSA"
    p = prepare_question("What photo is used?", None, lambda *_:("ما الصورة المعتمدة؟","mock"), config)
    assert p["detected_variety"] == "English"


def test_sdk_client_construction_only(monkeypatch):
    # Test SDK configuration without the preparation environment's local SOCKS proxy.
    for name in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]:
        monkeypatch.delenv(name, raising=False)
    client = create_gemini_client("offline-placeholder-not-a-real-key")
    client.close()  # No requests are sent by constructing or closing the client.


def test_missing_model_download_branch(monkeypatch):
    import setup_models
    class FakePretrainedError(Exception):
        pass
    calls = []
    fake = object()
    class FakeDID:
        @staticmethod
        def pretrained():
            calls.append("load")
            if len(calls) == 1:
                raise FakePretrainedError()
            return fake
    modules = {"camel_tools": ModuleType("camel_tools"),
               "camel_tools.dialectid": ModuleType("camel_tools.dialectid"),
               "camel_tools.dialectid.common": ModuleType("camel_tools.dialectid.common")}
    modules["camel_tools.dialectid"].DIDModel26 = FakeDID
    modules["camel_tools.dialectid.common"].PretrainedModelError = FakePretrainedError
    for name, module in modules.items():monkeypatch.setitem(sys.modules, name, module)
    commands = []
    monkeypatch.setattr(setup_models.shutil,"which",lambda _:"/fake/camel_data")
    monkeypatch.setattr(setup_models.subprocess,"run",lambda command,**kw:commands.append(command))
    assert setup_models.load_model() is fake
    assert commands == [["/fake/camel_data","--update"],["/fake/camel_data","--install","dialectid-model26"]]


def test_streamlit_submissions_reruns_and_safe_error(monkeypatch, capsys):
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    import setup_models, query_processing, search_engine
    st.cache_resource.clear()
    monkeypatch.setenv("GEMINI_API_KEY", "offline-placeholder-not-a-real-key")
    monkeypatch.setattr(setup_models,"load_model",lambda:FakeDialect())
    class FakeModels:
        def generate_content(self, **kwargs):
            text = "ما المستندات المطلوبة لتجديد جواز سفر بيومتري لـ 10 سنوات"
            return SimpleNamespace(text=text,candidates=[SimpleNamespace(finish_reason="STOP")])
    class FakeClient:
        models = FakeModels()
        def close(self):pass
    monkeypatch.setattr(query_processing,"create_gemini_client",lambda _:FakeClient())
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    assert not app.exception
    app.button[0].click().run()
    assert app.warning and not app.exception
    question = "شو المستندات المطلوبة لتجديد باسبور بيومتري لعشر سنين"
    for _ in range(2):
        app.text_area[0].input(question)
        app.button[0].click().run()
        assert not app.exception and not app.error
        assert len(app.get("link_button")) == 3
        assert sum("Similarity score /" in item.value for item in app.markdown) == 3
        assert app.session_state["result"]["prepared"]["status"] == "ready"
    # A module reload must not leave cached metadata with an undefined index.
    importlib.reload(search_engine)
    app.run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert len(app.get("link_button")) == 3
    # A different MSA input uses the same cached engine without a provider call.
    app.text_area[0].input("ما قياس الصورة المطلوبة؟")
    app.button[0].click().run()
    assert not app.exception and not app.error
    # Regression: identify an actual missing Python name safely if future code breaks.
    def broken(*_):
        error = NameError("sensitive-provider-context")
        error.name = "missing_index"
        raise error
    monkeypatch.setattr(search_engine.SearchEngine,"retrieve_top3",broken)
    st.cache_resource.clear()
    app.run()
    app.button[0].click().run()
    assert app.error and "temporarily unavailable" in app.error[0].value
    assert "missing_index" in capsys.readouterr().out
    assert "sensitive-provider-context" not in app.error[0].value


def test_morphology_shared_pipeline_and_preservation():
    from preprocessing import preprocess_for_search, morphology_record
    from notebook_query_functions import preprocess_query_like_passages
    assert preprocess_for_search("وبالجواز")["tokens"] == ["و", "ب", "ال", "جواز"]
    assert preprocess_for_search("للمواطنين")["tokens"] == ["ل", "ال", "مواطن"]
    text = "لا لم لن غير دون عشر ٤٫٥ × ٣٫٥ ٦٬٠٠٠٬٠٠٠ ١٢/٠٩/٢٠٢٣ A4"
    result = preprocess_for_search(text)
    for token in ["لا", "لم", "لن", "غير", "دون", "عشر", "4.5", "×", "3.5", "6,000,000", "12/09/2023", "a4"]:
        assert token in result["tokens"]
    assert preprocess_query_like_passages(text)["query_lexical"] == result["lexical"]
    assert morphology_record("DHL")["analysis_status"] == "non_arabic_preserved"
