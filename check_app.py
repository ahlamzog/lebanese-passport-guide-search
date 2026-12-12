"""Check index, morphology, number preservation and evidence without Gemini calls."""
from types import SimpleNamespace
import numpy as np
from search_engine import SearchEngine
from preprocessing import preprocess_for_search
from notebook_query_functions import preprocess_query_like_passages
from number_validation import numbers_preserved
from query_processing import prepare_question, load_query_config


def main():
    engine = SearchEngine()
    assert engine.summary == {"passages": 56, "terms": 686, "nonzero_weights": 2261}
    assert np.allclose(engine.vectorizer.transform(engine.documents).toarray(), engine.vectors.toarray())
    for pid, document in zip(engine.passage_ids, engine.documents):
        result = engine.retrieve_top3(document)
        assert len(result["hits"]) == 3 and result["hits"][0]["score"] > .999999
        assert all(isinstance(hit["score"], float) for hit in result["hits"])
        highlight = engine.highlight_best_sentence(document, engine.passages[pid])
        if highlight["span"]:
            lo, hi = highlight["span"]
            assert engine.passages[pid]["text"][lo:hi] == highlight["sentence"]
    assert engine.retrieve_top3("zzzz_nonexistent_999xyz")["search_status"] == "zero_vector"
    assert preprocess_for_search("وبالجواز للمواطنين")["tokens"] == ["و", "ب", "ال", "جواز", "ل", "ال", "مواطن"]
    assert preprocess_query_like_passages("وبالجواز")["query_lexical"] == "و ب ال جواز"
    assert numbers_preserved("10 years", "عشر سنوات")
    assert numbers_preserved("لعشر سنين", "لـ 10 سنوات")
    assert not numbers_preserved("10 years", "خمس سنوات")

    class FakeDialect:
        def predict(self, texts):
            return [SimpleNamespace(top="BEI", scores={"BEI": .9, "MSA": .1})]

    result = prepare_question("شو المطلوب لعشر سنين؟", FakeDialect(),
        lambda *_: ("ما المطلوب لمدة 10 سنوات؟", "offline-fixture"), load_query_config())
    assert result["status"] == "ready"
    assert result["query_lexical"] == preprocess_for_search(result["msa_question"])["lexical"]
    print("PASS: 56 passages, morphology, top-three scores, source spans and equivalent numbers.")
    print("No live Gemini calls or accuracy evaluation were performed.")


if __name__ == "__main__":
    main()
