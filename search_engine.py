"""A complete search resource: no notebook index globals or lazy side effects."""
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from preprocessing import preprocess_for_search, PREPROCESSING_CONFIG
from notebook_query_functions import preprocess_query_like_passages
from sentence_spans import sentence_spans

DATA_DIR = Path(__file__).resolve().parent / "data"


def resource_revision(data_dir=DATA_DIR):
    """Invalidate the cached object when index data or implementation changes."""
    root = Path(__file__).resolve().parent
    files = [Path(data_dir) / name for name in ["passages.json", "passage_rows.csv",
        "passage_vectors.npz", "vectorizer_state.json", "features.csv", "preprocessing_config.json"]]
    files += [root / name for name in ["search_engine.py", "preprocessing.py", "sentence_spans.py", "notebook_query_functions.py", "setup_models.py", "query_processing.py", "number_validation.py"]]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class SearchEngine:
    """Read-only retrieval resource; all query-time index state belongs to self."""
    def __init__(self, data_dir=DATA_DIR):
        self.data_dir = Path(data_dir)
        stored_config = json.loads((self.data_dir / "preprocessing_config.json").read_text(encoding="utf-8"))
        if stored_config != PREPROCESSING_CONFIG:
            raise ValueError("The passage index and question preprocessing configurations differ")
        passages = json.loads((self.data_dir / "passages.json").read_text(encoding="utf-8"))
        self.passages = {p["passage_id"]: p for p in passages}
        if len(self.passages) != len(passages):
            raise ValueError("Duplicate passage IDs")
        for passage in passages:
            url = urlparse(passage["source_url"])
            if url.scheme != "https" or url.hostname not in {"www.general-security.gov.lb", "general-security.gov.lb"}:
                raise ValueError("Unexpected source URL")
        rows = pd.read_csv(self.data_dir / "passage_rows.csv").sort_values("row_index")
        self.passage_ids = tuple(rows.passage_id.tolist())
        if rows.row_index.tolist() != list(range(len(rows))):
            raise ValueError("Invalid matrix row indices")
        if len(set(self.passage_ids)) != len(rows) or set(self.passage_ids) != set(self.passages):
            raise ValueError("Passage/index mapping mismatch")
        state = json.loads((self.data_dir / "vectorizer_state.json").read_text(encoding="utf-8"))
        self.vectorizer = TfidfVectorizer(vocabulary=state["vocabulary"], tokenizer=str.split,
            token_pattern=None, preprocessor=None, lowercase=False, analyzer="word", ngram_range=(1, 1),
            min_df=1, max_df=1.0, stop_words=None, use_idf=True, smooth_idf=True,
            sublinear_tf=False, norm="l2", dtype=np.float64)
        # Initialize internal transformer, then restore IDF learned only from passages.
        self.vectorizer.fit([" ".join(state["vocabulary"])])
        self.vectorizer.idf_ = np.asarray(state["idf"], dtype=np.float64)
        self.vectors = sparse.load_npz(self.data_dir / "passage_vectors.npz").tocsr()
        self.documents = tuple(self._lexical(self.passages[pid]["title"]) + " " +
                               self._lexical(self.passages[pid]["text"]) for pid in self.passage_ids)
        rebuilt = self.vectorizer.transform(self.documents)
        if rebuilt.shape != self.vectors.shape:
            raise ValueError("Passage vector dimensions differ")
        difference = rebuilt - self.vectors
        if difference.nnz and np.max(np.abs(difference.data)) > 1e-10:
            raise ValueError("Passage vectors differ from preprocessing and saved IDF")
        features = pd.read_csv(self.data_dir / "features.csv", keep_default_na=False).sort_values("column_index")
        if features.term.tolist() != self.vectorizer.get_feature_names_out().tolist():
            raise ValueError("Saved feature ordering differs")
        if not np.allclose(features.idf.to_numpy(dtype=float), self.vectorizer.idf_, rtol=1e-10, atol=1e-12):
            raise ValueError("Saved IDF differs")
        if not np.isfinite(self.vectors.data).all() or (self.vectors.data < 0).any():
            raise ValueError("Invalid passage weights")
        self.revision = resource_revision(self.data_dir)

    @staticmethod
    def _lexical(text):
        return preprocess_for_search(text)["lexical"]

    @property
    def summary(self):
        return {"passages": len(self.passage_ids), "terms": self.vectors.shape[1],
                "nonzero_weights": self.vectors.nnz}

    def retrieve_top3(self, query_lexical):
        if not isinstance(query_lexical, str) or not query_lexical.strip():
            return {"search_status": "empty_query", "hits": [], "oov_tokens": []}
        unknown = sorted(set(query_lexical.split()) - set(self.vectorizer.vocabulary_))
        vector = self.vectorizer.transform([query_lexical])
        if vector.nnz == 0:
            return {"search_status": "zero_vector", "hits": [], "oov_tokens": unknown}
        scores = cosine_similarity(vector, self.vectors).ravel()
        indices = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), self.passage_ids[i]))[:3]
        hits = []
        for rank, index in enumerate(indices, 1):
            pid = self.passage_ids[index]
            passage = self.passages[pid]
            hits.append({"rank": rank, "passage_id": pid, "score": float(scores[index]),
                "title": passage["title"], "text": passage["text"], "source_url": passage["source_url"]})
        return {"search_status": "ok", "hits": hits, "oov_tokens": unknown}

    def highlight_best_sentence(self, query_lexical, hit):
        text = hit["text"]
        spans = sentence_spans(text)
        if not spans:
            return {"sentence": None, "span": None, "score": 0.0}
        sentences = [text[lo:hi] for lo, hi in spans]
        documents = [preprocess_query_like_passages(s)["query_lexical"] if any(c.isalnum() for c in s) else ""
                     for s in sentences]
        sentence_vectors = self.vectorizer.transform(documents)
        query_vector = self.vectorizer.transform([query_lexical])
        if query_vector.nnz == 0:
            return {"sentence": None, "span": None, "score": 0.0}
        scores = cosine_similarity(query_vector, sentence_vectors).ravel()
        best = int(np.argmax(scores))
        if scores[best] <= 0:
            return {"sentence": None, "span": None, "score": 0.0}
        return {"sentence": sentences[best], "span": list(spans[best]), "score": float(scores[best])}
