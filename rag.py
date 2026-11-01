"""RAG knowledge base: markdown files -> chunks (one per '## ' section) -> TF-IDF retrieval with metadata filter.
The Retriever interface is deliberately tiny so a dense (embedding + FAISS/Chroma) backend can replace it for the ablation."""
from __future__ import annotations
import glob
import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _norm(t: str) -> str:
    return re.sub(r"pm\s?2\.5", "pm25", t.lower())


class Retriever:
    def __init__(self, kb_dir: str):
        self.chunks = []
        for path in sorted(glob.glob(os.path.join(kb_dir, "*.md"))):
            src = os.path.basename(path)
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            for part in re.split(r"(?m)^## ", text)[1:]:
                head, _, body = part.partition("\n")
                title = head.strip()
                self.chunks.append({"source": src, "title": title, "category": title.split(" (")[0],
                                    "text": body.strip(), "doc_type": src[:-3]})
        self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, preprocessor=_norm)
        self.mat = self.vec.fit_transform([f"{c['title']} {c['title']} {c['text']}" for c in self.chunks])

    def search(self, query: str, k: int = 2, doc_type: str | None = None, category: str | None = None,
               min_score: float = 0.08):
        sims = cosine_similarity(self.vec.transform([query]), self.mat)[0].copy()
        q = _norm(query)
        for i, c in enumerate(self.chunks):   # exact-title boost: "what is PM2.5" should hit the PM2.5 section
            if re.search(rf"\b{re.escape(_norm(c['title']))}\b", q):
                sims[i] += 0.3
        order = sims.argsort()[::-1]
        out = []
        for i in order:
            c = self.chunks[i]
            if doc_type and c["doc_type"] != doc_type:
                continue
            if category and c["category"] != category:
                continue
            if sims[i] < min_score and not category:
                continue
            out.append({**c, "score": round(float(sims[i]), 3)})
            if len(out) == k:
                break
        return out
