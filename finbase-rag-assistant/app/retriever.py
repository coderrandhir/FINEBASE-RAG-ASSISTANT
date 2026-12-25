"""Hybrid retrieval: BM25 + optional Gemini embeddings, fused by reciprocal rank."""
import hashlib, math, os, re
from collections import Counter
from pathlib import Path
import numpy as np

STOP = set("a an the is are was of to in on for and or my i do does can what how when which if be it with at me you your there any finbase".split())
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-2")

def tokens(t):
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]

def embed(texts, client):
    vecs = [client.models.embed_content(model=EMBED_MODEL, contents=t).embeddings[0].values for t in texts]
    v = np.array(vecs, dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)

class Retriever:
    def __init__(self, chunks, client=None):
        self.chunks, self.client, self.vectors = chunks, client, None
        self.search_text = [f"{c['title']} {c['section']} {c['text']}" for c in chunks]
        self.tf = [Counter(tokens(t)) for t in self.search_text]
        self.avg = sum(sum(t.values()) for t in self.tf) / len(self.tf)
        df = Counter(w for t in self.tf for w in t)
        self.idf = {w: math.log(1 + (len(chunks) - n + .5) / (n + .5)) for w, n in df.items()}
        if client: self._load_vectors()

    def _load_vectors(self):
        h = hashlib.sha256((EMBED_MODEL + "".join(self.search_text)).encode()).hexdigest()[:16]
        f = Path(f"vector_store/{h}.npy")
        try:
            if f.exists(): self.vectors = np.load(f)
            else:
                self.vectors = embed(self.search_text, self.client)
                f.parent.mkdir(exist_ok=True); np.save(f, self.vectors)
        except Exception as e:
            print("Embeddings unavailable, using BM25 only:", e)

    def bm25(self, q):
        out = []
        for tf in self.tf:
            n = sum(tf.values())
            out.append(sum(self.idf[w] * tf[w] * 2.2 / (tf[w] + 1.2 * (.25 + .75 * n / self.avg)) for w in set(tokens(q)) if w in tf))
        return np.array(out)

    def search(self, q, k=6):
        lex = self.bm25(q)
        ranks = [[i for i in np.argsort(-lex) if lex[i] > 0]]
        if self.vectors is not None:
            try: ranks.append(np.argsort(-(self.vectors @ embed([q], self.client)[0])))
            except Exception as e: print("Query embedding failed:", e)
        score = Counter()
        for order in ranks:
            for r, i in enumerate(order[:20]): score[int(i)] += 1 / (60 + r)
        return [self.chunks[i] for i, _ in score.most_common(k)]
