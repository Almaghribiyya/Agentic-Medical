import hashlib
import re

from .contracts import Evidence


def embed(texts):
    """Deterministic local lexical vectors for the lightweight CPU profile."""
    import faiss
    import numpy as np

    vectors = np.zeros((len(texts), 4096), dtype="float32")
    for row, text in zip(vectors, texts):
        tokens = re.findall(r"\w+", text.casefold())
        features = set(tokens)
        for token in tokens:
            features.update(token[i:i + 3] for i in range(len(token) - 2))
        for feature in features:
            digest = hashlib.blake2s(feature.encode(), digest_size=4).digest()
            row[int.from_bytes(digest, "little") % len(row)] += 1
    faiss.normalize_L2(vectors)
    return vectors


class DocumentIndex:
    def __init__(self, pages, encode=embed):
        import faiss
        import numpy as np

        self.encode = encode
        self.chunks = []
        for page, text in pages:
            words = text.split()
            for start in range(0, len(words), 120):
                self.chunks.append(Evidence(
                    f"D{len(self.chunks) + 1}", "Dokumen aktif",
                    " ".join(words[start:start + 150]), page=page,
                ))
        vectors = np.ascontiguousarray(list(encode([item.excerpt for item in self.chunks])), dtype="float32")
        faiss.normalize_L2(vectors)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, question):
        import faiss
        import numpy as np

        query = np.ascontiguousarray(list(self.encode([question])), dtype="float32")
        faiss.normalize_L2(query)
        scores, indices = self.index.search(query, 4)
        return tuple(self.chunks[i] for score, i in zip(scores[0], indices[0])
                     if i >= 0 and score >= 0.18)
