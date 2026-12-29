"""Query similarity. The paper embeds each query "into a dense vector representation" and takes cosine similarity
(Section 4 p.12; Section 6.1 p.16), with a model it does not name. That model sits behind one argument (--embedder) and is never
called here. The default is a stand-in of ours that needs no model.

--embedder standin              character 3-gram counts on normalised text (ours; for tests)
--embedder module:function      any function that takes a list of strings and returns an (n, d) array of vectors
"""
import importlib
import re
import zlib

import numpy as np

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE = re.compile(r"\s+")
DIM = 2 ** 16


def normalise(text):
    """Lowercase, drop punctuation, collapse whitespace: the differences footnote 2 says the threshold allows for."""
    text = "" if text is None else str(text)
    return _SPACE.sub(" ", _PUNCT.sub("", text.lower())).strip()


def standin_vectors(texts):
    """Hashed character 3-gram counts of the normalised text (stable hash: crc32). Returns a dense float array."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        s = f"  {normalise(t)}  "
        for j in range(len(s) - 2):
            out[i, zlib.crc32(s[j:j + 3].encode("utf-8")) % DIM] += 1.0
    return out


def get_embedder(spec):
    if spec in (None, "", "standin"):
        return standin_vectors
    if ":" not in spec:
        raise SystemExit(f"--embedder must be 'standin' or 'module:function', got {spec!r}")
    mod, fn = spec.split(":", 1)
    return getattr(importlib.import_module(mod), fn)


def cosine_matrix(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = np.linalg.norm(a, axis=1, keepdims=True)
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    na[na == 0] = 1.0
    nb[nb == 0] = 1.0
    return (a / na) @ (b / nb).T
