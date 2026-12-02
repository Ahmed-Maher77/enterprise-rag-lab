import os

# Tests use the tiny local fallback embedder: no downloads, deterministic, fast.
os.environ["RAGLAB_EMBEDDER"] = "tfidf"
os.environ["RAGLAB_FAST"] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
