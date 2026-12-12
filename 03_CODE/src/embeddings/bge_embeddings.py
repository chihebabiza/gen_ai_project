"""Provide a shared BGE-M3 model and its LangChain embedding adapter."""

import os
import socket


def _is_hf_reachable(timeout: float = 0.8) -> bool:
    """Return whether the Hugging Face model host accepts a TCP connection."""
    try:
        with socket.create_connection(("huggingface.co", 443), timeout=timeout):
            return True
    except OSError:
        return False


# Must be set before importing huggingface_hub / transformers / FlagEmbedding
if not _is_hf_reachable():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from FlagEmbedding import BGEM3FlagModel  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402

_MODEL_INSTANCE = None


def get_bge_m3_model(model_name: str = "BAAI/bge-m3") -> BGEM3FlagModel:
    """Load and return the shared BGE-M3 model instance.

    Args:
        model_name: Hugging Face model identifier to load on first access.

    Returns:
        The cached ``BGEM3FlagModel`` instance.
    """
    global _MODEL_INSTANCE
    if _MODEL_INSTANCE is not None:
        return _MODEL_INSTANCE

    print("Loading BGE-M3 model...")
    _MODEL_INSTANCE = BGEM3FlagModel(model_name, use_fp16=False)
    print("BGE-M3 loaded successfully.")
    return _MODEL_INSTANCE


class BGEM3Embeddings(Embeddings):
    """Adapt the shared BGE-M3 encoder to LangChain's embeddings interface."""

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        """Initialize the adapter with the cached model."""
        self.model = get_bge_m3_model(model_name)

    def embed_documents(self, texts):
        """Encode a batch of texts as dense vectors for document indexing."""
        output = self.model.encode(
            texts,
            batch_size=32,
            max_length=512,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        return output["dense_vecs"].tolist()

    def embed_query(self, text):
        """Encode one query as a dense vector compatible with document vectors."""
        output = self.model.encode(
            [text],
            batch_size=1,
            max_length=512,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        return output["dense_vecs"][0].tolist()
