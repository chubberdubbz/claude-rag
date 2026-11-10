"""claude-rag: local retrieval so an LLM reads the few lines that matter instead of whole files."""
from .retriever import Retriever, format_hits
from .tokens import estimate, trim_history

__all__ = ["Retriever", "format_hits", "estimate", "trim_history"]
__version__ = "2.0.0"
