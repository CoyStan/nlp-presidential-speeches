"""speechlm: build a language model from presidential speeches, one idea at a time."""

from .data import load_speeches
from .ngrams import NGramModel
from .tokens import Vocabulary, detokenize, tokenize

__all__ = ["load_speeches", "NGramModel", "Vocabulary", "tokenize", "detokenize"]
__version__ = "1.0.0"
