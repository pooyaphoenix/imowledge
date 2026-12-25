"""Imowledge: images to a searchable knowledge graph."""

from .core import Imowledge
from .models import Entity, Extraction, Relation
from .providers import Ollama, OpenAICompatible, Provider

__version__ = "0.1.2"
__all__ = [
    "Imowledge", "Extraction", "Entity", "Relation", "Ollama", "OpenAICompatible", "Provider",
]
