"""Assistente de suporte de TI com busca semântica e RAG."""

from .dados import carregar_artigos, dividir_em_trechos
from .embeddings import criar_embedder
from .indice import IndiceVetorial
from .rag import Assistente, criar_gerador


def criar_assistente(motor: str = "tfidf", gerador: str = "extrativo") -> Assistente:
    trechos = dividir_em_trechos(carregar_artigos())
    indice = IndiceVetorial(criar_embedder(motor), trechos)
    return Assistente(indice, criar_gerador(gerador))


__all__ = ["criar_assistente"]
__version__ = "0.1.0"
