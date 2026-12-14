"""Transformam texto em vetores.

Dois motores, para comparar:
- TF-IDF: conta palavras. Rápido e sem download, mas só encontra
  documentos que usam as MESMAS palavras da pergunta.
- Embeddings (sentence-transformers): um modelo de linguagem
  transforma o texto num vetor que representa o SIGNIFICADO. Encontra
  "minha senha venceu" mesmo que o artigo diga "senha expirada".
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

MODELO_PADRAO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class Embedder(Protocol):
    nome: str

    def ajustar(self, textos: list[str]) -> None: ...

    def codificar(self, textos: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    """Linha de base: busca por palavras (bag of words)."""

    nome = "tfidf"

    def __init__(self) -> None:
        self._vetorizador = TfidfVectorizer(strip_accents="unicode", lowercase=True,
                                            ngram_range=(1, 2), sublinear_tf=True)

    def ajustar(self, textos: list[str]) -> None:
        self._vetorizador.fit(textos)

    def codificar(self, textos: list[str]) -> np.ndarray:
        matriz = self._vetorizador.transform(textos)
        return normalize(matriz).toarray().astype(np.float32)


class SentenceTransformerEmbedder:
    """Embeddings semânticos multilíngues (funciona bem em português)."""

    nome = "embeddings"

    def __init__(self, modelo: str = MODELO_PADRAO) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as erro:  # pragma: no cover - depende da instalação
            raise ImportError(
                "Instale o motor semântico com: pip install -e \".[embeddings]\"") from erro
        self._modelo = SentenceTransformer(modelo)

    def ajustar(self, textos: list[str]) -> None:
        """O modelo já vem treinado: não há o que ajustar."""

    def codificar(self, textos: list[str]) -> np.ndarray:
        return self._modelo.encode(textos, normalize_embeddings=True,
                                   convert_to_numpy=True).astype(np.float32)


def criar_embedder(nome: str) -> Embedder:
    if nome == "tfidf":
        return TfidfEmbedder()
    if nome == "embeddings":
        return SentenceTransformerEmbedder()
    raise ValueError(f"Motor desconhecido: {nome}. Use 'tfidf' ou 'embeddings'.")
