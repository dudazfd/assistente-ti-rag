"""Índice vetorial em memória com busca por similaridade de cosseno."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dados import Trecho
from .embeddings import Embedder


@dataclass(frozen=True)
class Resultado:
    trecho: Trecho
    score: float  # similaridade de cosseno: 1 = idêntico, 0 = nada em comum


class IndiceVetorial:
    """Guarda um vetor por trecho e devolve os mais parecidos com a pergunta.

    Como os vetores são normalizados, a similaridade de cosseno vira um
    simples produto escalar, feito para todos os trechos de uma vez.
    Para milhares de documentos, isso seria trocado por um banco
    vetorial (FAISS, pgvector, Chroma...), mas a ideia é a mesma.
    """

    def __init__(self, embedder: Embedder, trechos: list[Trecho]) -> None:
        if not trechos:
            raise ValueError("A base de conhecimento está vazia")
        self.embedder = embedder
        self.trechos = trechos
        textos = [t.texto_indexado for t in trechos]
        embedder.ajustar(textos)
        self._matriz = embedder.codificar(textos)

    def buscar(self, consulta: str, k: int = 5) -> list[Resultado]:
        vetor = self.embedder.codificar([consulta])[0]
        scores = self._matriz @ vetor
        melhores = np.argsort(-scores)[:k]
        return [Resultado(self.trechos[i], float(scores[i])) for i in melhores]

    def buscar_artigos(self, consulta: str, k: int = 3) -> list[Resultado]:
        """Um resultado por artigo (o melhor trecho de cada), em ordem de relevância."""
        vistos: set[str] = set()
        resultados = []
        for r in self.buscar(consulta, k=len(self.trechos)):
            if r.trecho.id_artigo not in vistos:
                vistos.add(r.trecho.id_artigo)
                resultados.append(r)
            if len(resultados) == k:
                break
        return resultados
