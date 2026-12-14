"""Agrupamento não supervisionado dos artigos por tema.

O K-Means recebe só os vetores, sem saber as categorias. Depois
comparamos os grupos encontrados com as categorias reais usando o
Adjusted Rand Index (ARI): 1 = grupos idênticos às categorias,
0 = igual a agrupar ao acaso.
"""

from __future__ import annotations

from collections import Counter

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .dados import Artigo
from .embeddings import Embedder

SEMENTE = 42


def agrupar_artigos(artigos: list[Artigo], embedder: Embedder, k: int | None = None,
                    k_min: int = 3, k_max: int = 9) -> dict:
    textos = [f"{a.titulo}. {a.texto}" for a in artigos]
    embedder.ajustar(textos)
    vetores = embedder.codificar(textos)

    if k is None:
        # Escolhe o número de grupos com o melhor coeficiente de silhueta.
        candidatos = {}
        for n in range(k_min, min(k_max, len(artigos) - 1) + 1):
            rotulos = KMeans(n_clusters=n, n_init=10, random_state=SEMENTE).fit_predict(vetores)
            candidatos[n] = silhouette_score(vetores, rotulos)
        k = max(candidatos, key=candidatos.get)

    rotulos = KMeans(n_clusters=k, n_init=10, random_state=SEMENTE).fit_predict(vetores)
    grupos = []
    for g in range(k):
        membros = [a for a, r in zip(artigos, rotulos) if r == g]
        categoria_dominante = Counter(a.categoria for a in membros).most_common(1)[0][0]
        grupos.append({
            "grupo": g,
            "categoria_dominante": categoria_dominante,
            "artigos": [f"{a.id} {a.titulo}" for a in membros],
        })
    return {
        "motor": embedder.nome,
        "k": k,
        "silhueta": round(float(silhouette_score(vetores, rotulos)), 3),
        "ari_vs_categorias": round(adjusted_rand_score([a.categoria for a in artigos], rotulos), 3),
        "grupos": sorted(grupos, key=lambda g: g["categoria_dominante"]),
    }
