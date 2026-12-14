"""Avaliação da recuperação com perguntas escritas de outro jeito.

As perguntas de teste foram escritas de propósito com palavras
diferentes das usadas nos artigos ("portátil" em vez de "notebook",
"deixei no táxi" em vez de "perdido ou roubado"). É assim que um
usuário real pergunta, e é onde a busca por palavras falha.

Métricas (por artigo):
- Acerto@1: o artigo certo veio em 1º lugar.
- Acerto@3: o artigo certo está entre os 3 primeiros.
- MRR (Mean Reciprocal Rank): média de 1/posição do artigo certo.
  Vale 1,0 se sempre vier em 1º; 0,5 se sempre vier em 2º.
"""

from __future__ import annotations

from .indice import IndiceVetorial


def avaliar(indice: IndiceVetorial, perguntas: list[dict], k: int = 5) -> dict:
    acertos1 = acertos3 = 0
    soma_rr = 0.0
    detalhes = []
    for item in perguntas:
        ranking = [r.trecho.id_artigo for r in indice.buscar_artigos(item["pergunta"], k=k)]
        posicao = ranking.index(item["esperado"]) + 1 if item["esperado"] in ranking else None
        acertos1 += posicao == 1
        acertos3 += posicao is not None and posicao <= 3
        soma_rr += 1 / posicao if posicao else 0
        detalhes.append({**item, "ranking": ranking, "posicao": posicao})
    n = len(perguntas)
    return {
        "motor": indice.embedder.nome,
        "perguntas": n,
        "acerto_1": round(acertos1 / n, 3),
        "acerto_3": round(acertos3 / n, 3),
        "mrr": round(soma_rr / n, 3),
        "detalhes": detalhes,
    }
