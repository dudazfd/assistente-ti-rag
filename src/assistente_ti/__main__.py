"""Linha de comando.

    python -m assistente_ti perguntar "minha senha venceu"
    python -m assistente_ti perguntar "minha senha venceu" --motor embeddings --gerador gemini
    python -m assistente_ti avaliar --motor tfidf --motor embeddings
    python -m assistente_ti agrupar --motor embeddings
"""

from __future__ import annotations

import argparse
import json

from . import criar_assistente
from .agrupamento import agrupar_artigos
from .avaliacao import avaliar
from .dados import carregar_artigos, carregar_perguntas, dividir_em_trechos
from .embeddings import criar_embedder
from .indice import IndiceVetorial


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="assistente_ti")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("perguntar", help="Faz uma pergunta ao assistente")
    pp.add_argument("pergunta")
    pp.add_argument("--motor", choices=["tfidf", "embeddings"], default="tfidf")
    pp.add_argument("--gerador", choices=["extrativo", "gemini"], default="extrativo")

    pa = sub.add_parser("avaliar", help="Compara a qualidade da busca dos motores")
    pa.add_argument("--motor", action="append", choices=["tfidf", "embeddings"])
    pa.add_argument("--detalhes", action="store_true", help="Mostra pergunta a pergunta")

    pg = sub.add_parser("agrupar", help="Agrupa os artigos por tema (K-Means)")
    pg.add_argument("--motor", choices=["tfidf", "embeddings"], default="tfidf")
    pg.add_argument("--k", type=int, help="Número de grupos (padrão: escolhido pela silhueta)")

    args = p.parse_args(argv)

    if args.cmd == "perguntar":
        resposta = criar_assistente(args.motor, args.gerador).responder(args.pergunta)
        print(resposta.texto)
        print("\nTrechos usados:")
        for r in resposta.fontes:
            print(f"  {r.score:.3f}  [{r.trecho.id}] {r.trecho.titulo}")

    elif args.cmd == "avaliar":
        trechos = dividir_em_trechos(carregar_artigos())
        perguntas = carregar_perguntas()
        print(f"{'motor':<12}{'acerto@1':>10}{'acerto@3':>10}{'MRR':>8}")
        for motor in args.motor or ["tfidf"]:
            res = avaliar(IndiceVetorial(criar_embedder(motor), trechos), perguntas)
            print(f"{motor:<12}{res['acerto_1']:>10.0%}{res['acerto_3']:>10.0%}{res['mrr']:>8.3f}")
            if args.detalhes:
                for d in res["detalhes"]:
                    marca = "ok " if d["posicao"] == 1 else ("~  " if d["posicao"] else "X  ")
                    print(f"   {marca}{d['esperado']} pos={d['posicao']}  {d['pergunta']}")

    elif args.cmd == "agrupar":
        res = agrupar_artigos(carregar_artigos(), criar_embedder(args.motor), k=args.k)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
