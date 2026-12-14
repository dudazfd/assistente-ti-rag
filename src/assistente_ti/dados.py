"""Carregamento da base de conhecimento e divisão em trechos (chunks)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

PASTA_DADOS = Path(__file__).resolve().parents[2] / "data"
ARQUIVO_ARTIGOS = PASTA_DADOS / "artigos.json"
ARQUIVO_PERGUNTAS = PASTA_DADOS / "perguntas_avaliacao.json"


@dataclass(frozen=True)
class Artigo:
    id: str
    titulo: str
    categoria: str
    texto: str


@dataclass(frozen=True)
class Trecho:
    """Pedaço de um artigo. É a unidade que vai para o índice vetorial."""

    id: str
    id_artigo: str
    titulo: str
    categoria: str
    texto: str

    @property
    def texto_indexado(self) -> str:
        # O título junto do parágrafo dá contexto ao trecho isolado.
        return f"{self.titulo}. {self.texto}"


def carregar_artigos(caminho: Path = ARQUIVO_ARTIGOS) -> list[Artigo]:
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    return [Artigo(**item) for item in dados]


def carregar_perguntas(caminho: Path = ARQUIVO_PERGUNTAS) -> list[dict]:
    return json.loads(Path(caminho).read_text(encoding="utf-8"))


def dividir_em_trechos(artigos: list[Artigo]) -> list[Trecho]:
    """Divide cada artigo por parágrafo.

    Trechos menores deixam a busca mais precisa: a resposta usa só o
    parágrafo relevante, não o artigo inteiro.
    """
    trechos = []
    for artigo in artigos:
        paragrafos = [p.strip() for p in artigo.texto.split("\n\n") if p.strip()]
        for i, paragrafo in enumerate(paragrafos, start=1):
            trechos.append(Trecho(
                id=f"{artigo.id}-{i}",
                id_artigo=artigo.id,
                titulo=artigo.titulo,
                categoria=artigo.categoria,
                texto=paragrafo,
            ))
    return trechos
