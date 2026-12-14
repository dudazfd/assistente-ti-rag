"""RAG: Retrieval-Augmented Generation (geração aumentada por recuperação).

1. Recuperação: o índice encontra os trechos mais relevantes da base.
2. Geração: a resposta é montada SOMENTE a partir desses trechos,
   com citação das fontes. Isso reduz "alucinações" do modelo.

Dois geradores:
- Extrativo (padrão): não usa LLM. Devolve os trechos encontrados.
  Funciona offline e sem custo.
- Gemini (opcional): um LLM reescreve a resposta em linguagem natural,
  usando o prompt com os trechos. Precisa de GEMINI_API_KEY.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol

from .indice import IndiceVetorial, Resultado

MENSAGEM_SEM_RESPOSTA = (
    "Não encontrei esse assunto na base de conhecimento. "
    "Abra um chamado descrevendo o problema para que o nível 2 analise."
)

# Score mínimo para considerar que a base tem a resposta. Cada motor
# tem uma escala diferente de similaridade.
LIMIAR_PADRAO = {"tfidf": 0.12, "embeddings": 0.40}


@dataclass
class Resposta:
    texto: str
    encontrou: bool
    fontes: list[Resultado] = field(default_factory=list)


def montar_prompt(pergunta: str, resultados: list[Resultado]) -> str:
    contexto = "\n\n".join(
        f"[{r.trecho.id_artigo}] {r.trecho.titulo}\n{r.trecho.texto}" for r in resultados
    )
    return (
        "Você é um assistente de suporte de TI nível 1. Responda em português, "
        "de forma curta e em passos numerados quando houver procedimento.\n"
        "Use APENAS as informações do CONTEXTO. Cite a fonte entre colchetes, "
        "por exemplo [KB001]. Se o contexto não tiver a resposta, diga que não "
        "encontrou e oriente a abrir um chamado. Nunca invente procedimentos.\n\n"
        f"CONTEXTO:\n{contexto}\n\n"
        f"PERGUNTA: {pergunta}\n\nRESPOSTA:"
    )


class Gerador(Protocol):
    def gerar(self, pergunta: str, resultados: list[Resultado]) -> str: ...


class GeradorExtrativo:
    """Responde com os trechos do artigo mais relevante, sem LLM."""

    def gerar(self, pergunta: str, resultados: list[Resultado]) -> str:
        principal = resultados[0].trecho.id_artigo
        trechos = [r.trecho for r in resultados if r.trecho.id_artigo == principal][:2]
        # Mantém a ordem original do artigo para o texto fazer sentido.
        trechos.sort(key=lambda t: int(t.id.rsplit("-", 1)[1]))
        corpo = "\n\n".join(t.texto for t in trechos)
        return f"{corpo}\n\nFonte: [{principal}] {trechos[0].titulo}"


class GeradorGemini:
    """Usa um LLM do Google para redigir a resposta a partir do prompt."""

    def __init__(self, modelo: str | None = None) -> None:
        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError(
                "Defina a variável de ambiente GEMINI_API_KEY (veja .env.example). "
                "Sem ela, use o gerador extrativo.")
        try:
            from google import genai
        except ImportError as erro:  # pragma: no cover - depende da instalação
            raise ImportError("Instale com: pip install -e \".[llm]\"") from erro
        self._cliente = genai.Client()
        self._modelo = modelo or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    def gerar(self, pergunta: str, resultados: list[Resultado]) -> str:  # pragma: no cover
        resposta = self._cliente.models.generate_content(
            model=self._modelo, contents=montar_prompt(pergunta, resultados))
        return resposta.text


class Assistente:
    def __init__(self, indice: IndiceVetorial, gerador: Gerador,
                 limiar: float | None = None, k: int = 4) -> None:
        self.indice = indice
        self.gerador = gerador
        self.limiar = limiar if limiar is not None else LIMIAR_PADRAO.get(indice.embedder.nome, 0.3)
        self.k = k

    def responder(self, pergunta: str) -> Resposta:
        if not pergunta.strip():
            return Resposta("Digite uma pergunta.", encontrou=False)
        resultados = self.indice.buscar(pergunta, k=self.k)
        if not resultados or resultados[0].score < self.limiar:
            return Resposta(MENSAGEM_SEM_RESPOSTA, encontrou=False, fontes=resultados)
        return Resposta(self.gerador.gerar(pergunta, resultados), encontrou=True, fontes=resultados)


def criar_gerador(nome: str) -> Gerador:
    if nome == "extrativo":
        return GeradorExtrativo()
    if nome == "gemini":
        return GeradorGemini()
    raise ValueError(f"Gerador desconhecido: {nome}. Use 'extrativo' ou 'gemini'.")
