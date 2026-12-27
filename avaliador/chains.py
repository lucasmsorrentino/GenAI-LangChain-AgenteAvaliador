"""Chains do LangChain: classificação com saída em JSON e resposta roteada pelo sentimento."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableBranch, RunnableLambda

from . import prompts
from .esquema import Classificacao, ler_classificacao


def _prompt(sistema: str, exemplos: list[tuple[str, str]]) -> ChatPromptTemplate:
    mensagens: list[tuple[str, str]] = [("system", sistema)]
    for humano, assistente in exemplos:
        mensagens += [("human", humano), ("assistant", assistente)]
    mensagens.append(("human", "{review}"))
    return ChatPromptTemplate.from_messages(mensagens)


def classificador(llm: BaseChatModel) -> Runnable:
    """review -> Classificacao. O parser tolera cercas de código em volta do JSON."""
    prompt = _prompt(prompts.SISTEMA_CLASSIFICADOR, prompts.EXEMPLOS_CLASSIFICADOR)
    return prompt | llm | StrOutputParser() | RunnableLambda(ler_classificacao)


def respondedor(llm: BaseChatModel) -> Runnable:
    """{"review", "sentiment"} -> texto da resposta, com um prompt para cada sentimento."""
    positiva = _prompt(prompts.SISTEMA_RESPOSTA_POSITIVA, [prompts.EXEMPLO_POSITIVO]) | llm | StrOutputParser()
    negativa = _prompt(prompts.SISTEMA_RESPOSTA_NEGATIVA, [prompts.EXEMPLO_NEGATIVO]) | llm | StrOutputParser()
    return RunnableBranch((lambda x: x["sentiment"] == "positivo", positiva), negativa)


def triagem(llm_classificacao: BaseChatModel, llm_resposta: BaseChatModel) -> Runnable:
    """review -> {"review", "classificacao", "resposta"}."""
    classificar = classificador(llm_classificacao)
    responder = respondedor(llm_resposta)

    def _passo(review: str) -> dict:
        c: Classificacao = classificar.invoke({"review": review})
        resposta = responder.invoke({"review": review, "sentiment": c.sentiment})
        return {"review": review, "classificacao": c, "resposta": resposta}

    return RunnableLambda(_passo)


def modelos_ollama(modelo: str):
    """Modelo local via Ollama: um com saída presa ao esquema JSON, outro livre para responder."""
    from langchain_ollama import ChatOllama

    livre = ChatOllama(model=modelo, temperature=0, reasoning=False)
    com_esquema = livre.bind(format=Classificacao.model_json_schema())
    return com_esquema, livre
