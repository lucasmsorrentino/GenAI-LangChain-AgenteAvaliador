"""Testa as chains com um modelo falso, sem Ollama."""

import pytest

pytest.importorskip("langchain_core")
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402

from avaliador import chains  # noqa: E402
from avaliador.__main__ import executar  # noqa: E402


def test_classificador_aceita_cerca_de_codigo():
    llm = FakeListChatModel(responses=['```json\n{"sentiment": "positivo", "confidence": 0.9}\n```'])
    c = chains.classificador(llm).invoke({"review": "Ótimo!"})
    assert c.sentiment == "positivo"


def test_triagem_roteia_a_resposta_pelo_sentimento():
    cls = FakeListChatModel(responses=['{"sentiment": "negativo", "confidence": 0.8}'])
    resp = FakeListChatModel(responses=["Lamentamos o ocorrido."])
    r = chains.triagem(cls, resp).invoke("Veio quebrado.")
    assert r["classificacao"].sentiment == "negativo"
    assert r["resposta"] == "Lamentamos o ocorrido."


def test_executar_registra_falha_de_formato_sem_parar():
    llm = FakeListChatModel(responses=["não sei", '{"sentiment": "negativo", "confidence": 0.7}'])
    exemplos = [{"texto": "a", "rotulo": "positivo", "categoria": "curto"},
                {"texto": "b", "rotulo": "negativo", "categoria": "curto"}]
    rs = executar(chains.classificador(llm), exemplos)
    assert rs[0].erro and rs[0].previsto is None
    assert rs[1].previsto == "negativo"
