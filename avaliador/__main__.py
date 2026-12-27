"""Linha de comando.

  python -m avaliador responder            # classifica as reviews da API e sugere respostas
  python -m avaliador avaliar              # mede o classificador no conjunto rotulado
  python -m avaliador avaliar --modelo qwen3.5:4b --saida resultados/qwen.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import chains, dados, metricas

MODELO_PADRAO = "qwen3.5:4b"


def responder(modelo: str) -> None:
    com_esquema, livre = chains.modelos_ollama(modelo)
    fluxo = chains.triagem(com_esquema, livre)
    for review in dados.buscar_codante():
        r = fluxo.invoke(review)
        c = r["classificacao"]
        print(f"\nAvaliação: {review}")
        print(f"Sentimento: {c.sentiment} (confiança declarada pelo modelo: {c.confidence:.0%})")
        print(f"Sugestão de resposta: {r['resposta']}", flush=True)


def avaliar(modelo: str, saida: Path | None) -> metricas.Relatorio:
    com_esquema, _ = chains.modelos_ollama(modelo)
    classificar = chains.classificador(com_esquema)
    resultados = executar(classificar, dados.carregar_rotuladas())
    rel = metricas.relatorio(resultados)
    texto = metricas.em_markdown(rel, modelo)
    print(texto)
    if saida:
        saida.parent.mkdir(parents=True, exist_ok=True)
        saida.write_text(texto, encoding="utf-8")
    return rel


def executar(classificar, exemplos: list[dict]) -> list[metricas.Resultado]:
    resultados = []
    for ex in exemplos:
        try:
            c = classificar.invoke({"review": ex["texto"]})
            resultados.append(metricas.Resultado(ex["texto"], ex["rotulo"], c.sentiment,
                                                 c.confidence, ex.get("categoria", "geral")))
        except ValueError as erro:
            resultados.append(metricas.Resultado(ex["texto"], ex["rotulo"], None, None,
                                                 ex.get("categoria", "geral"), str(erro)))
    return resultados


def main() -> None:
    p = argparse.ArgumentParser(prog="avaliador")
    p.add_argument("modo", choices=["responder", "avaliar"])
    p.add_argument("--modelo", default=MODELO_PADRAO)
    p.add_argument("--saida", type=Path)
    a = p.parse_args()
    if a.modo == "responder":
        responder(a.modelo)
    else:
        avaliar(a.modelo, a.saida)


if __name__ == "__main__":
    main()
