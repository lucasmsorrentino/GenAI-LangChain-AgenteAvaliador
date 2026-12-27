"""Fontes de avaliações: a API pública do exercício e o conjunto rotulado do repositório."""

from __future__ import annotations

import json
from pathlib import Path

ROTULADAS = Path(__file__).resolve().parent.parent / "dados" / "avaliacoes_rotuladas.jsonl"
API_CODANTE = "https://apis.codante.io/api/reviews-api/reviews"


def carregar_rotuladas(caminho: Path = ROTULADAS) -> list[dict]:
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def buscar_codante(timeout: int = 30) -> list[str]:
    import requests

    resposta = requests.get(API_CODANTE, timeout=timeout)
    resposta.raise_for_status()
    return [r["description"] for r in resposta.json()["data"]]
