"""Esquema de saída do classificador e leitura tolerante da resposta do modelo."""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field

Sentimento = Literal["positivo", "negativo"]


class Classificacao(BaseModel):
    sentiment: Sentimento = Field(description="Sentimento predominante")
    confidence: float = Field(ge=0, le=1, description="Confiança na classificação, de 0 a 1")


_BLOCO_JSON = re.compile(r"\{.*\}", re.S)


def ler_classificacao(texto: str) -> Classificacao:
    """Lê a saída do modelo mesmo com cercas de código ou texto em volta do JSON.

    Levanta ValueError quando não há JSON válido no formato esperado.
    """
    achado = _BLOCO_JSON.search(texto or "")
    if not achado:
        raise ValueError(f"saída sem JSON: {texto!r}")
    try:
        dados = json.loads(achado.group(0))
    except json.JSONDecodeError as erro:
        raise ValueError(f"JSON inválido: {achado.group(0)!r}") from erro
    return Classificacao.model_validate(dados)
