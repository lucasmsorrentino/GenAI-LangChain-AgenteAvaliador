"""Métricas de avaliação do classificador, em Python puro para rodar sem LLM."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

CLASSES = ("positivo", "negativo")


@dataclass
class Resultado:
    texto: str
    rotulo: str
    previsto: str | None
    confianca: float | None
    categoria: str = "geral"
    erro: str | None = None


@dataclass
class Relatorio:
    n: int
    acuracia: float
    por_classe: dict[str, dict[str, float]]
    matriz: dict[str, dict[str, int]]
    brier: float | None
    ece: float | None
    falhas_de_formato: int
    acuracia_por_categoria: dict[str, float] = field(default_factory=dict)


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def matriz_confusao(resultados: list[Resultado]) -> dict[str, dict[str, int]]:
    m = {r: {p: 0 for p in CLASSES} for r in CLASSES}
    for r in resultados:
        if r.previsto in CLASSES:
            m[r.rotulo][r.previsto] += 1
    return m


def precisao_revocacao_f1(resultados: list[Resultado]) -> dict[str, dict[str, float]]:
    m = matriz_confusao(resultados)
    saida = {}
    for c in CLASSES:
        vp = m[c][c]
        fp = sum(m[o][c] for o in CLASSES if o != c)
        fn = sum(m[c][o] for o in CLASSES if o != c) + sum(
            1 for r in resultados if r.rotulo == c and r.previsto not in CLASSES)
        p, rv = _div(vp, vp + fp), _div(vp, vp + fn)
        saida[c] = {"precisao": p, "revocacao": rv, "f1": _div(2 * p * rv, p + rv)}
    return saida


def brier(resultados: list[Resultado]) -> float | None:
    """Erro quadrático médio da confiança: 0 é perfeito; confiança alta em erro pesa muito."""
    pares = [(r.confianca, 1.0 if r.previsto == r.rotulo else 0.0)
             for r in resultados if r.confianca is not None and r.previsto in CLASSES]
    if not pares:
        return None
    return sum((c - y) ** 2 for c, y in pares) / len(pares)


def ece(resultados: list[Resultado], faixas: int = 5) -> float | None:
    """Erro de calibração esperado: distância média entre confiança declarada e acerto real."""
    pares = [(r.confianca, 1.0 if r.previsto == r.rotulo else 0.0)
             for r in resultados if r.confianca is not None and r.previsto in CLASSES]
    if not pares:
        return None
    total = 0.0
    for i in range(faixas):
        lo, hi = i / faixas, (i + 1) / faixas
        grupo = [(c, y) for c, y in pares if lo <= c < hi or (i == faixas - 1 and c == 1.0)]
        if grupo:
            conf = sum(c for c, _ in grupo) / len(grupo)
            acerto = sum(y for _, y in grupo) / len(grupo)
            total += len(grupo) / len(pares) * abs(conf - acerto)
    return total


def relatorio(resultados: list[Resultado]) -> Relatorio:
    n = len(resultados)
    acertos = sum(1 for r in resultados if r.previsto == r.rotulo)
    cats = Counter(r.categoria for r in resultados)
    por_cat = {c: _div(sum(1 for r in resultados if r.categoria == c and r.previsto == r.rotulo), k)
               for c, k in sorted(cats.items())}
    return Relatorio(
        n=n,
        acuracia=_div(acertos, n),
        por_classe=precisao_revocacao_f1(resultados),
        matriz=matriz_confusao(resultados),
        brier=brier(resultados),
        ece=ece(resultados),
        falhas_de_formato=sum(1 for r in resultados if r.erro),
        acuracia_por_categoria=por_cat,
    )


def em_markdown(rel: Relatorio, modelo: str) -> str:
    def pct(x: float | None) -> str:
        return "n/a" if x is None else f"{x:.1%}"

    def num(x: float | None) -> str:
        return "n/a" if x is None else f"{x:.3f}"

    linhas = [
        f"# Avaliação do classificador: `{modelo}`", "",
        f"- Exemplos: {rel.n}",
        f"- Acurácia: {pct(rel.acuracia)}",
        f"- Brier (confiança): {num(rel.brier)}",
        f"- ECE (calibração): {num(rel.ece)}",
        f"- Saídas fora do formato: {rel.falhas_de_formato}", "",
        "| classe | precisão | revocação | F1 |", "| --- | --- | --- | --- |",
    ]
    for c, v in rel.por_classe.items():
        linhas.append(f"| {c} | {pct(v['precisao'])} | {pct(v['revocacao'])} | {pct(v['f1'])} |")
    linhas += ["", "| rótulo \\ previsto | positivo | negativo |", "| --- | --- | --- |"]
    for r in CLASSES:
        linhas.append(f"| {r} | {rel.matriz[r]['positivo']} | {rel.matriz[r]['negativo']} |")
    linhas += ["", "| categoria | acurácia |", "| --- | --- |"]
    for c, v in rel.acuracia_por_categoria.items():
        linhas.append(f"| {c} | {pct(v)} |")
    return "\n".join(linhas) + "\n"
