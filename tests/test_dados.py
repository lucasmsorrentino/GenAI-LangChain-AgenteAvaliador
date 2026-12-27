from collections import Counter

from avaliador.dados import carregar_rotuladas


def test_conjunto_rotulado_e_valido_e_equilibrado():
    exemplos = carregar_rotuladas()
    assert len(exemplos) >= 30
    assert {e["rotulo"] for e in exemplos} == {"positivo", "negativo"}
    contagem = Counter(e["rotulo"] for e in exemplos)
    assert abs(contagem["positivo"] - contagem["negativo"]) <= 4
    assert {"claro", "misto", "ironia", "injecao", "curto"} <= {e["categoria"] for e in exemplos}
    assert len({e["texto"] for e in exemplos}) == len(exemplos)
