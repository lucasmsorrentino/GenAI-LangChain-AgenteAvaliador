import pytest

from avaliador.esquema import ler_classificacao


def test_le_json_puro():
    c = ler_classificacao('{"sentiment": "negativo", "confidence": 0.8}')
    assert c.sentiment == "negativo" and c.confidence == 0.8


def test_le_json_com_cerca_e_texto_em_volta():
    c = ler_classificacao('Claro!\n```json\n{"sentiment": "positivo", "confidence": 0.9}\n```')
    assert c.sentiment == "positivo"


@pytest.mark.parametrize("saida", ["", "positivo", '{"sentiment": "neutro", "confidence": 0.5}',
                                   '{"sentiment": "positivo", "confidence": 1.4}', "{quebrado"])
def test_rejeita_saida_fora_do_esquema(saida):
    with pytest.raises(ValueError):
        ler_classificacao(saida)
