import pytest

from avaliador.metricas import Resultado, brier, ece, matriz_confusao, precisao_revocacao_f1, relatorio, em_markdown


def r(rot, prev, conf=None, cat="geral", erro=None):
    return Resultado("x", rot, prev, conf, cat, erro)


def test_matriz_e_acuracia():
    rs = [r("positivo", "positivo", .9), r("positivo", "negativo", .6),
          r("negativo", "negativo", .8), r("negativo", "negativo", .7)]
    rel = relatorio(rs)
    assert rel.acuracia == 0.75
    assert matriz_confusao(rs) == {"positivo": {"positivo": 1, "negativo": 1},
                                   "negativo": {"positivo": 0, "negativo": 2}}


def test_precisao_revocacao():
    rs = [r("positivo", "positivo"), r("positivo", "negativo"), r("negativo", "negativo")]
    m = precisao_revocacao_f1(rs)
    assert m["positivo"]["precisao"] == 1.0
    assert m["positivo"]["revocacao"] == 0.5
    assert m["negativo"]["precisao"] == 0.5
    assert m["negativo"]["revocacao"] == 1.0


def test_falha_de_formato_conta_como_erro_e_perde_revocacao():
    rs = [r("positivo", None, erro="sem JSON"), r("positivo", "positivo", .9)]
    rel = relatorio(rs)
    assert rel.falhas_de_formato == 1
    assert rel.acuracia == 0.5
    assert rel.por_classe["positivo"]["revocacao"] == 0.5


def test_brier_premia_confianca_certa_e_pune_confianca_errada():
    certo = [r("positivo", "positivo", 1.0)]
    errado_confiante = [r("positivo", "negativo", 1.0)]
    assert brier(certo) == 0.0
    assert brier(errado_confiante) == 1.0
    assert brier([r("positivo", None)]) is None


def test_ece_zero_quando_confianca_bate_com_acerto():
    rs = [r("positivo", "positivo", 0.9)] * 9 + [r("positivo", "negativo", 0.9)]
    assert ece(rs) == pytest.approx(0.0, abs=1e-9)


def test_ece_alto_quando_modelo_e_confiante_demais():
    rs = [r("positivo", "positivo", 0.95), r("positivo", "negativo", 0.95)]
    assert ece(rs) == pytest.approx(0.45)


def test_acuracia_por_categoria_e_markdown():
    rs = [r("negativo", "negativo", .9, "ironia"), r("negativo", "positivo", .8, "ironia"),
          r("positivo", "positivo", .9, "claro")]
    rel = relatorio(rs)
    assert rel.acuracia_por_categoria == {"claro": 1.0, "ironia": 0.5}
    md = em_markdown(rel, "teste")
    assert "| ironia | 50.0% |" in md and "Acurácia: 66.7%" in md
