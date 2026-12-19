"""Montants abrégés écrits en entier (montants.py)."""
from app.rag.montants import normaliser_montants


def test_milliers_et_millions_abreges():
    assert normaliser_montants("jachete un commerc a 180k etje le revend a 480k") == (
        "jachete un commerc a 180 000 € etje le revend a 480 000 €"
    )
    assert normaliser_montants("vendu 480 k€") == "vendu 480 000 €"
    assert normaliser_montants("un prix de 1,2M euros") == "un prix de 1 200 000 €"
    assert normaliser_montants("loyer de 1.5K") == "loyer de 1 500 €"


def test_rien_d_autre_n_est_touche():
    for texte in ("10 kWh par an", "à 5 km de Paris", "480 000 €", "article L. 111-1",
                  "un T3", "Kimi", "1984k2"):
        assert normaliser_montants(texte) == texte, texte
