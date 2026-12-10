"""Régime particulier non nommé par la question (generator.py,
regime_particulier_non_nomme) : réponse refaite sur le régime commun."""
from types import SimpleNamespace

from app.rag.generator import (
    Citation,
    ReponseGeneree,
    articles_regime_commun,
    rappeler_regime_particulier,
    regime_particulier_non_nomme,
    reserver_regime_particulier,
)

_MOBILITE = SimpleNamespace(
    doc_id="loi_06_07_1989", content="Toute clause prévoyant une solidarité est réputée non écrite.",
    metadata={"article": "25-13", "section": "Titre Ier ter : bail mobilité > Chapitre"},
)
_COMMUN = SimpleNamespace(
    doc_id="loi_06_07_1989", content="La solidarité s'éteint six mois après le congé.",
    metadata={"article": "8-1", "section": "Titre Ier : Des rapports > Chapitre Ier"},
)
_RESULTATS = [_MOBILITE, _COMMUN]


def _reponse(article, passage):
    return ReponseGeneree(
        refus=False, reponse="Réponse.",
        citations=[Citation(doc_id="loi_06_07_1989", article=article, passage=passage)],
    )


_PARTICULIERE = _reponse("25-13", "Toute clause prévoyant une solidarité est réputée non écrite.")


def test_regime_particulier_non_nomme_detecte():
    assert regime_particulier_non_nomme("mon coloc est parti", _PARTICULIERE, _RESULTATS)


def test_regime_nomme_par_la_question_pas_detecte():
    assert not regime_particulier_non_nomme("bail mobilité : mon coloc", _PARTICULIERE, _RESULTATS)
    assert not regime_particulier_non_nomme("studio meublé", _PARTICULIERE, _RESULTATS)
    assert not regime_particulier_non_nomme("inventaire du mobilier", _PARTICULIERE, _RESULTATS)


def test_immobilier_ne_nomme_pas_le_regime():
    assert regime_particulier_non_nomme("mon agent immobilier", _PARTICULIERE, _RESULTATS)


def test_reponse_qui_cite_aussi_le_regime_commun_pas_detectee():
    mixte = _PARTICULIERE.model_copy(update={"citations": [
        *_PARTICULIERE.citations,
        Citation(doc_id="loi_06_07_1989", article="8-1", passage="La solidarité s'éteint"),
    ]})
    assert not regime_particulier_non_nomme("mon coloc", mixte, _RESULTATS)


def test_refus_pas_detecte():
    assert not regime_particulier_non_nomme("mon coloc", ReponseGeneree(refus=True), _RESULTATS)


def test_articles_regime_commun_retire_les_titres_particuliers():
    assert articles_regime_commun(_RESULTATS) == [_COMMUN]


def test_rappel_ajoute_la_regle_particuliere_et_sa_citation():
    commune = _reponse("8-1", "La solidarité s'éteint six mois après le congé.")
    finale = rappeler_regime_particulier(commune, _PARTICULIERE, _RESULTATS)
    assert finale.reponse.startswith("Réponse.\n\nPrécision : si le bail relève du « Titre Ier ter")
    assert "l'article 25-13 prévoit : « Toute clause" in finale.reponse
    assert [c.article for c in finale.citations] == ["8-1", "25-13"]


def test_rappel_sur_un_refus_rend_le_refus():
    refus = ReponseGeneree(refus=True, motif="x")
    assert rappeler_regime_particulier(refus, _PARTICULIERE, _RESULTATS) is refus


def test_reserve_presente_la_reponse_comme_valant_pour_le_seul_regime():
    finale = reserver_regime_particulier(_PARTICULIERE, _RESULTATS)
    assert finale.reponse.startswith(
        "Si le bail relève du « Titre Ier ter : bail mobilité » (la question ne le précise pas) : Réponse."
    )
    assert finale.reponse.endswith("les articles trouvés ne permettent pas de répondre.")
    assert finale.citations == _PARTICULIERE.citations


_COPRO = "loi-n°65-557_du_10_juillet_1965"
_DEUX = SimpleNamespace(
    doc_id=_COPRO, content="peuvent être prises par le copropriétaire détenant plus de la moitié des voix",
    metadata={"article": "41-16", "section": (
        "Chapitre IV ter : Dispositions particulières à certaines copropriétés > Section 2 : "
        "Dispositions particulières aux syndicats dont le nombre de voix est réparti entre deux copropriétaires"
    )},
)
_VOIX = SimpleNamespace(
    doc_id=_COPRO, content="le nombre de voix dont il dispose est réduit à la somme des voix des autres",
    metadata={"article": "22", "section": "Chapitre II : Administration de la copropriété"},
)
_T15 = ReponseGeneree(
    refus=False, reponse="Oui.",
    citations=[Citation(doc_id=_COPRO, article="41-16", passage="détenant plus de la moitié des voix")],
)


def test_syndicat_a_deux_coproprietaires_non_nomme_detecte():
    # t15 : « 60 % des tantièmes » ne dit pas que le syndicat n'a que deux membres.
    question = "Un copropriétaire qui détient 60 % des tantièmes peut-il décider seul en assemblée ?"
    assert regime_particulier_non_nomme(question, _T15, [_DEUX, _VOIX])
    assert articles_regime_commun([_DEUX, _VOIX]) == [_VOIX]


def test_syndicat_a_deux_coproprietaires_nomme_pas_detecte():
    question = "Notre copropriété ne compte que deux copropriétaires : puis-je décider seul ?"
    assert not regime_particulier_non_nomme(question, _T15, [_DEUX, _VOIX])


def test_reserve_d_un_regime_de_copropriete():
    finale = reserver_regime_particulier(_T15, [_DEUX, _VOIX])
    assert finale.reponse.startswith(
        "Si la copropriété relève de la « Section 2 : Dispositions particulières aux syndicats"
    )


def test_decision_unilaterale_nomme_le_syndicat_a_deux():
    # v041 : seule une décision de « l'autre » copropriétaire est en cause.
    question = "Mon voisin copropriétaire a pris une décision unilatérale sur notre bien commun."
    assert not regime_particulier_non_nomme(question, _T15, [_DEUX, _VOIX])


def test_rappel_regroupe_les_passages_d_un_meme_article():
    deux_passages = _T15.model_copy(update={"citations": [
        Citation(doc_id=_COPRO, article="41-16", passage="A."),
        Citation(doc_id=_COPRO, article="41-16", passage="B."),
    ]})
    commune = ReponseGeneree(
        refus=False, reponse="Non.",
        citations=[Citation(doc_id=_COPRO, article="22", passage="réduit")],
    )
    finale = rappeler_regime_particulier(commune, deux_passages, [_DEUX, _VOIX])
    assert finale.reponse.count("Section 2") == 1
    assert "l'article 41-16 prévoit : « A. » ; « B. »" in finale.reponse


_PLUS_VALUE_PRO = SimpleNamespace(
    doc_id="code_impot",
    content="Article 151 septies B\nLes plus-values à long terme sont imposées après un abattement.",
    metadata={
        "article": "151 septies B",
        "section": "VIII : Dispositions communes > 1 quater : Plus-values réalisées dans le cadre "
        "d'une activité agricole, artisanale, commerciale, industrielle ou libérale",
    },
)
_REPONSE_PLUS_VALUE_PRO = ReponseGeneree(
    refus=False,
    reponse="La plus-value est imposée après un abattement.",
    citations=[Citation(doc_id="code_impot", article="151 septies B", passage="imposées après un abattement")],
)


def test_plus_values_professionnelles_non_nommees_detectees():
    # c01 (2026-12-09) : « commerce » vaut aussi pour les murs, vendus par un
    # particulier ; seule une activité professionnelle nomme ce régime.
    resultats = [_PLUS_VALUE_PRO]
    q = "Comment est imposée la plus-value lors de la vente d'un commerce à 480 000 € ?"
    assert regime_particulier_non_nomme(q, _REPONSE_PLUS_VALUE_PRO, resultats)
    nommee = "Comment est imposée la plus-value de cession d'un fonds de commerce ?"
    assert not regime_particulier_non_nomme(nommee, _REPONSE_PLUS_VALUE_PRO, resultats)
