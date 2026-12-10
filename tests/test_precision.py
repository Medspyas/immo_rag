"""Demande de précision à choix fermés (precision.py)."""
from types import SimpleNamespace

from app.rag.generator import ReponseGeneree
from app.rag.precision import MOTIF_PRECISION, demander_precision

_SECTION_PRO = (
    "VIII : Dispositions communes > 1 quater : Plus-values réalisées dans le cadre d'une activité "
    "agricole, artisanale, commerciale, industrielle ou libérale"
)
_SECTION_PARTICULIERS = (
    "VII ter : Plus-values de cession à titre onéreux de biens ou de droits de toute nature "
    "> 2. Biens et droits mobiliers ou immobiliers"
)
_PRO = SimpleNamespace(doc_id="code_impot", content="Article 151 septies", metadata={
    "article": "151 septies", "section": _SECTION_PRO})
_PARTICULIERS = SimpleNamespace(doc_id="code_impot", content="Article 150 U", metadata={
    "article": "150 U", "section": _SECTION_PARTICULIERS})
_REFUS = ReponseGeneree(refus=True, motif="information insuffisante")
_QUESTION = "un commerce vendu 480 000 €, comment se passe la plus-value ?"


def test_refus_avec_les_deux_regimes_devient_une_precision():
    reponse = demander_precision(_QUESTION, _REFUS, [_PRO, _PARTICULIERS])
    assert reponse.refus and reponse.motif == MOTIF_PRECISION
    assert "fonds de commerce ou des murs" in reponse.precision.question
    libelles = [o.libelle for o in reponse.precision.options]
    assert libelles == ["Le fonds de commerce", "Les murs du local"]
    # Chaque choix renvoie la question d'origine complétée du fait retenu,
    # qui tranche ensuite l'aiguillage (pas de nouvelle demande).
    choix = reponse.precision.options[0].question
    assert choix.startswith(_QUESTION) and "Précision : il s'agit de la vente du fonds de commerce" in choix
    assert demander_precision(choix, _REFUS, [_PRO, _PARTICULIERS]).precision is None


def test_pas_de_precision_si_la_question_tranche():
    for q in ("Plus-value de cession d'un fonds de commerce vendu 480 000 € ?",
              "Plus-value sur la vente des murs d'un local commercial ?"):
        assert demander_precision(q, _REFUS, [_PRO, _PARTICULIERS]).precision is None
    # La réécriture en termes juridiques peut aussi trancher.
    assert demander_precision(_QUESTION, _REFUS, [_PRO, _PARTICULIERS], "cession d'une entreprise").precision is None


def test_pas_de_precision_avec_un_seul_regime_ou_une_reponse():
    assert demander_precision(_QUESTION, _REFUS, [_PRO]).precision is None
    assert demander_precision(_QUESTION, _REFUS, [_PARTICULIERS]).precision is None
    donnee = ReponseGeneree(refus=False, reponse="La plus-value est exonérée.")
    assert demander_precision(_QUESTION, donnee, [_PRO, _PARTICULIERS]) is donnee


def test_pas_de_precision_si_la_question_complete_serait_trop_longue():
    longue = "plus-value d'un commerce " * 45
    assert demander_precision(longue, _REFUS, [_PRO, _PARTICULIERS]).precision is None


def test_demi_reponse_sur_un_regime_remplacee_par_la_precision():
    # c01 : réponse sur le seul régime professionnel, rédaction sur l'autre
    # régime refusée → question fermée plutôt que « Dans un autre cas… ».
    from app.rag.generator import Citation
    from app.rag.precision import reserver_ou_demander

    reponse = ReponseGeneree(refus=False, reponse="La plus-value est calculée…", citations=[
        Citation(doc_id="code_impot", article="151 septies", passage="calculée")])
    precisee = reserver_ou_demander(_QUESTION, reponse, [_PRO, _PARTICULIERS])
    assert precisee.refus and precisee.precision is not None
    # Sans l'autre régime dans les articles : réponse réservée comme avant.
    reservee = reserver_ou_demander(_QUESTION, reponse, [_PRO])
    assert not reservee.refus and reservee.reponse.startswith("Si la plus-value relève du")
