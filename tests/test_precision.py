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


# --- Mémoire de précision : réponse tapée au lieu d'un clic -----------------

def _attente():
    return demander_precision(_QUESTION, _REFUS, [_PRO, _PARTICULIERS]).precision


def test_reponse_tapee_designe_un_choix():
    from app.rag.precision import repondre_a_precision

    attente = _attente()
    fonds, murs = (o.question for o in attente.options)
    # Phrases du test réel du 2026-12-18, fautes comprises.
    for texte in ("fond de cmmerce", "euh oui pardon une boulangerie par exemple",
                  "le fonds", "c'est un restaurant", "la clientèle"):
        assert repondre_a_precision(texte, attente) == fonds, texte
    for texte in ("les murs", "le local commercial", "le bâtiment"):
        assert repondre_a_precision(texte, attente) == murs, texte
    # Clic sur un bouton : la question du choix, telle quelle.
    assert repondre_a_precision(murs, attente) == murs


def test_reponse_ambigue_fait_redemander():
    from app.rag.precision import repondre_a_precision

    attente = _attente()
    for texte in ("oui", "je ne sais pas", "les deux", "le fonds et les murs"):
        assert repondre_a_precision(texte, attente) is attente, texte


def test_autre_question_ferme_la_memoire():
    from app.rag.precision import repondre_a_precision

    attente = _attente()
    for texte in ("pourquoi n'arrive tu pas a repondre ?",
                  "Quel est le délai de préavis d'un locataire ?",
                  "et si je loue le local d'habitation à mon fils pendant que je garde mon activité ailleurs ?"):
        assert repondre_a_precision(texte, attente) is None, texte


def test_memoire_ignoree_si_elle_ne_vient_pas_d_un_aiguillage():
    from app.rag.generator import OptionPrecision, Precision
    from app.rag.precision import repondre_a_precision

    inventee = Precision(question="Autre chose ?", options=[OptionPrecision(libelle="x", question="y")])
    assert repondre_a_precision("le fonds", inventee) is None


def test_articles_du_regime_choisi_par_la_precision():
    from app.rag.precision import articles_du_regime_choisi

    attente = _attente()
    fonds, murs = (o.question for o in attente.options)
    autre = SimpleNamespace(doc_id="code_impot", content="Article 248 E", metadata={
        "article": "248 E", "section": "Plus-values réalisées par les entreprises"})
    resultats = [_PARTICULIERS, autre, _PRO]
    assert articles_du_regime_choisi(fonds, resultats) == [_PRO]
    assert articles_du_regime_choisi(murs, resultats) == [_PARTICULIERS]
    # Sans précision, ou sans article du régime choisi : pas de filtre.
    assert articles_du_regime_choisi(_QUESTION, resultats) is None
    assert articles_du_regime_choisi(fonds, [_PARTICULIERS, autre]) is None


def test_reporter_precision_garde_le_choix_du_tour_precedent():
    from app.rag.precision import reporter_precision

    fonds = (
        "Plus-value d'un commerce acheté 180 000 € revendu 480 000 € ? Précision : il s'agit "
        "de la vente du fonds de commerce, dans le cadre d'une activité professionnelle."
    )
    marque = "Précision : il s'agit de la vente du fonds de commerce"
    reecrite = "Comment calculer la plus-value de la vente du commerce à 480 000 € ?"
    garde = reporter_precision(reecrite, "donc concernant ce fond de commerce la fait le calcul ?", [fonds])
    assert marque in garde
    assert "Montants de la situation : 180 000 €." in garde  # 480 000 € déjà là
    # Sans précision au tour précédent, ou déjà présente : inchangée.
    assert reporter_precision(reecrite, "et le calcul ?", ["Quel préavis ?"]) == reecrite
    assert reporter_precision(garde, "et le calcul ?", [fonds]) == garde
    # Réécriture sans « plus-value » : le message parle du fonds choisi.
    sans_mot = "Comment calculer l'impôt dû sur la vente du commerce à 480 000 € ?"
    assert marque in reporter_precision(sans_mot, "donc pour ce fond de commerce le calcul ?", [fonds])


def test_reporter_precision_pas_si_autre_choix_autre_bien_ou_autre_sujet():
    from app.rag.precision import reporter_precision

    fonds = "Plus-value ? Précision : il s'agit de la vente du fonds de commerce, dans le cadre d'une activité professionnelle."
    q = "Comment est imposée la plus-value ?"
    assert reporter_precision(q, "et pour les murs ?", [fonds]) == q
    assert reporter_precision(q, "et pour un appartement ?", [fonds]) == q
    autre = "Quel est le préavis du locataire ?"
    assert reporter_precision(autre, "et le préavis ?", [fonds]) == autre


def test_garder_precision_apres_reecriture_juridique():
    from app.rag.precision import garder_precision

    marque = "Précision : il s'agit de la vente des murs du local, détenus par un particulier."
    question = f"Plus-value d'un commerce vendu 480 000 € ? {marque}"
    reecrite = "Comment s'applique l'impôt sur la plus-value immobilière pour 480 000 € ?"
    assert garder_precision(question, reecrite) == f"{reecrite} {marque}"
    assert garder_precision(question, f"{reecrite} {marque}") == f"{reecrite} {marque}"
    assert garder_precision("Plus-value ?", reecrite) == reecrite
