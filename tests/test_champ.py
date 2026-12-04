"""Champ d'application joint aux articles (app/rag/champ.py)."""
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.rag.champ import CRITERES, ajouter_champs

L = "loi_06_07_1989"
TITRE_1 = "Titre Ier : Des rapports entre bailleurs et locataires > Chapitre II : De la durée"
TITRE_1_BIS = "Titre Ier bis : Des rapports entre bailleurs et locataires dans les logements meublés"


def _r(article, section, score=0.8, doc_id=L):
    return SimpleNamespace(
        id=uuid4(), doc_id=doc_id, content=f"Article {article}",
        metadata={"article": article, "section": section}, score_rerank=score,
    )


class _Index:
    def __init__(self, articles):
        self._articles = {a.metadata["article"]: a for a in articles}

    def article(self, famille, numero):
        return self._articles.get(numero)


@pytest.mark.parametrize("question", [
    "le locataire ne vit pas dans ce logement (c'est un logement secondaire)",
    "c'est sa résidence secondaire",
    "il l'a pris pour son fils sinon il finissait dans la rue",
    "le studio que je loue pour elle, moi je n'y vis pas",
    "je loue ma maison de vacances",
    "un logement de fonction",
])
def test_criteres_de_champ_reconnus(question):
    assert CRITERES.search(question)


@pytest.mark.parametrize("question", [
    "Quel est le délai de préavis du locataire ?",
    "le proprio peut garder ma caution ?",
    "je vends mon appartement, je paie des impôts ?",
    "je suis obliger de prendre une assurance pour mon appart en location ?",
])
def test_question_sans_critere_de_champ(question):
    assert not CRITERES.search(question)


def test_article_de_champ_ajoute_en_tete_avec_la_meilleure_note():
    art2 = _r("2", "Titre Ier : Des rapports > Chapitre Ier", score=None)
    resultats = [_r("14-1", TITRE_1, 0.65), _r("1729", None, 0.9, doc_id="code_civil")]
    sortie = ajouter_champs("il ne vit pas dans le logement", resultats, _Index([art2]))
    assert [r.metadata["article"] for r in sortie] == ["2", "14-1", "1729"]
    assert sortie[0].metadata["champ_du_texte"] is True
    assert sortie[0].score_rerank == 0.9


def test_article_de_champ_deja_present_deplace_en_tete():
    resultats = [_r("14-1", TITRE_1, 0.7), _r("2", TITRE_1, 0.3)]
    sortie = ajouter_champs("résidence secondaire", resultats, _Index([]))
    assert [r.metadata["article"] for r in sortie] == ["2", "14-1"]
    assert sortie[0].score_rerank == 0.3


def test_un_seul_article_de_champ_pour_les_titres_de_la_loi_de_1989():
    art2 = _r("2", "Titre Ier :", score=None)
    resultats = [_r("15", TITRE_1), _r("25-8", TITRE_1_BIS), _r("14", TITRE_1)]
    sortie = ajouter_champs("résidence secondaire", resultats, _Index([art2]))
    assert [r.metadata["article"] for r in sortie] == ["2", "15", "25-8", "14"]


@pytest.mark.parametrize(
    ("question", "numero"),
    [
        ("un travailleur saisonnier loue un appartement meublé", "25-3"),
        ("le bail mobilité s'applique-t-il aux logements-foyers ?", "25-12"),
        ("ma résidence secondaire", "2"),
    ],
)
def test_article_de_champ_choisi_selon_le_regime_de_la_question(question, numero):
    champ = _r(numero, "Titre Ier :", score=None)
    sortie = ajouter_champs(question, [_r("15", TITRE_1)], _Index([champ]))
    assert sortie[0].metadata["article"] == numero


def test_rien_sans_critere_ni_index():
    resultats = [_r("15", TITRE_1)]
    assert ajouter_champs("Quel préavis ?", resultats, _Index([])) is resultats
    assert ajouter_champs("résidence secondaire", resultats, None) is resultats



# Début de l'article 2 de la loi de 1989 (texte Légifrance).
_ART2 = "Article 2\nLes dispositions du présent titre sont d'ordre public.\nLe présent titre s'applique aux locations de locaux à usage d'habitation ou à usage mixte professionnel et d'habitation, et qui constituent la résidence principale du preneur, ainsi qu'aux garages, aires et places de stationnement, jardins et autres locaux, loués accessoirement au local principal par le même bailleur. La résidence principale est entendue comme le logement occupé au moins huit mois par an, sauf obligation professionnelle, raison de santé ou cas de force majeure, soit par le preneur ou son conjoint, soit par une personne à charge au sens du code de la construction et de l'habitation.\nToutefois, ce titre ne s'applique pas :\n1° Aux logements-foyers, à l'exception du premier alinéa de l'article 6 et de l'article 20-1 ;\n2° Aux logements meublés, régis par le titre Ier bis ;\n2° bis Aux logements meublés loués dans le cadre d'un bail mobilité, régis par le titre Ier ter ;\n3° Aux logements attribués ou loués en raison de l'exercice d'une fonction ou de l'occupation d'un emploi et aux locations consenties aux travailleurs saisonniers, à l'exception de l'article 3-3, des deux premiers alinéas de l'article 6, de l'article 20-1 et de l'article 24-1 ;"


def _art2():
    return SimpleNamespace(
        doc_id="loi_06_07_1989",
        content=_ART2,
        metadata={
            "article": "2",
            "champ_du_texte": True,
            "titre": "Loi n° 89-462 du 6 juillet 1989 tendant à améliorer les rapports locatifs",
        },
    )


def _reponse(**champs):
    from app.rag.generator import ReponseGeneree

    return ReponseGeneree(**champs)


def _citation(article, passage="x", doc_id="loi_06_07_1989"):
    from app.rag.generator import Citation

    return Citation(doc_id=doc_id, article=article, passage=passage)


def test_note_de_champ_jointe_a_un_refus_qui_reste_un_refus():
    from app.rag.champ import note_de_champ

    sortie = note_de_champ(
        "le locataire n'y vit pas, c'est sa résidence secondaire",
        _reponse(refus=True, motif="aucun article applicable"),
        [_art2()],
    )
    assert sortie.refus and sortie.motif == "aucun article applicable"
    assert sortie.reponse.startswith("Champ d'application (Loi n° 89-462 du 6 juillet 1989, article 2)")
    assert [c.passage[:30] for c in sortie.citations] == [
        "Le présent titre s'applique au",
        "La résidence principale est en",
    ]
    # Phrases recopiées telles quelles : elles se retrouvent dans l'article.
    assert all(c.passage in _ART2 for c in sortie.citations)


def test_note_de_champ_en_tete_d_une_reponse_qui_applique_un_autre_article_du_titre():
    from app.rag.champ import note_de_champ

    reponse = _reponse(refus=False, reponse="Le bail est résilié.", citations=[_citation("14-1")])
    sortie = note_de_champ("il l'a pris pour son fils", reponse, [_art2()])
    assert sortie.reponse.startswith("Champ d'application")
    assert sortie.reponse.endswith("Le bail est résilié.")


def test_note_de_champ_ajoute_seulement_les_phrases_absentes():
    from app.rag.champ import note_de_champ

    phrase = next(p for p in _ART2.split(chr(10)) if p.startswith("Le présent titre")).split(". La")[0] + "."
    reponse = _reponse(refus=False, reponse="Hors champ.", citations=[_citation("2", phrase)])
    sortie = note_de_champ("je n'y vis pas", reponse, [_art2()])
    assert "Précision — Champ d'application" in sortie.reponse
    assert [c.passage[:20] for c in sortie.citations[1:]] == ["La résidence princip"]


def test_note_de_champ_exclusion_du_logement_de_fonction():
    from app.rag.champ import note_de_champ

    sortie = note_de_champ("mon logement de fonction", _reponse(refus=True, motif="m"), [_art2()])
    assert [c.passage[:25] for c in sortie.citations] == [
        "Toutefois, ce titre ne s'",
        "3° Aux logements attribué",
    ]


def test_note_de_champ_sans_effet_hors_du_texte_ou_sans_article_de_champ():
    from app.rag.champ import note_de_champ

    hoguet = _reponse(refus=False, reponse="r", citations=[_citation("3", doc_id="loi_hoguet")])
    assert note_de_champ("meublés saisonniers", hoguet, [_art2()]) is hoguet
    refus = _reponse(refus=True, motif="m")
    autre = SimpleNamespace(doc_id="loi_06_07_1989", content="x", metadata={"article": "15"})
    assert note_de_champ("ma résidence secondaire", refus, [autre]) is refus


def test_consigne_de_champ_avec_la_glose_du_preneur_pour_l_article_2():
    from app.rag.champ import CONSIGNE_CHAMP, consigne_champ

    assert consigne_champ("2").startswith(CONSIGNE_CHAMP)
    assert "personne à sa charge" in consigne_champ("2")
    assert consigne_champ("25-3") == CONSIGNE_CHAMP


# --- Qualification de la situation et branches (2026-11-24) ----------------

class _LLMFixe:
    """Doublure : renvoie toujours la même réponse JSON."""

    def __init__(self, reponse):
        self.reponse = reponse

    def generer(self, consigne, question):
        import json

        return self.reponse if isinstance(self.reponse, str) else json.dumps(self.reponse)


Q_S01 = ("est ce qu'un propriétaire peut virer un locataire, sachant que ce locataire heberge "
         "son fils, que son fils paye le loyer et que le locataire ne vit pas dans ce logement")
Q_S12 = "je loue une maison qui est ma résidence secondaire, sans bail écrit, le proprio veut que je parte"


def test_qualification_incertaine_quand_on_ignore_si_l_occupant_est_a_charge():
    from app.rag.champ import decision_de_champ, qualifier_situation

    q = qualifier_situation(Q_S01, _LLMFixe({
        "role_utilisateur": "autre", "locataire": "ce locataire", "preneur_y_vit": "non",
        "preuve_preneur": "le locataire ne vit pas dans ce logement", "occupant": "son fils",
        "preuve_occupant": "ce locataire heberge son fils",
        "occupant_conjoint_ou_a_charge": "inconnu", "preuve_charge": "",
    }))
    assert decision_de_champ(q) == "incertain"


def test_qualification_hors_champ_pour_une_residence_secondaire_sans_occupant():
    from app.rag.champ import decision_de_champ, qualifier_situation

    q = qualifier_situation(Q_S12, _LLMFixe({
        "role_utilisateur": "locataire", "locataire": "je", "preneur_y_vit": "non",
        "preuve_preneur": "ma résidence secondaire", "occupant": "",
    }))
    assert decision_de_champ(q) == "hors"


@pytest.mark.parametrize(
    ("question", "reponse"),
    [
        # Preuve absente de la question.
        (Q_S12, {"preneur_y_vit": "non", "preuve_preneur": "il habite ailleurs"}),
        # Preuve qui nomme le locataire sans dire qu'il n'y vit pas (v009).
        (("Mon locataire occupe son appartement seulement six mois par an pour des raisons "
         "professionnelles, est-il considéré comme résidence principale ?"),
         {"preneur_y_vit": "non", "preuve_preneur": "Mon locataire"}),
        # L'utilisateur est le bailleur, mais pris pour le locataire.
        ("je loue ma résidence secondaire à des étudiants, je peux augmenter le loyer ?",
         {"role_utilisateur": "bailleur", "locataire": "je", "preneur_y_vit": "non",
          "preuve_preneur": "ma résidence secondaire"}),
    ],
)
def test_qualification_sans_preuve_valable_suit_le_chemin_habituel(question, reponse):
    from app.rag.champ import decision_de_champ, qualifier_situation

    assert decision_de_champ(qualifier_situation(question, _LLMFixe(reponse))) is None


def test_a_charge_retenu_seulement_sur_une_preuve_qui_le_dit():
    from app.rag.champ import qualifier_situation

    commun = {"preneur_y_vit": "non", "preuve_preneur": "le locataire ne vit pas dans ce logement",
              "occupant": "son fils", "preuve_occupant": "son fils"}
    q = qualifier_situation(Q_S01, _LLMFixe({**commun, "occupant_conjoint_ou_a_charge": "oui",
                                              "preuve_charge": "son fils paye le loyer"}))
    assert q.occupant_conjoint_ou_a_charge == "inconnu"
    q = qualifier_situation(
        "ma fille, qui est à ma charge, vit dans le studio que je loue, je n'y vis pas",
        _LLMFixe({**commun, "preuve_preneur": "je n'y vis pas", "occupant": "ma fille",
                  "preuve_occupant": "ma fille", "occupant_conjoint_ou_a_charge": "oui",
                  "preuve_charge": "qui est à ma charge"}),
    )
    assert q.occupant_conjoint_ou_a_charge == "oui"


def test_qualification_illisible():
    from app.rag.champ import qualifier_situation

    assert qualifier_situation(Q_S12, _LLMFixe("pas du JSON")) is None


@pytest.mark.parametrize(
    ("preneur", "occupant", "charge", "attendu"),
    [
        ("oui", "", "inconnu", None),
        ("inconnu", "son fils", "inconnu", None),
        ("non", "", "inconnu", "hors"),
        ("non", "son fils", "non", "hors"),
        ("non", "son fils", "oui", None),
        ("non", "son fils", "inconnu", "incertain"),
    ],
)
def test_decision_de_champ_selon_l_article_2(preneur, occupant, charge, attendu):
    from app.rag.champ import Qualification, decision_de_champ

    q = Qualification(preneur_y_vit=preneur, occupant=occupant, occupant_conjoint_ou_a_charge=charge)
    assert decision_de_champ(q) == attendu


def test_branche_hors_sans_les_titres_reserves_a_la_residence_principale():
    from app.rag.champ import articles_de_branche

    art2 = _art2()
    art2.metadata["section"] = TITRE_1
    resultats = [
        art2, _r("15", TITRE_1), _r("25-8", TITRE_1_BIS),
        _r("25-13", "Titre Ier ter : bail mobilité"), _r("1736", "Livre III", doc_id="code_civil"),
    ]
    assert [r.metadata["article"] for r in articles_de_branche(resultats, "hors")] == ["25-13", "1736"]
    assert [r.metadata["article"] for r in articles_de_branche(resultats, "dans")] == [
        "15", "25-8", "25-13", "1736",
    ]


def test_droit_commun_de_la_fin_du_bail_joint_seulement_sur_un_depart():
    from app.rag.champ import droit_commun_fin_du_bail

    index = _Index([_r(n, "Livre III", doc_id="code_civil") for n in ("1736", "1737", "1738", "1739")])
    assert [r.metadata["article"] for r in droit_commun_fin_du_bail(Q_S12, index)] == [
        "1736", "1737", "1738", "1739",
    ]
    assert droit_commun_fin_du_bail("puis-je repeindre le logement ?", index) == []
    assert droit_commun_fin_du_bail(Q_S12, None) == []


def test_glose_de_l_article_1761():
    from app.rag.champ import glose_article

    assert "en cours de bail" in glose_article("code_civil", "1761")
    assert glose_article("code_civil", "1737") is None


def _qualif(**champs):
    from app.rag.champ import Qualification

    return Qualification(**champs)


def test_assemblage_hors_champ():
    from app.rag.champ import assembler_branches

    q = _qualif(preneur_y_vit="non", preuve_preneur="ma résidence secondaire")
    hors = _reponse(refus=False, reponse="Le congé suit l'usage des lieux.",
                    citations=[_citation("1736", doc_id="code_civil")])
    sortie = assembler_branches(Q_S12, [_art2()], q, "hors", hors=hors)
    assert not sortie.refus
    assert "(« ma résidence secondaire »)" in sortie.reponse
    assert sortie.reponse.endswith("Le congé suit l'usage des lieux.")
    assert [c.article for c in sortie.citations] == ["2", "2", "1736"]
    refus = assembler_branches(Q_S12, [_art2()], q, "hors", hors=_reponse(refus=True, motif="m"))
    assert refus.refus and refus.motif == "m" and refus.reponse.startswith("Champ d'application")


def test_assemblage_incertain_une_branche_refusee():
    from app.rag.champ import assembler_branches

    q = _qualif(preneur_y_vit="non", occupant="son fils", preuve_occupant="heberge son fils")
    dans = _reponse(refus=False, reponse="Congé de l'article 15.", citations=[_citation("15")])
    sortie = assembler_branches(Q_S01, [_art2()], q, "incertain", dans=dans,
                                hors=_reponse(refus=True, motif="m"))
    assert not sortie.refus
    assert "Tout dépend de l'occupant (« son fils »)" in sortie.reponse
    assert "s'applique :\nCongé de l'article 15." in sortie.reponse
    assert "Sinon, la loi de 1989 ne s'applique pas à ce bail : pas de réponse vérifiée" in sortie.reponse
    tout_refuse = assembler_branches(Q_S01, [_art2()], q, "incertain",
                                     dans=_reponse(refus=True), hors=_reponse(refus=True))
    assert tout_refuse.refus


# --- Sous-question par branche (2026-11-28) ----------------------------------

def test_sous_question_recoit_la_question_posee():
    from app.rag.champ import sous_question

    class _Espion(_LLMFixe):
        def generer(self, consigne, question):
            self.message = question
            return super().generer(consigne, question)

    llm = _Espion({"question": "Le bailleur peut-il donner congé au locataire ?"})
    assert sous_question("mon proprio peut me virer ?", llm) == (
        "Le bailleur peut-il donner congé au locataire ?"
    )
    assert llm.message == "mon proprio peut me virer ?"


@pytest.mark.parametrize("reponse", ["pas du json", {"autre": "x"}, {"question": "  "},
                                     {"question": 3}, {"question": "x" * 1001}])
def test_sous_question_illisible_vaut_none(reponse):
    from app.rag.champ import sous_question

    assert sous_question("question", _LLMFixe(reponse)) is None


@pytest.mark.parametrize("texte", [
    "Le bailleur peut-il résilier le bail si le locataire ne vit pas dans les lieux ?",
    "… si ce dernier y héberge un tiers qui s'acquitte du loyer ?",
    "Le bailleur peut-il reprendre le logement occupé par la fille du locataire ?",
    "Le bailleur d'une résidence secondaire peut-il donner congé ?",
])
def test_sous_question_qui_garde_les_faits_du_cadre_vaut_none(texte):
    from app.rag.champ import sous_question

    assert sous_question("question", _LLMFixe({"question": texte})) is None


@pytest.mark.parametrize("texte", [
    "Le bailleur peut-il donner congé à la fin d'un bail d'habitation ?",
    "Le bailleur peut-il reprendre le logement pour l'habiter lui-même ?",
])
def test_sous_question_garde_les_termes_juridiques(texte):
    from app.rag.champ import sous_question

    assert sous_question("question", _LLMFixe({"question": texte})) == texte


def test_sous_question_seconde_chance_signale_le_fait_du_cadre():
    from app.rag.champ import sous_question

    class _Deux:
        def __init__(self):
            self.messages = []

        def generer(self, consigne, message):
            self.messages.append(message)
            texte = ("Le bailleur peut-il donner congé si le locataire héberge son fils ?"
                     if len(self.messages) == 1 else "Le bailleur peut-il donner congé ?")
            return json.dumps({"question": texte})

    llm = _Deux()
    assert sous_question("question", llm) == "Le bailleur peut-il donner congé ?"
    assert "« héberge »" in llm.messages[1]


def test_sous_question_de_repli_quand_la_question_parle_du_depart():
    from app.rag.champ import SOUS_QUESTION_FIN_DU_BAIL, sous_question

    llm = _LLMFixe({"question": "Le bailleur peut-il expulser le locataire dont le fils paie ?"})
    assert sous_question("le proprio peut virer mon fils ?", llm) == SOUS_QUESTION_FIN_DU_BAIL
    assert sous_question("le proprio peut augmenter le loyer ?", llm) is None
