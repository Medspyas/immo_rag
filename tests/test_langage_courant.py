import json

from app.rag.langage_courant import (
    CONSIGNE_LANGAGE_COURANT,
    reformuler_en_termes_juridiques,
)


class _LLM:
    def __init__(self, sortie):
        self.sortie = sortie
        self.appels = []

    def generer(self, consigne, question):
        self.appels.append((consigne, question))
        if isinstance(self.sortie, Exception):
            raise self.sortie
        return self.sortie


def test_question_reecrite():
    llm = _LLM(json.dumps({"question": "Le bailleur peut-il résilier le bail ?"}))
    assert reformuler_en_termes_juridiques("mon proprio peut me virer", llm) == (
        "Le bailleur peut-il résilier le bail ?"
    )
    assert llm.appels == [(CONSIGNE_LANGAGE_COURANT, "mon proprio peut me virer")]


def test_echec_du_modele_renvoie_none():
    assert reformuler_en_termes_juridiques("proprio ?", _LLM(RuntimeError("quota"))) is None


def test_sortie_illisible_vide_ou_trop_longue_renvoie_none():
    for sortie in ("pas du json", json.dumps({"question": " "}), json.dumps({"question": 3}),
                   json.dumps({"autre": 1}), json.dumps({"question": "x" * 1001})):
        assert reformuler_en_termes_juridiques("proprio ?", _LLM(sortie)) is None


def test_question_inchangee_renvoie_none():
    llm = _LLM(json.dumps({"question": "Quel préavis ?"}))
    assert reformuler_en_termes_juridiques("Quel préavis ? ", llm) is None

