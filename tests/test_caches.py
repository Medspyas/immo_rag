"""Caches des mesures (eval/caches.py) : mêmes sorties, sans recalcul."""
import pytest

from eval.caches import LLMEnCache, RerankerEnCache


class _Reclasseur:
    def __init__(self):
        self.appels = []

    def rerank(self, query, documents):
        self.appels.append(list(documents))
        notes = [len(d) / 100 for d in documents]
        ordre = sorted(range(len(documents)), key=lambda i: notes[i], reverse=True)
        return [(i, notes[i]) for i in ordre]


def test_reclasseur_meme_classement_et_seuls_les_nouveaux_passages_notes(tmp_path):
    interne = _Reclasseur()
    cache = RerankerEnCache(interne, "m", tmp_path / "c.sqlite")
    docs = ["court", "un peu plus long", "moyen"]
    premier = cache.rerank("q", docs)
    assert premier == interne.rerank("q", docs)
    interne.appels.clear()

    assert cache.rerank("q", docs) == premier
    assert interne.appels == []
    cache.rerank("q", ["moyen", "nouveau passage"])
    assert interne.appels == [["nouveau passage"]]


def test_reclasseur_cle_par_modele_et_par_question(tmp_path):
    interne = _Reclasseur()
    RerankerEnCache(interne, "m1", tmp_path / "c.sqlite").rerank("q", ["a"])
    RerankerEnCache(interne, "m2", tmp_path / "c.sqlite").rerank("q", ["a"])
    RerankerEnCache(interne, "m1", tmp_path / "c.sqlite").rerank("autre", ["a"])
    assert len(interne.appels) == 3


class _LLM:
    nom = "modele"

    def __init__(self, erreur=False):
        self.appels = 0
        self.erreur = erreur
        self.historique = []

    def generer(self, consigne, question):
        self.appels += 1
        if self.erreur:
            raise RuntimeError("quota")
        self.historique.append("modele-qui-a-repondu")
        return f"{consigne}|{question}"


def test_llm_relu_avec_le_modele_qui_avait_repondu(tmp_path):
    interne = _LLM()
    cache = LLMEnCache(interne, tmp_path / "c.sqlite")
    assert cache.generer("c", "q") == "c|q"
    assert cache.generer("c", "q") == "c|q"
    assert interne.appels == 1
    assert interne.historique == ["modele-qui-a-repondu"] * 2
    assert cache.generer("c", "autre") == "c|autre"
    assert interne.appels == 2


def test_llm_erreur_jamais_gardee(tmp_path):
    interne = _LLM(erreur=True)
    cache = LLMEnCache(interne, tmp_path / "c.sqlite")
    for _ in range(2):
        with pytest.raises(RuntimeError):
            cache.generer("c", "q")
    assert interne.appels == 2
