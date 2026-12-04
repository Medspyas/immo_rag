"""Tests de decomposition.py : points de droit d'une question, ajoutés après
les résultats de la question posée."""
import json

from app.rag.decomposition import SOUS_QUESTIONS_MAX, ajouter_sous_questions, decomposer


class _LLM:
    def __init__(self, reponse):
        self._reponse = reponse
        self.appels = 0

    def generer(self, consigne, question):
        self.appels += 1
        return self._reponse


class _Resultat:
    def __init__(self, doc_id, article, score):
        self.id = f"{doc_id}-{article}"
        self.doc_id = doc_id
        self.score_rerank = score
        self.metadata = {"article": article}


def test_decomposer_rend_les_questions_du_modele():
    llm = _LLM(json.dumps({"questions": ["Q1 ?", "Q2 ?"]}))
    assert decomposer("ma question", llm) == ["Q1 ?", "Q2 ?"]


def test_decomposer_ecarte_doublons_vides_et_question_posee():
    llm = _LLM(json.dumps({"questions": ["Q1 ?", " q1 ? ", "", "ma question", 3]}))
    assert decomposer("ma question", llm) == ["Q1 ?"]


def test_decomposer_plafonne_le_nombre_de_questions():
    llm = _LLM(json.dumps({"questions": [f"Q{i} ?" for i in range(6)]}))
    assert len(decomposer("x", llm)) == SOUS_QUESTIONS_MAX


def test_decomposer_illisible_rend_une_liste_vide():
    assert decomposer("x", _LLM("pas du json")) == []
    assert decomposer("x", _LLM(json.dumps({"questions": "Q ?"}))) == []


def test_decomposer_ecarte_une_question_trop_longue():
    assert decomposer("x", _LLM(json.dumps({"questions": ["a" * 5000]}))) == []


def test_ajouter_garde_la_recherche_d_origine_en_tete_et_dans_l_ordre():
    origine = [_Resultat("loi", "2", 0.5), _Resultat("loi", "15", 0.4)]
    autres = [[_Resultat("loi", "8", 0.9), _Resultat("loi", "2", 0.99)], [_Resultat("loi", "8-1", 0.7)]]
    resultats = ajouter_sous_questions(origine, autres, k=5)
    assert [r.metadata["article"] for r in resultats] == ["2", "15", "8", "8-1"]
    # L'article déjà trouvé garde sa note d'origine.
    assert resultats[0].score_rerank == 0.5


def test_ajouter_plafonne_les_articles_ajoutes_et_garde_les_mieux_notes():
    autres = [[_Resultat("loi", "a", 0.2), _Resultat("loi", "b", 0.8)], [_Resultat("loi", "c", 0.5)]]
    resultats = ajouter_sous_questions([], autres, k=2)
    assert [r.metadata["article"] for r in resultats] == ["b", "c"]


def test_ajouter_un_meme_article_par_deux_sous_questions_garde_sa_meilleure_note():
    autres = [[_Resultat("loi", "8", 0.3)], [_Resultat("loi", "8", 0.6)]]
    resultats = ajouter_sous_questions([], autres, k=5)
    assert len(resultats) == 1 and resultats[0].score_rerank == 0.6
