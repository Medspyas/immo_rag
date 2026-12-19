"""Tests de la chaîne d'ingestion.

Aucune base ni aucun modèle réel : les embeddings et la base vectorielle sont
remplacés par des doublures qui se contentent d'enregistrer ce qu'on leur passe.
On vérifie l'enchaînement des étapes, pas la qualité des vecteurs.
"""
from __future__ import annotations

import json
import uuid
from uuid import uuid4

from app.config import Settings
from app.rag.chunking import RawChunk
from app.rag.fenetres import fenetres_article
from app.rag.generator import (
    CONSIGNE_COMPLETUDE,
    CONSIGNE_HORS_REGIME,
    CONSIGNE_ROLES_ARTICLE,
    CONSIGNE_ROLES_QUESTION,
    Citation,
    ReponseGeneree,
)
from app.rag.langage_courant import CONSIGNE_LANGAGE_COURANT
from app.rag.nli import ScoreNLI
from app.rag.pipeline import (
    construire_index_bm25,
    construire_retriever,
    documents_bm25,
    fichiers_du_corpus,
    identifiant_chunk,
    ingerer_document,
    lire_source,
    preparer_morceaux,
    rechercher,
    relire_conclusion,
    repondre,
)
from app.rag.retriever import HybridRetriever
from app.rag.suivi import CONSIGNE_SUIVI, Echange
from app.rag.vector_store import Chunk

# Deux articles, dont un abrogé (marqueurs posés par le nettoyage en amont).
TEXTE = """Loi d'essai

Article 1
Le locataire donne congé avec un préavis de trois mois.

=== ARTICLE ABROGÉ (n'est plus en vigueur — ne pas citer comme droit actuel) ===
Article 2
Ancienne règle sur le dépôt de garantie.
=== FIN ARTICLE ABROGÉ ===

Article 3
Le dépôt de garantie est restitué dans un délai d'un mois.
"""


class _EmbeddingsFake:
    """Renvoie un vecteur trivial par texte et retient les textes reçus, pour
    vérifier ce qui est réellement vectorisé."""

    def __init__(self) -> None:
        self.textes_recus: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.textes_recus = list(texts)
        return [[float(i), 0.0, 0.0] for i, _ in enumerate(texts)]


class _VectorStoreFake:
    """Enregistre l'ordre des appels et les morceaux insérés."""

    def __init__(self) -> None:
        self.appels: list[str] = []
        self.morceaux: list[Chunk] = []

    def delete_by_doc(self, doc_id: str) -> None:
        self.appels.append(f"delete:{doc_id}")

    def upsert(self, chunks: list[Chunk]) -> None:
        self.appels.append(f"upsert:{len(chunks)}")
        self.morceaux = list(chunks)


class _ContextGeneratorFake:
    def resumer_document(self, debut_document: str) -> str:
        return "[contexte]"


def test_preparer_morceaux_un_par_article_hors_preambule():
    morceaux = preparer_morceaux(TEXTE, "loi-essai", embeddings=_EmbeddingsFake())
    assert len(morceaux) == 2
    assert [m.metadata["article"] for m in morceaux] == ["1", "3"]


def test_preparer_morceaux_ecarte_l_article_abroge():
    morceaux = preparer_morceaux(TEXTE, "loi-essai", embeddings=_EmbeddingsFake())
    assert "2" not in [m.metadata["article"] for m in morceaux]


def test_preparer_morceaux_identifiants_stables_entre_deux_appels():
    a = preparer_morceaux(TEXTE, "loi-essai", embeddings=_EmbeddingsFake())
    b = preparer_morceaux(TEXTE, "loi-essai", embeddings=_EmbeddingsFake())
    assert [m.id for m in a] == [m.id for m in b]
    assert a[0].id == identifiant_chunk("loi-essai", "1")


def test_preparer_morceaux_sans_contexte_vectorise_le_texte_brut():
    embeddings = _EmbeddingsFake()
    preparer_morceaux(TEXTE, "loi-essai", embeddings=embeddings)
    assert embeddings.textes_recus[0].startswith("Article 1")


def test_preparer_morceaux_avec_contexte_prefixe_le_texte_vectorise():
    embeddings = _EmbeddingsFake()
    morceaux = preparer_morceaux(
        TEXTE,
        "loi-essai",
        embeddings=embeddings,
        contextualizer=_ContextGeneratorFake(),
    )
    assert embeddings.textes_recus[0].startswith("[contexte]")
    assert morceaux[0].content.startswith("[contexte]")


def test_preparer_morceaux_refuse_un_texte_sans_article():
    try:
        preparer_morceaux("Un texte sans le moindre article.", "vide",
                          embeddings=_EmbeddingsFake())
    except ValueError as e:
        assert "Aucun article" in str(e)
    else:
        raise AssertionError("une erreur était attendue")


def test_ingerer_document_supprime_avant_d_inserer():
    store = _VectorStoreFake()
    ingerer_document(TEXTE, "loi-essai", embeddings=_EmbeddingsFake(),
                     vector_store=store)
    assert store.appels == ["delete:loi-essai", "upsert:2"]


def test_ingerer_document_rapport_chiffre():
    store = _VectorStoreFake()
    rapport = ingerer_document(TEXTE, "loi-essai", embeddings=_EmbeddingsFake(),
                               vector_store=store)
    assert rapport.doc_id == "loi-essai"
    assert rapport.articles_indexes == 2
    assert rapport.articles_abroges == 0
    assert rapport.contextualise is False


def test_ingerer_document_signale_la_contextualisation():
    store = _VectorStoreFake()
    rapport = ingerer_document(TEXTE, "loi-essai", embeddings=_EmbeddingsFake(),
                               vector_store=store,
                               contextualizer=_ContextGeneratorFake())
    assert rapport.contextualise is True


def test_fichiers_du_corpus_ecarte_les_textes_non_consolides(tmp_path):
    for nom in ("loi_b.txt", "loi_ALUR.txt", "loi_a.txt", "notes.md"):
        (tmp_path / nom).write_text("x", encoding="utf-8")
    assert fichiers_du_corpus(tmp_path) == ["loi_a.txt", "loi_b.txt"]


def test_fichiers_du_corpus_prefere_le_texte_de_l_api(tmp_path):
    for nom in ("loi_a.txt", "loi_a.json", "loi_b.txt"):
        (tmp_path / nom).write_text("x", encoding="utf-8")
    assert fichiers_du_corpus(tmp_path) == ["loi_a.json", "loi_b.txt"]


def test_lire_source_json_et_txt_donnent_les_memes_articles(tmp_path):
    (tmp_path / "loi.txt").write_text(TEXTE, encoding="utf-8")
    texte = {
        "title": "Loi d'essai",
        "sections": [],
        "articles": [{"num": "2", "content": "<p>Le préavis est de trois mois.</p>",
                      "intOrdre": 1, "etat": "VIGUEUR"}],
    }
    (tmp_path / "loi_api.json").write_text(json.dumps(texte), encoding="utf-8")
    _, articles_txt = lire_source(tmp_path / "loi.txt")
    texte_api, articles_api = lire_source(tmp_path / "loi_api.json")
    assert articles_txt[0].doc_id == "loi"
    assert [(a.doc_id, a.article) for a in articles_api] == [("loi_api", "2")]
    assert "trois mois" in texte_api


def test_preparer_morceaux_utilise_les_articles_fournis():
    articles = [RawChunk(doc_id="loi", article="7", content="Article 7\nTexte.")]
    morceaux = preparer_morceaux("", "loi", embeddings=_EmbeddingsFake(), articles=articles)
    assert [m.metadata["article"] for m in morceaux] == ["7"]


def test_documents_bm25_reprend_id_contenu_et_metadonnees():
    morceaux = preparer_morceaux(TEXTE, "loi-essai", embeddings=_EmbeddingsFake())
    docs = documents_bm25(morceaux)
    assert [d.id for d in docs] == [m.id for m in morceaux]
    assert docs[0].metadata["article"] == "1"
    assert "préavis" in docs[0].content


def test_documents_bm25_indexe_les_questions_sans_toucher_au_contenu():
    morceaux = preparer_morceaux(TEXTE, "loi-essai", embeddings=_EmbeddingsFake())
    docs = documents_bm25(morceaux, {("loi-essai", "1"): ["Combien de temps dure le préavis ?"]})
    assert docs[0].complement == "Combien de temps dure le préavis ?"
    assert "Combien de temps" not in docs[0].content
    assert all(d.complement == "" for d in docs[1:])


def test_documents_bm25_indexe_le_chemin_de_sections():
    articles = [RawChunk(doc_id="cgi", article="32", content="Article 32\nAbattement de 30 %.",
                         section="Section II : Revenus imposables > I : Revenus fonciers")]
    morceaux = preparer_morceaux("", "cgi", embeddings=_EmbeddingsFake(), articles=articles)
    docs = documents_bm25(morceaux, {("cgi", "32"): ["Micro-foncier ?"]})
    assert docs[0].complement == "Section II : Revenus imposables > I : Revenus fonciers\nMicro-foncier ?"
    assert "Revenus fonciers" not in docs[0].content


# --- construire_index_bm25 ---------------------------------------------------


class _MorceauStockeFake:
    def __init__(self, id, doc_id, content, metadata):
        self.id = id
        self.doc_id = doc_id
        self.content = content
        self.metadata = metadata


class _VectorStoreLectureFake:
    def __init__(self, morceaux):
        self._morceaux = morceaux

    def tous(self):
        return self._morceaux


def test_construire_index_bm25_retrouve_un_morceau_range():
    # Corpus dédié (pas TEXTE) : avec seulement 2 documents dont 1 porte le
    # terme cherché, le calcul BM25 classique (idf = log((N-n+0.5)/(n+0.5)))
    # tombe pile sur idf = 0 pour un terme présent dans la moitié du corpus,
    # un artefact de petit corpus qui n'a rien à voir avec ce qui est testé ici.
    stockes = [
        _MorceauStockeFake(uuid.uuid4(), "loi-essai", "Le préavis est de trois mois.", {"article": "1"}),
        _MorceauStockeFake(uuid.uuid4(), "loi-essai", "Le dépôt de garantie est restitué.", {"article": "2"}),
        _MorceauStockeFake(uuid.uuid4(), "loi-essai", "Les charges de copropriété sont réparties.", {"article": "3"}),
    ]
    index = construire_index_bm25(_VectorStoreLectureFake(stockes))
    resultats = index.search("préavis")
    assert resultats
    assert resultats[0].doc_id == "loi-essai"


def test_construire_index_bm25_base_vide_ne_trouve_rien():
    index = construire_index_bm25(_VectorStoreLectureFake([]))
    assert index.search("préavis") == []


# --- construire_retriever ----------------------------------------------------


class _RechercheDenseFake:
    def search(self, query_embedding, k):
        return []


class _RechercheSparseFake:
    def search(self, query, k):
        return []


class _RerankerFake:
    def rerank(self, query, documents):
        return []


def test_construire_retriever_transmet_le_seuil_avec_reclasseur():
    retriever = construire_retriever(
        _settings(seuil_garde_fou_retrieval=0.42),
        _EmbeddingsFake(),
        _RechercheDenseFake(),
        _RechercheSparseFake(),
        reranker=_RerankerFake(),
    )
    assert isinstance(retriever, HybridRetriever)
    assert retriever._seuil_rerank == 0.42


def test_construire_retriever_transmet_le_nombre_de_candidats():
    retriever = construire_retriever(
        _settings(k_par_source=30, k_avant_rerank=25),
        _EmbeddingsFake(),
        _RechercheDenseFake(),
        _RechercheSparseFake(),
        reranker=_RerankerFake(),
    )
    assert retriever._k_par_source == 30
    assert retriever._k_avant_rerank == 25


def test_construire_retriever_ignore_le_seuil_sans_reclasseur():
    retriever = construire_retriever(
        _settings(seuil_garde_fou_retrieval=0.42),
        _EmbeddingsFake(),
        _RechercheDenseFake(),
        _RechercheSparseFake(),
    )
    assert retriever._seuil_rerank is None


# --- repondre (orchestration d'une requête) ---------------------------------


def _settings(**overrides) -> Settings:
    # Second juge de la conclusion coupé par défaut : les LLM factices de ces
    # tests ont un nombre fixe de réponses ; il a ses propres tests.
    base = {"database_url": "postgresql://x", "groq_api_key": "fake-key", "second_juge_conclusion": False}
    base.update(overrides)
    return Settings(**base)


class _ResultatFake:
    def __init__(self, doc_id, content, article="15", score_rerank=0.95):
        self.id = article
        self.score_rerank = score_rerank
        self.doc_id = doc_id
        self.content = content
        self.metadata = {"article": article, "abroge": False}


class _RetrieverFake:
    def __init__(self, resultats):
        self._resultats = resultats
        self.question_recue = None
        self.k_recu = None

    def search(self, question, k=10):
        self.question_recue = question
        self.k_recu = k
        return self._resultats


class _LLMFake:
    def __init__(self, sortie: str):
        self._sortie = sortie

    def generer(self, consigne: str, question: str) -> str:
        return self._sortie


class _NLIToujoursFonde:
    def evaluer(self, premisses: list[str], hypothese: str) -> list[ScoreNLI]:
        return [ScoreNLI(implication=0.99, contradiction=0.0) for _ in premisses]


_ARTICLE_15 = _ResultatFake(
    "loi-89-462", "Le délai de préavis est de trois mois.", article="15"
)

_REPONSE_OK = json.dumps(
    {
        "refus": False,
        "reponse": "Le délai de préavis est de trois mois.",
        "citations": [
            {"doc_id": "loi-89-462", "article": "15", "passage": "Le délai de préavis est de trois mois."}
        ],
    }
)


def test_repondre_enchaine_recherche_generation_et_garde_fous():
    retriever = _RetrieverFake([_ARTICLE_15])
    reponse = repondre(
        "Quel préavis ?", retriever, _LLMFake(_REPONSE_OK), _NLIToujoursFonde(), _settings()
    )
    assert reponse.refus is False
    assert retriever.question_recue == "Quel préavis ?"


def test_repondre_sans_resultat_refuse_sans_appeler_le_modele():
    retriever = _RetrieverFake([])
    appele = []
    class _LLMEspion:
        def generer(self, consigne, question):
            appele.append(True)
            return _REPONSE_OK
    reponse = repondre(
        "Quel préavis ?", retriever, _LLMEspion(), _NLIToujoursFonde(),
        _settings(reformuler_langage_courant=False),
    )
    assert reponse.refus is True
    assert appele == []


class _RetrieverSelonQuestion:
    """Résultats seulement pour les questions listées (étage 1 sinon)."""

    def __init__(self, par_question):
        self._par_question = par_question
        self.questions = []

    def search(self, question, k=10):
        self.questions.append(question)
        return self._par_question.get(question, [])


class _LLMLangageCourant:
    """Réécrit en termes juridiques, puis répond comme _LLMFake."""

    def __init__(self, reecrite):
        self._reecrite = reecrite
        self.consignes = []

    def generer(self, consigne, question):
        self.consignes.append(consigne)
        if consigne == CONSIGNE_LANGAGE_COURANT:
            return json.dumps({"question": self._reecrite})
        return _REPONSE_OK


def test_repondre_question_familiere_reecrite_apres_refus_de_l_etage_1():
    retriever = _RetrieverSelonQuestion({"Quel est le délai de préavis ?": [_ARTICLE_15]})
    llm = _LLMLangageCourant("Quel est le délai de préavis ?")
    reponse = repondre("cb de temps pr partir", retriever, llm, _NLIToujoursFonde(), _settings())
    assert retriever.questions == ["cb de temps pr partir", "Quel est le délai de préavis ?"]
    assert reponse.refus is False
    assert reponse.question_comprise == "Quel est le délai de préavis ?"


def test_refus_de_l_etage_1_reecriture_qui_perd_un_nombre_garde_la_question_posee():
    # s02 (2026-12-12) : « il y a 2 mois » effacé par la réécriture ; ses
    # articles servent, la question posée reste celle du rédacteur.
    reecrite = _ResultatFake("loi-89-462", "Solidarité.", article="8-1", score_rerank=0.9)
    retriever = _RetrieverSelonQuestion({"Le colocataire parti reste-t-il tenu ?": [reecrite]})
    question, resultats = rechercher(
        "coloc parti il y a 2 mois, il paie encore ?", retriever,
        _LLMLangageCourant("Le colocataire parti reste-t-il tenu ?"), _settings(), 5,
    )
    assert question == "coloc parti il y a 2 mois, il paie encore ?"
    assert [r.metadata["article"] for r in resultats] == ["8-1"]


def test_repondre_question_trouvee_n_est_pas_reecrite():
    retriever = _RetrieverSelonQuestion({"Quel préavis ?": [_ARTICLE_15]})
    llm = _LLMLangageCourant("autre")
    reponse = repondre("Quel préavis ?", retriever, llm, _NLIToujoursFonde(), _settings())
    assert CONSIGNE_LANGAGE_COURANT not in llm.consignes
    assert reponse.question_comprise is None


def test_repondre_reecriture_toujours_refusee_garde_le_refus():
    retriever = _RetrieverSelonQuestion({})
    llm = _LLMLangageCourant("Quel est le délai de préavis ?")
    reponse = repondre("cb de temps", retriever, llm, _NLIToujoursFonde(), _settings())
    assert reponse.refus is True
    assert reponse.question_comprise is None
    assert llm.consignes == [CONSIGNE_LANGAGE_COURANT]


def test_repondre_citation_inventee_bascule_en_refus():
    retriever = _RetrieverFake([_ARTICLE_15])
    sortie = json.dumps(
        {
            "refus": False,
            "reponse": "Le préavis est de six mois.",
            "citations": [
                {"doc_id": "loi-89-462", "article": "15", "passage": "le délai de préavis est de six mois"}
            ],
        }
    )
    reponse = repondre("Quel préavis ?", retriever, _LLMFake(sortie), _NLIToujoursFonde(), _settings())
    assert reponse.refus is True
    assert "introuvable" in reponse.motif


def test_repondre_affirmation_non_fondee_bascule_en_refus():
    class _NLIJamaisFonde:
        def evaluer(self, premisses, hypothese):
            return [ScoreNLI(implication=0.0, contradiction=0.0) for _ in premisses]

    retriever = _RetrieverFake([_ARTICLE_15])
    reponse = repondre(
        "Quel préavis ?", retriever, _LLMFake(_REPONSE_OK), _NLIJamaisFonde(), _settings()
    )
    assert reponse.refus is True
    assert "non fondée" in reponse.motif


class _LLMSuivi:
    """Réécrit la question de suivi, puis répond comme _LLMFake."""

    def __init__(self, reecrite: str):
        self._reecrite = reecrite

    def generer(self, consigne: str, question: str) -> str:
        if consigne == CONSIGNE_SUIVI:
            return json.dumps({"question": self._reecrite})
        return _REPONSE_OK


def test_repondre_reecrit_la_question_de_suivi():
    retriever = _RetrieverFake([_ARTICLE_15])
    historique = [Echange(question="Quel préavis pour le locataire ?", reponse="Trois mois.")]
    reponse = repondre(
        "Et pour un meublé ?", retriever, _LLMSuivi("Quel préavis pour un meublé ?"),
        _NLIToujoursFonde(), _settings(), historique=historique,
    )
    assert retriever.question_recue == "Quel préavis pour un meublé ?"
    assert reponse.question_comprise == "Quel préavis pour un meublé ?"


class _LLMSuiviTrace(_LLMSuivi):
    """_LLMSuivi qui garde les messages reçus par le rédacteur."""

    def __init__(self, reecrite: str):
        super().__init__(reecrite)
        self.messages: list[str] = []

    def generer(self, consigne: str, question: str) -> str:
        if consigne != CONSIGNE_SUIVI:
            self.messages.append(question)
        return super().generer(consigne, question)


def test_suivi_de_meme_situation_montre_la_reponse_precedente_au_redacteur():
    marque = (
        "Précision : il s'agit de la vente du fonds de commerce, dans le cadre "
        "d'une activité professionnelle."
    )
    historique = [Echange(
        question=f"Plus-value d'un commerce acheté 180 000 € revendu 480 000 € ? {marque}",
        reponse="Exonération totale si le prix est inférieur ou égal à 500 000 €.",
    )]
    llm = _LLMSuiviTrace("Comment calculer la plus-value du fonds de commerce ?")
    repondre(
        "donc pour ce fond de commerce fais le calcul ?", _RetrieverFake([_ARTICLE_15]), llm,
        _NLIToujoursFonde(), _settings(), historique=historique,
    )
    assert any("Exonération totale si le prix" in m for m in llm.messages)
    # Hors suivi de même situation : rien n'est montré, et rien ne reste.
    autre = _LLMSuiviTrace("Quel préavis pour un meublé ?")
    repondre(
        "Et pour un meublé ?", _RetrieverFake([_ARTICLE_15]), autre, _NLIToujoursFonde(),
        _settings(), historique=[Echange(question="Quel préavis ?", reponse="Trois mois.")],
    )
    assert not any("Trois mois" in m for m in autre.messages)


def test_repondre_sans_historique_ne_signale_aucune_reecriture():
    reponse = repondre(
        "Quel préavis ?", _RetrieverFake([_ARTICLE_15]), _LLMFake(_REPONSE_OK),
        _NLIToujoursFonde(), _settings(),
    )
    assert reponse.question_comprise is None


def test_repondre_transmet_k_au_retriever():
    retriever = _RetrieverFake([_ARTICLE_15])
    repondre("Quel préavis ?", retriever, _LLMFake(_REPONSE_OK), _NLIToujoursFonde(), _settings(), k=3)
    assert retriever.k_recu == 3


def test_repondre_prend_k_dans_la_config_par_defaut():
    retriever = _RetrieverFake([_ARTICLE_15])
    repondre(
        "Quel préavis ?", retriever, _LLMFake(_REPONSE_OK), _NLIToujoursFonde(),
        _settings(k_articles_generation=4),
    )
    assert retriever.k_recu == 4


def test_repondre_est_tracee_quand_langfuse_est_configure(monkeypatch):
    """repondre porte @trace (observability/tracing.py) : un appel doit ouvrir
    un span Langfuse quand un client est disponible, sans changer son résultat."""
    journal: list[str] = []

    class _SpanFake:
        def __enter__(self):
            journal.append("entree")
            return self

        def __exit__(self, *exc):
            journal.append("sortie")
            return False

        def update(self, output=None):
            pass

    class _ClientFake:
        def start_as_current_span(self, name):
            journal.append(f"nom:{name}")
            return _SpanFake()

    monkeypatch.setattr(
        "app.observability.tracing._client_langfuse", lambda: _ClientFake()
    )
    retriever = _RetrieverFake([_ARTICLE_15])
    reponse = repondre(
        "Quel préavis ?", retriever, _LLMFake(_REPONSE_OK), _NLIToujoursFonde(), _settings()
    )
    assert reponse.refus is False
    assert journal == ["nom:repondre", "entree", "sortie"]


def test_preparer_morceaux_vectorise_les_fenetres_des_articles_longs():
    long = " ".join(f"mot{i}" for i in range(600))
    texte = f"Loi d'essai\n\nArticle 1\nLe loyer est payé chaque mois.\n\nArticle 2\n{long}\n"
    morceaux = preparer_morceaux(texte, "loi-essai", embeddings=_EmbeddingsFake())
    assert morceaux[0].fenetres == []
    assert len(morceaux[1].fenetres) == len(fenetres_article(morceaux[1].content)) > 0


def test_construire_index_bm25_indexe_les_questions_des_articles():
    stockes = [
        _MorceauStockeFake(uuid.uuid4(), "loi-essai", "Le préavis est de trois mois.", {"article": "1"}),
        _MorceauStockeFake(uuid.uuid4(), "loi-essai", "Le dépôt de garantie est restitué.", {"article": "2"}),
        _MorceauStockeFake(uuid.uuid4(), "loi-essai", "Les charges sont réparties.", {"article": "3"}),
    ]
    questions = {("loi-essai", "2"): ["Quand récupérer sa caution ?"]}
    index = construire_index_bm25(_VectorStoreLectureFake(stockes), questions)
    assert index.search("caution")[0].id == stockes[1].id


class _LLMSelonConsigne:
    """Répond selon la consigne reçue : rédactions successives d'un côté,
    verdict de complétude de l'autre. Retient les messages de rédaction."""

    def __init__(self, redactions: list[str], completude: str, hors_regime: str = '{"incompatible": false}'):
        self._redactions = list(redactions)
        self._completude = completude
        self._hors_regime = hors_regime
        self.messages_redaction: list[str] = []
        self.appels_completude = 0
        self.appels_hors_regime = 0

    def generer(self, consigne: str, question: str) -> str:
        if consigne == CONSIGNE_COMPLETUDE:
            self.appels_completude += 1
            return self._completude
        if consigne == CONSIGNE_HORS_REGIME:
            self.appels_hors_regime += 1
            return self._hors_regime
        self.messages_redaction.append(question)
        return self._redactions.pop(0)


_INCOMPLETE = json.dumps(
    {
        "complete": False,
        "regle_generale": "Le délai de préavis est de trois mois.",
        "manque": "Le préavis est réduit à un mois en zone tendue.",
    }
)


def _toujours() -> Settings:
    return _settings(controle_completude="toujours")


def test_repondre_controle_cible_ignore_une_reponse_ordinaire():
    # Mode par défaut : une réponse sans dérogation ni régime particulier ne
    # paie pas l'appel au juge (quota gratuit, 2026-10-22).
    llm = _LLMSelonConsigne([_REPONSE_OK], _INCOMPLETE)
    repondre("Quel préavis ?", _RetrieverFake([_ARTICLE_15]), llm, _NLIToujoursFonde(), _settings())
    assert llm.appels_completude == 0


def test_repondre_reponse_incomplete_est_redigee_une_seconde_fois():
    seconde = json.dumps(
        {
            "refus": False,
            "reponse": "Le délai de préavis est de trois mois, réduit à un mois en zone tendue.",
            "citations": [
                {"doc_id": "loi-89-462", "article": "15", "passage": "Le délai de préavis est de trois mois."}
            ],
        }
    )
    llm = _LLMSelonConsigne([_REPONSE_OK, seconde], _INCOMPLETE)
    reponse = repondre("Quel préavis ?", _RetrieverFake([_ARTICLE_15]), llm, _NLIToujoursFonde(), _toujours())
    assert "zone tendue" in reponse.reponse
    # L'élément omis est signalé au LLM ; une seule seconde rédaction.
    assert len(llm.messages_redaction) == 2
    assert "réduit à un mois en zone tendue" in llm.messages_redaction[1]
    assert llm.appels_completude == 1


def test_repondre_reponse_complete_garde_la_premiere_redaction():
    llm = _LLMSelonConsigne([_REPONSE_OK], json.dumps({"complete": True, "manque": ""}))
    reponse = repondre("Quel préavis ?", _RetrieverFake([_ARTICLE_15]), llm, _NLIToujoursFonde(), _settings())
    assert reponse.reponse == "Le délai de préavis est de trois mois."
    assert len(llm.messages_redaction) == 1


def test_repondre_sans_controle_de_completude():
    llm = _LLMSelonConsigne([_REPONSE_OK], _INCOMPLETE)
    repondre(
        "Quel préavis ?", _RetrieverFake([_ARTICLE_15]), llm, _NLIToujoursFonde(),
        _settings(controle_completude="non"),
    )
    assert llm.appels_completude == 0


def test_repondre_seconde_redaction_refusee_garde_la_premiere():
    # Fausse alerte du contrôle : la seconde rédaction échoue aux garde-fous
    # (citation inventée), la première, déjà vérifiée, est gardée (q16).
    inventee = json.dumps(
        {
            "refus": False,
            "reponse": "Le préavis est de six mois.",
            "citations": [{"doc_id": "loi-89-462", "article": "15", "passage": "passage absent de l'article"}],
        }
    )
    llm = _LLMSelonConsigne([_REPONSE_OK, inventee, inventee], _INCOMPLETE)
    reponse = repondre("Quel préavis ?", _RetrieverFake([_ARTICLE_15]), llm, _NLIToujoursFonde(), _toujours())
    assert reponse.refus is False
    assert reponse.reponse == "Le délai de préavis est de trois mois."


def test_repondre_seconde_refusee_rappelle_le_regime_particulier():
    # t15 : la première rédaction, gardée, ne doit pas passer pour la règle
    # commune quand l'article cité relève d'un régime particulier.
    article = _ResultatFake("loi-89-462", "Le délai de préavis est de trois mois.", article="15")
    article.metadata["section"] = "Titre > Dispositions particulières aux logements meublés"
    inventee = json.dumps(
        {
            "refus": False,
            "reponse": "Le préavis est de six mois.",
            "citations": [{"doc_id": "loi-89-462", "article": "15", "passage": "passage absent de l'article"}],
        }
    )
    # Article de régime particulier : l'affirmation passe aussi par le juge.
    juge_ok = json.dumps({"fondees": [True]})
    llm = _LLMSelonConsigne([_REPONSE_OK, juge_ok, inventee, inventee], _INCOMPLETE)
    reponse = repondre("Quel préavis ?", _RetrieverFake([article]), llm, _NLIToujoursFonde(), _settings())
    assert reponse.reponse.startswith("Le délai de préavis est de trois mois.")
    assert "Précision : L'article 15 relève de : « Dispositions particulières aux logements meublés »." in reponse.reponse
    assert llm.appels_hors_regime == 1


def _repondre_regime_meuble(question: str, hors_regime: str):
    """Seconde rédaction refusée sur un article des meublés, verdict hors
    régime donné."""
    article = _ResultatFake("loi-89-462", "Le délai de préavis est de trois mois.", article="15")
    article.metadata["section"] = "Titre > Dispositions particulières aux logements meublés"
    inventee = json.dumps(
        {
            "refus": False,
            "reponse": "Le préavis est de six mois.",
            "citations": [{"doc_id": "loi-89-462", "article": "15", "passage": "passage absent de l'article"}],
        }
    )
    juge_ok = json.dumps({"fondees": [True]})
    llm = _LLMSelonConsigne([_REPONSE_OK, juge_ok, inventee, inventee], _INCOMPLETE, hors_regime)
    return repondre(question, _RetrieverFake([article]), llm, _NLIToujoursFonde(), _settings())


def test_repondre_situation_hors_regime_est_refusee():
    # yh06 : logement de fonction, préavis des meublés appliqué.
    question = "Quel préavis pour quitter mon logement de fonction ?"
    verdict = json.dumps({"mots": "logement de fonction", "incompatible": True})
    reponse = _repondre_regime_meuble(question, verdict)
    assert reponse.refus is True
    assert "logement de fonction" in reponse.motif


def test_repondre_hors_regime_sans_mots_de_la_question_garde_la_premiere():
    # Mots non retrouvés dans la question : verdict ignoré, première gardée.
    verdict = json.dumps({"mots": "contrat de travail", "incompatible": True})
    reponse = _repondre_regime_meuble("Quel préavis pour quitter mon logement ?", verdict)
    assert reponse.refus is False
    assert "Précision :" in reponse.reponse



# --- Situation de la question et cas de l'article cité (v108) -----------------

_ART_553 = _ResultatFake("code_civil", "Toutes constructions sur un terrain sont présumées faites par le propriétaire.", article="553")
_ART_554 = _ResultatFake(
    "code_civil",
    "Le propriétaire du sol qui a fait des constructions avec des matériaux qui ne lui appartenaient pas doit en payer la valeur.",
    article="554",
)
_ART_555 = _ResultatFake(
    "code_civil",
    "Lorsque les constructions ont été faites par un tiers avec des matériaux appartenant à ce dernier, "
    "le propriétaire du fonds a le droit d'obliger le tiers à les enlever.",
    article="555",
)


def _redaction(article: str, passage: str, texte: str) -> str:
    return json.dumps(
        {"refus": False, "reponse": texte, "citations": [{"doc_id": "code_civil", "article": article, "passage": passage}]}
    )


class _LLMRoles:
    """Rédactions successives ; rôles de la question et de l'article figés."""

    def __init__(self, redactions: list[str], roles_article: list[str]):
        self._redactions = list(redactions)
        self._roles_article = roles_article
        self.messages_redaction: list[str] = []

    def generer(self, consigne: str, question: str) -> str:
        if consigne == CONSIGNE_ROLES_QUESTION:
            return json.dumps({"roles": [
                {"role": "propriétaire du terrain", "personne": "le voisin"},
                {"role": "auteur de la construction", "personne": "le voisin"},
                {"role": "propriétaire des matériaux", "personne": "l'utilisateur"},
            ]})
        if consigne == CONSIGNE_ROLES_ARTICLE:
            return json.dumps({
                "phrase": "Lorsque les constructions ont été faites par un tiers avec des matériaux appartenant à ce dernier",
                "roles": [{"role": "x", "personne": p} for p in self._roles_article],
            })
        self.messages_redaction.append(question)
        return self._redactions.pop(0)


_QUESTION_V108 = "Mon voisin a construit sur son terrain avec mes matériaux : puis-je les reprendre ?"
_FAUSSE = _redaction("555", "le propriétaire du fonds a le droit d'obliger le tiers à les enlever", "Le propriétaire du fonds a le droit d'obliger le tiers à les enlever.")
_JUSTE = _redaction("554", "doit en payer la valeur", "Le propriétaire du sol doit en payer la valeur.")


def test_repondre_cas_de_l_article_different_redige_de_nouveau():
    llm = _LLMRoles([_FAUSSE, _JUSTE], ["le propriétaire du fonds", "un tiers", "un tiers"])
    reponse = repondre(
        _QUESTION_V108, _RetrieverFake([_ART_553, _ART_555, _ART_554]), llm, _NLIToujoursFonde(),
        _settings(controle_completude="non"),
    )
    assert reponse.citations[0].article == "554"
    assert len(llm.messages_redaction) == 2
    assert "Contrôle des rôles" in llm.messages_redaction[1]
    assert "auteur de la construction" in llm.messages_redaction[1]


def test_repondre_meme_article_apres_ecart_signale_refuse():
    llm = _LLMRoles([_FAUSSE, _FAUSSE], ["le propriétaire du fonds", "un tiers", "un tiers"])
    reponse = repondre(
        _QUESTION_V108, _RetrieverFake([_ART_553, _ART_555, _ART_554]), llm, _NLIToujoursFonde(),
        _settings(controle_completude="non"),
    )
    assert reponse.refus
    assert "555" in reponse.motif
    assert len(llm.messages_redaction) == 2


def test_repondre_redaction_apres_ecart_confiee_au_redacteur_des_roles():
    # v108 (2026-11-11) : les gpt-oss recitaient l'art. 555 même avec l'écart
    # signalé ; la rédaction refaite passe par le rédacteur dédié (qwen).
    llm = _LLMRoles([_FAUSSE], ["le propriétaire du fonds", "un tiers", "un tiers"])
    redacteur = _LLMRoles([_JUSTE], [])
    reponse = repondre(
        _QUESTION_V108, _RetrieverFake([_ART_553, _ART_555, _ART_554]), llm, _NLIToujoursFonde(),
        _settings(controle_completude="non"), redacteur_roles=redacteur,
    )
    assert reponse.citations[0].article == "554"
    assert len(llm.messages_redaction) == 1
    assert len(redacteur.messages_redaction) == 1
    assert "Contrôle des rôles" in redacteur.messages_redaction[0]


_FAUSSE_DOUBLE = _redaction(
    "555", "le propriétaire du fonds a le droit d'obliger le tiers à les enlever",
    "Lorsqu'un tiers (ici votre voisin) a construit, le propriétaire du fonds (le voisin) "
    "a le droit d'obliger le tiers à les enlever.",
)


def test_repondre_meme_acteur_sous_deux_roles_redige_de_nouveau():
    # v108 (2026-12-13) : juge des rôles sans écart, mais la réponse fait du
    # voisin le tiers et le propriétaire du fonds → écart sans LLM.
    llm = _LLMRoles([_FAUSSE_DOUBLE], ["le voisin", "le voisin", "l'utilisateur"])
    redacteur = _LLMRoles([_JUSTE], [])
    reponse = repondre(
        _QUESTION_V108, _RetrieverFake([_ART_553, _ART_555, _ART_554]), llm, _NLIToujoursFonde(),
        _settings(controle_completude="non"), redacteur_roles=redacteur,
    )
    assert reponse.citations[0].article == "554"
    assert "à la fois" in redacteur.messages_redaction[0]


class _LLMRolesCompletude(_LLMRoles):
    """Comme _LLMRoles, avec une omission signalée par le contrôle de complétude."""

    def generer(self, consigne: str, question: str) -> str:
        if consigne == CONSIGNE_COMPLETUDE:
            return json.dumps({
                "complete": False,
                "regle_generale": "Toutes constructions sur un terrain sont présumées faites par le propriétaire.",
                "manque": "La présomption de l'article 553.",
            })
        return super().generer(consigne, question)


def test_repondre_completude_garde_l_ecart_des_roles_et_le_controle():
    # v108 en réel (2026-11-10) : la rédaction de complétude revenait à
    # l'art. 555 écarté par le contrôle des rôles.
    llm = _LLMRolesCompletude([_FAUSSE, _JUSTE, _FAUSSE], ["le propriétaire du fonds", "un tiers", "un tiers"])
    reponse = repondre(
        _QUESTION_V108, _RetrieverFake([_ART_553, _ART_555, _ART_554]), llm, _NLIToujoursFonde(),
        _toujours(),
    )
    assert len(llm.messages_redaction) == 3
    assert "Contrôle des rôles" in llm.messages_redaction[2]
    assert reponse.citations[0].article == "554"


def test_repondre_cas_de_l_article_conforme_garde_la_reponse():
    llm = _LLMRoles([_FAUSSE], ["le propriétaire du sol", "le propriétaire du sol", "autrui"])
    reponse = repondre(
        _QUESTION_V108, _RetrieverFake([_ART_553, _ART_555, _ART_554]), llm, _NLIToujoursFonde(),
        _settings(controle_completude="non"),
    )
    assert reponse.citations[0].article == "555"
    assert len(llm.messages_redaction) == 1


def test_repondre_sans_situation_personnelle_pas_de_controle_des_roles():
    llm = _LLMRoles([_FAUSSE], ["le propriétaire du fonds", "un tiers", "un tiers"])
    repondre(
        "Un voisin construit avec les matériaux d'autrui : que prévoit la loi ?",
        _RetrieverFake([_ART_553, _ART_555, _ART_554]), llm, _NLIToujoursFonde(),
        _settings(controle_completude="non"),
    )
    assert len(llm.messages_redaction) == 1


def test_repondre_score_faible_reecrit_et_garde_la_meilleure_recherche():
    # L'étage 1 passe (0,28) mais sous le seuil de réécriture : la question
    # réécrite, mieux notée, est gardée.
    mauvais = _ResultatFake("loi-89-462", "Autre article.", article="3", score_rerank=0.28)
    retriever = _RetrieverSelonQuestion({
        "jai trop payé de charges": [mauvais],
        "Quel est le délai de préavis ?": [_ARTICLE_15],
    })
    llm = _LLMLangageCourant("Quel est le délai de préavis ?")
    reponse = repondre("jai trop payé de charges", retriever, llm, _NLIToujoursFonde(), _settings())
    assert retriever.questions == ["jai trop payé de charges", "Quel est le délai de préavis ?"]
    assert reponse.question_comprise == "Quel est le délai de préavis ?"


def test_repondre_score_faible_garde_l_origine_si_la_reecriture_est_moins_bien_notee():
    origine = _ResultatFake("loi-89-462", "Le délai de préavis est de trois mois.", score_rerank=0.5)
    moins_bien = _ResultatFake("loi-89-462", "Autre article.", article="3", score_rerank=0.3)
    retriever = _RetrieverSelonQuestion({
        "Quel préavis ?": [origine], "Quel est le délai de préavis ?": [moins_bien],
    })
    llm = _LLMLangageCourant("Quel est le délai de préavis ?")
    reponse = repondre("Quel préavis ?", retriever, llm, _NLIToujoursFonde(), _settings())
    assert reponse.question_comprise is None
    assert reponse.citations[0].article == "15"


def test_rechercher_score_faible_garde_les_articles_des_deux_recherches():
    origine = _ResultatFake("loi-89-462", "Article d'origine.", article="15", score_rerank=0.5)
    reecrit = _ResultatFake("loi-89-462", "Article réécrit.", article="3", score_rerank=0.9)
    doublon = _ResultatFake("loi-89-462", "Article d'origine.", article="15", score_rerank=0.4)
    retriever = _RetrieverSelonQuestion({
        "cb de temps": [origine], "Quel est le délai de préavis ?": [reecrit, doublon],
    })
    question, resultats = rechercher(
        "cb de temps", retriever, _LLMLangageCourant("Quel est le délai de préavis ?"), _settings(), 5,
    )
    assert question == "Quel est le délai de préavis ?"
    assert [r.metadata["article"] for r in resultats] == ["3", "15"]
    assert resultats[1].score_rerank == 0.5



class _RetrieverSousQuestions(_RetrieverSelonQuestion):
    def search(self, question, k=10, k_avant_rerank=None):
        self.k_avant = getattr(self, "k_avant", []) + [k_avant_rerank]
        return super().search(question, k=k)


class _Decomposeur:
    def __init__(self, questions):
        self._questions = questions

    def generer(self, consigne, question):
        import json

        return json.dumps({"questions": self._questions})


def test_rechercher_ajoute_les_articles_des_points_de_droit_apres_ceux_de_la_question():
    origine = _ResultatFake("loi-89-462", "Article d'origine.", article="15", score_rerank=0.9)
    point = _ResultatFake("loi-89-462", "Solidarité.", article="8-1", score_rerank=0.95)
    retriever = _RetrieverSousQuestions({"mon coloc": [origine], "Solidarité ?": [point]})
    _, resultats = rechercher(
        "mon coloc", retriever, _LLMLangageCourant("x"), _settings(), 5,
        decomposeur=_Decomposeur(["Solidarité ?"]),
    )
    assert [r.metadata["article"] for r in resultats] == ["15", "8-1"]
    assert retriever.k_avant == [None, _settings().k_avant_rerank_sous_questions]



def test_rechercher_ne_decompose_pas_une_question_refusee_par_l_etage_1():
    point = _ResultatFake("loi-89-462", "Solidarité.", article="8-1", score_rerank=0.95)
    retriever = _RetrieverSousQuestions({"Solidarité ?": [point]})
    settings = _settings().model_copy(update={"reformuler_langage_courant": False})
    _, resultats = rechercher(
        "hors corpus", retriever, _LLMLangageCourant("x"), settings, 5,
        decomposeur=_Decomposeur(["Solidarité ?"]),
    )
    assert resultats == []

def test_rechercher_sans_decomposeur_ne_decompose_pas():
    retriever = _RetrieverSousQuestions({"Quel préavis ?": [_ARTICLE_15]})
    rechercher("Quel préavis ?", retriever, _LLMLangageCourant("x"), _settings(), 5)
    assert retriever.questions == ["Quel préavis ?"]

def test_repondre_score_eleve_ne_reecrit_pas():
    retriever = _RetrieverSelonQuestion({"Quel préavis ?": [_ARTICLE_15]})
    llm = _LLMLangageCourant("Quel est le délai de préavis ?")
    repondre("Quel préavis ?", retriever, llm, _NLIToujoursFonde(), _settings())
    assert retriever.questions == ["Quel préavis ?"]
    assert CONSIGNE_LANGAGE_COURANT not in llm.consignes


def test_repondre_confie_la_reecriture_au_reformulateur():
    retriever = _RetrieverSelonQuestion({"Quel est le délai de préavis ?": [_ARTICLE_15]})
    llm = _LLMLangageCourant("autre")
    reformulateur = _LLMLangageCourant("Quel est le délai de préavis ?")
    reponse = repondre(
        "cb de temps", retriever, llm, _NLIToujoursFonde(), _settings(), reformulateur=reformulateur,
    )
    assert reformulateur.consignes == [CONSIGNE_LANGAGE_COURANT]
    assert CONSIGNE_LANGAGE_COURANT not in llm.consignes
    assert reponse.question_comprise == "Quel est le délai de préavis ?"


class _ArticleChamp(_ResultatFake):
    def __init__(self, doc_id, content, article, section, champ=False, score_rerank=0.9):
        super().__init__(doc_id, content, article=article, score_rerank=score_rerank)
        self.metadata.update({"section": section})
        if champ:
            self.metadata["champ_du_texte"] = True


_1736 = _ArticleChamp(
    "code_civil",
    "Si le bail a été fait sans écrit, l'une des parties ne pourra donner congé à l'autre "
    "qu'en observant les délais fixés par l'usage des lieux.",
    "1736", "Livre III", score_rerank=None,
)
_1736.id = uuid4()


class _RetrieverChamp:
    """Recherche filtrée (exclure) et index des articles (droit commun)."""

    def __init__(self, resultats):
        self._resultats = resultats
        self.exclure_recu = None
        self._index_articles = self

    def search(self, question, k=10, exclure=None):
        self.exclure_recu = exclure
        return [r for r in self._resultats if not (exclure and exclure(r.doc_id, r.metadata))]

    def article(self, famille, numero):
        return _1736 if (famille, numero) == ("code_civil", "1736") else None


def test_repondre_selon_champ_hors_champ_redige_sans_la_loi_de_1989():
    from app.rag.pipeline import repondre_selon_champ

    question = "je loue une maison qui est ma résidence secondaire, sans bail écrit, le proprio veut que je parte"
    art2 = _ArticleChamp("loi_06_07_1989", "Article 2\nLe présent titre s'applique aux locations "
                         "qui constituent la résidence principale du preneur.", "2",
                         "Titre Ier : Des rapports", champ=True)
    art15 = _ArticleChamp("loi_06_07_1989", "Le bailleur donne congé six mois avant.", "15",
                          "Titre Ier : Des rapports")
    redacteur = _LLMSelonConsigne([json.dumps({
        "refus": False,
        "reponse": "Le congé doit respecter les délais fixés par l'usage des lieux.",
        "citations": [{"doc_id": "code_civil", "article": "1736",
                       "passage": "l'une des parties ne pourra donner congé à l'autre qu'en "
                                  "observant les délais fixés par l'usage des lieux"}],
    })], completude='{"complete": true}')
    qualifieur = _LLMFake(json.dumps({
        "role_utilisateur": "locataire", "locataire": "je", "preneur_y_vit": "non",
        "preuve_preneur": "ma résidence secondaire", "occupant": "",
    }))
    retriever = _RetrieverChamp([art15])
    reponse = repondre_selon_champ(
        question, question, [art2, art15], retriever, redacteur, _NLIToujoursFonde(),
        _settings(redacteur_branches_champ="principal"), 5, None, None, qualifieur,
    )
    assert reponse.refus is False
    assert retriever.exclure_recu is not None
    message = redacteur.messages_redaction[0]
    assert "Article 1736" in message and "Article 15" not in message
    assert "n'est pas la résidence principale" in message
    assert "(« ma résidence secondaire »)" in reponse.reponse
    assert reponse.reponse.endswith("Le congé doit respecter les délais fixés par l'usage des lieux.")


def test_repondre_selon_champ_cherche_la_sous_question_de_chaque_branche():
    from app.rag.pipeline import repondre_selon_champ

    question = "le studio que je loue pour ma fille, je n'y vis pas, le proprio peut le reprendre ?"
    art2 = _ArticleChamp("loi_06_07_1989", "Article 2\nLe présent titre s'applique aux locations "
                         "qui constituent la résidence principale du preneur.", "2",
                         "Titre Ier : Des rapports", champ=True)
    art15 = _ArticleChamp("loi_06_07_1989", "Le bailleur donne congé six mois avant.", "15",
                          "Titre Ier : Des rapports")

    class _Retriever(_RetrieverChamp):
        def __init__(self):
            super().__init__([])
            self.questions = []

        def search(self, question, k=10, exclure=None):
            self.questions.append((question, exclure))
            if question != "Le bailleur peut-il donner congé ?":
                return []
            return [r for r in [art15] if not (exclure and exclure(r.doc_id, r.metadata))]

    class _Qualifieur:
        def generer(self, consigne, message):
            if "UNE question juridique" in consigne:
                return json.dumps({"question": "Le bailleur peut-il donner congé ?"})
            return json.dumps({
                "role_utilisateur": "locataire", "locataire": "je", "preneur_y_vit": "non",
                "preuve_preneur": "je n'y vis pas", "occupant": "ma fille",
                "preuve_occupant": "ma fille", "occupant_conjoint_ou_a_charge": "inconnu",
            })

    redaction = json.dumps({
        "refus": False, "reponse": "Le bailleur donne congé six mois avant.",
        "citations": [{"doc_id": "loi_06_07_1989", "article": "15",
                       "passage": "Le bailleur donne congé six mois avant."}],
    })
    redacteur = _LLMSelonConsigne([redaction] * 6, completude='{"complete": true}')
    retriever = _Retriever()
    repondre_selon_champ(
        question, question, [art2], retriever, redacteur, _NLIToujoursFonde(),
        _settings(redacteur_branches_champ="principal"), 5, None, None, _Qualifieur(),
    )
    # Branche « dans » : la sous-question est cherchée sans filtre et ses
    # articles atteignent le rédacteur ; branche « hors » : avec le filtre.
    assert ("Le bailleur peut-il donner congé ?", None) in retriever.questions
    assert any(q == "Le bailleur peut-il donner congé ?" and e is not None
               for q, e in retriever.questions)
    # Branche « dans » rédigée sur sa sous-question ; branche « hors » sur la
    # question posée, dont les faits vont dans le sens de l'hypothèse.
    dans = [m for m in redacteur.messages_redaction if "est supposé être la résidence" in m]
    hors = [m for m in redacteur.messages_redaction if "n'est pas la résidence principale" in m]
    assert dans and all("Le bailleur peut-il donner congé ?" in m and "ma fille" not in m
                        and "Article 15" in m for m in dans)
    assert hors and all("ma fille" in m for m in hors)


def test_repondre_selon_champ_sans_article_de_champ_suit_le_chemin_habituel():
    from app.rag.pipeline import repondre_selon_champ

    assert repondre_selon_champ(
        "Quel préavis ?", "Quel préavis ?", [_ARTICLE_15], _RetrieverChamp([]),
        _LLMFake(_REPONSE_OK), _NLIToujoursFonde(), _settings(), 5, None, None, _LLMFake("{}"),
    ) is None


class _ArticleSection(_ResultatFake):
    def __init__(self, article, content, section):
        super().__init__("loi_06_07_1989", content, article=article)
        self.metadata["section"] = section


_SOLIDARITE_MOBILITE = _ArticleSection(
    "25-13", "Toute clause prévoyant une solidarité est réputée non écrite.",
    "Titre Ier ter : bail mobilité",
)
_SOLIDARITE_COMMUNE = _ArticleSection(
    "8-1", "La solidarité s'éteint six mois après le congé.", "Titre Ier : Des rapports",
)


class _RedacteurSelonArticles:
    """Cite 25-13 s'il le voit, sinon 8-1."""

    def __init__(self):
        self.messages = []

    def generer(self, consigne, question):
        # Article de régime particulier : l'affirmation passe aussi au juge.
        if '"fondees"' in consigne:
            return json.dumps({"fondees": [True]})
        self.messages.append(question)
        article = "25-13" if "Article 25-13" in question else "8-1"
        passage = {"25-13": _SOLIDARITE_MOBILITE, "8-1": _SOLIDARITE_COMMUNE}[article].content
        return json.dumps({"refus": False, "reponse": passage, "citations": [
            {"doc_id": "loi_06_07_1989", "article": article, "passage": passage},
        ]})


def test_regime_particulier_non_nomme_reponse_refaite_sur_le_regime_commun():
    retriever = _RetrieverFake([_SOLIDARITE_MOBILITE, _SOLIDARITE_COMMUNE])
    llm = _RedacteurSelonArticles()
    reponse = repondre(
        "mon coloc est parti, doit-il payer ?", retriever, llm, _NLIToujoursFonde(),
        _settings(controle_completude="non"),
    )
    assert not reponse.refus
    assert [c.article for c in reponse.citations] == ["8-1", "25-13"]
    assert "Précision : si le bail relève du « Titre Ier ter" in reponse.reponse
    assert "Article 25-13" not in llm.messages[-1]


def test_regime_particulier_nomme_reponse_gardee():
    retriever = _RetrieverFake([_SOLIDARITE_MOBILITE, _SOLIDARITE_COMMUNE])
    reponse = repondre(
        "bail mobilité : mon coloc est parti, doit-il payer ?", retriever,
        _RedacteurSelonArticles(), _NLIToujoursFonde(), _settings(controle_completude="non"),
    )
    assert [c.article for c in reponse.citations] == ["25-13"]


class _RedacteurQuiRefuseLeRegimeCommun(_RedacteurSelonArticles):
    def generer(self, consigne, question):
        if '"fondees"' not in consigne and "Article 25-13" not in question:
            return json.dumps({"refus": True, "motif": "aucun article", "reponse": "", "citations": []})
        return super().generer(consigne, question)


def test_regime_commun_refuse_reponse_particuliere_presentee_comme_hypothese():
    retriever = _RetrieverFake([_SOLIDARITE_MOBILITE, _SOLIDARITE_COMMUNE])
    reponse = repondre(
        "mon coloc est parti, doit-il payer ?", retriever, _RedacteurQuiRefuseLeRegimeCommun(),
        _NLIToujoursFonde(), _settings(controle_completude="non"),
    )
    assert reponse.reponse.startswith("Si le bail relève du « Titre Ier ter : bail mobilité »")
    assert [c.article for c in reponse.citations] == ["25-13"]



class _JugeQuiRejetteLeRegimeParticulier(_RedacteurSelonArticles):
    """Le juge (appelé pour l'article de régime particulier seul) rejette."""

    def generer(self, consigne, question):
        if '"fondees"' in consigne:
            return json.dumps({"fondees": [False]})
        return super().generer(consigne, question)


def test_regime_particulier_refuse_reponse_refaite_sur_le_regime_commun():
    # m15 : la rédaction sur l'art. 41-16 seul, refusée, laissait l'art. 22 inemployé.
    retriever = _RetrieverFake([_SOLIDARITE_MOBILITE, _SOLIDARITE_COMMUNE])
    llm = _JugeQuiRejetteLeRegimeParticulier()
    reponse = repondre(
        "mon coloc est parti, doit-il payer ?", retriever, llm, _NLIToujoursFonde(),
        _settings(controle_completude="non"),
    )
    assert not reponse.refus
    assert [c.article for c in reponse.citations] == ["8-1", "25-13"]
    assert "Précision : si le bail relève du « Titre Ier ter" in reponse.reponse


class _ToutRefuse(_JugeQuiRejetteLeRegimeParticulier):
    def generer(self, consigne, question):
        if '"fondees"' not in consigne and "Article 25-13" not in question:
            return json.dumps({"refus": True, "motif": "aucun article", "reponse": "", "citations": []})
        return super().generer(consigne, question)


def test_regime_particulier_refuse_et_commun_refuse_reste_un_refus():
    retriever = _RetrieverFake([_SOLIDARITE_MOBILITE, _SOLIDARITE_COMMUNE])
    reponse = repondre(
        "mon coloc est parti, doit-il payer ?", retriever, _ToutRefuse(), _NLIToujoursFonde(),
        _settings(controle_completude="non"),
    )
    assert reponse.refus


def test_repondre_cherche_les_points_de_droit_sur_le_chemin_habituel():
    point = _ResultatFake("loi-89-462", "Autre.", article="8-1", score_rerank=0.9)
    retriever = _RetrieverSousQuestions({"Quel préavis ?": [_ARTICLE_15], "Solidarité ?": [point]})
    repondre(
        "Quel préavis ?", retriever, _LLMFake(_REPONSE_OK), _NLIToujoursFonde(), _settings(),
        redacteur_champ=_Decomposeur(["Solidarité ?"]),
    )
    assert retriever.questions == ["Quel préavis ?", "Solidarité ?"]


class _NLIJamaisFonde:
    def evaluer(self, premisses: list[str], hypothese: str) -> list[ScoreNLI]:
        return [ScoreNLI(implication=0.0, contradiction=0.0) for _ in premisses]


class _RedacteurTexte:
    """Rédige `texte` sur l'art. 8-1 ; comme juge, rejette toute affirmation
    contenant « jamais »."""

    def __init__(self, texte, refuse=False):
        self.texte, self.refuse, self.redactions = texte, refuse, 0

    def generer(self, consigne, question):
        if '"fondees"' in consigne:
            return json.dumps({"fondees": ["jamais" not in question.split("Affirmations")[-1]]})
        self.redactions += 1
        if self.refuse:
            return json.dumps({"refus": True, "motif": "aucun article", "reponse": "", "citations": []})
        return json.dumps({"refus": False, "reponse": self.texte, "citations": [
            {"doc_id": "loi_06_07_1989", "article": "8-1", "passage": _SOLIDARITE_COMMUNE.content},
        ]})


def test_redaction_rejetee_seconde_redaction_par_un_autre_modele():
    redacteur = _RedacteurTexte("La solidarité ne s'éteint jamais.")
    secours = _RedacteurTexte("La solidarité s'éteint six mois après le congé.")
    reponse = repondre(
        "Mon coloc est parti, reste-t-il solidaire ?", _RetrieverFake([_SOLIDARITE_COMMUNE]),
        redacteur, _NLIJamaisFonde(), _settings(controle_completude="non"), redacteur_roles=secours,
    )
    assert not reponse.refus and "six mois" in reponse.reponse
    assert secours.redactions == 1


def test_seconde_redaction_rejetee_aussi_reste_un_refus():
    secours = _RedacteurTexte("Elle ne cesse jamais.")
    reponse = repondre(
        "Mon coloc est parti, reste-t-il solidaire ?", _RetrieverFake([_SOLIDARITE_COMMUNE]),
        _RedacteurTexte("La solidarité ne s'éteint jamais."), _NLIJamaisFonde(),
        _settings(controle_completude="non"), redacteur_roles=secours,
    )
    assert reponse.refus and secours.redactions == 1


def test_refus_du_redacteur_lui_meme_seconde_redaction():
    # m13 : le 20b refuse (« pas d'article pertinent ») avec l'article fourni ;
    # qwen rédige, soumis aux mêmes garde-fous.
    secours = _RedacteurTexte("La solidarité s'éteint six mois après le congé.")
    reponse = repondre(
        "Mon coloc est parti, reste-t-il solidaire ?", _RetrieverFake([_SOLIDARITE_COMMUNE]),
        _RedacteurTexte("", refuse=True), _NLIJamaisFonde(),
        _settings(controle_completude="non"), redacteur_roles=secours,
    )
    assert not reponse.refus and secours.redactions == 1


def test_refus_du_redacteur_seconde_redaction_desactivable():
    secours = _RedacteurTexte("La solidarité s'éteint six mois après le congé.")
    reponse = repondre(
        "Mon coloc est parti, reste-t-il solidaire ?", _RetrieverFake([_SOLIDARITE_COMMUNE]),
        _RedacteurTexte("", refuse=True), _NLIJamaisFonde(),
        _settings(controle_completude="non", seconde_redaction_sur_refus_redacteur=False),
        redacteur_roles=secours,
    )
    assert reponse.refus and secours.redactions == 0


def test_refus_de_citation_pas_de_seconde_redaction():
    # Citation introuvable : refus des garde-fous, non mesuré pour la seconde rédaction.
    class _CitationInventee(_RedacteurTexte):
        def generer(self, consigne, question):
            self.redactions += 1
            return json.dumps({"refus": False, "reponse": "Six mois.", "citations": [
                {"doc_id": "loi_06_07_1989", "article": "8-1", "passage": "texte absent de l'article"},
            ]})

    secours = _RedacteurTexte("La solidarité s'éteint six mois après le congé.")
    reponse = repondre(
        "Mon coloc est parti, reste-t-il solidaire ?", _RetrieverFake([_SOLIDARITE_COMMUNE]),
        _CitationInventee(""), _NLIJamaisFonde(),
        _settings(controle_completude="non"), redacteur_roles=secours,
    )
    assert reponse.refus and secours.redactions == 0


def test_seconde_redaction_desactivable():
    secours = _RedacteurTexte("La solidarité s'éteint six mois après le congé.")
    repondre(
        "Mon coloc est parti, reste-t-il solidaire ?", _RetrieverFake([_SOLIDARITE_COMMUNE]),
        _RedacteurTexte("La solidarité ne s'éteint jamais."), _NLIJamaisFonde(),
        _settings(controle_completude="non", seconde_redaction_sur_refus=False), redacteur_roles=secours,
    )
    assert secours.redactions == 0


class _JugeConclusion:
    """Second juge factice : renvoie toujours le même verdict JSON."""

    def __init__(self, verdict: dict):
        self.verdict = verdict
        self.appels = 0

    def generer(self, consigne: str, question: str) -> str:
        self.appels += 1
        return json.dumps(self.verdict)


_ARTICLE_1404 = _ResultatFake(
    "code_impot",
    "Lorsque une cotisation a été établie au nom d'une personne autre que le redevable légal, "
    "le dégrèvement de cette cotisation est prononcé. Le redevable légal est imposé au titre de la même année.",
    article="1404",
)


def _acceptee(texte: str) -> ReponseGeneree:
    return ReponseGeneree(
        refus=False,
        reponse=texte,
        citations=[Citation(doc_id="code_impot", article="1404", passage="le dégrèvement de cette cotisation est prononcé")],
    )


def test_second_juge_conclusion_contraire_fait_refuser():
    juge = _JugeConclusion({
        "phrase": "Le redevable légal est imposé au titre de la même année",
        "reponse_article": "Non : le nouveau propriétaire est imposé",
        "conclusion_juste": False, "deduction": "",
    })
    reponse = relire_conclusion(
        "Puis-je être remboursé ?", _acceptee("Oui, vous pouvez être remboursé."), [_ARTICLE_1404],
        _settings(second_juge_conclusion=True), juge,
    )
    assert reponse.refus is True and "second juge" in reponse.motif


def test_second_juge_sans_preuve_retrouvee_ignore():
    # Phrase « recopiée » absente de l'article : avis ignoré.
    juge = _JugeConclusion({"phrase": "Le nouveau propriétaire n'a droit à rien", "conclusion_juste": False})
    texte = "Oui, vous pouvez être remboursé."
    reponse = relire_conclusion(
        "Puis-je être remboursé ?", _acceptee(texte), [_ARTICLE_1404], _settings(second_juge_conclusion=True), juge
    )
    assert reponse.refus is False and reponse.reponse == texte


def test_second_juge_deduction_retiree():
    juge = _JugeConclusion({
        "phrase": "le dégrèvement de cette cotisation est prononcé", "conclusion_juste": True,
        "deduction": "Vous ne paierez donc jamais cette taxe.",
    })
    texte = "Oui, le dégrèvement est prononcé. Vous ne paierez donc jamais cette taxe."
    reponse = relire_conclusion(
        "Le dégrèvement est-il prononcé ?", _acceptee(texte), [_ARTICLE_1404], _settings(second_juge_conclusion=True), juge
    )
    assert reponse.refus is False and reponse.reponse == "Oui, le dégrèvement est prononcé."


class _JugeSuite:
    """Second juge factice : verdicts successifs, un par appel."""

    def __init__(self, *verdicts: dict):
        self.verdicts = list(verdicts)
        self.appels = 0

    def generer(self, consigne: str, question: str) -> str:
        self.appels += 1
        return json.dumps(self.verdicts.pop(0))


_CONTRAIRE_1404 = {
    "phrase": "Le redevable légal est imposé au titre de la même année",
    "reponse_article": "Non : le redevable légal est imposé",
    "conclusion_juste": False, "deduction": "",
}
_JUSTE_1404 = {"phrase": "Le redevable légal est imposé au titre de la même année", "conclusion_juste": True}


def _corrigee(texte: str) -> ReponseGeneree:
    return ReponseGeneree(
        refus=False, reponse=texte,
        citations=[Citation(doc_id="code_impot", article="1404", passage="Le redevable légal est imposé")],
    )


def test_conclusion_contraire_corrigee_puis_relue():
    # z032, z047, z056, z060 : le juge donne la règle et sa phrase ; la
    # rédaction refaite avec elles est gardée si le juge l'accepte.
    juge = _JugeSuite(_CONTRAIRE_1404, _JUSTE_1404)
    consignes = []

    def corriger(consigne: str) -> ReponseGeneree:
        consignes.append(consigne)
        return _corrigee("Non, le redevable légal est imposé.")

    reponse = relire_conclusion(
        "Puis-je être remboursé ?", _acceptee("Oui, vous pouvez être remboursé."), [_ARTICLE_1404],
        _settings(second_juge_conclusion=True), juge, corriger,
    )
    assert reponse.refus is False and reponse.reponse == "Non, le redevable légal est imposé."
    assert "Le redevable légal est imposé au titre de la même année" in consignes[0]
    assert juge.appels == 2


def test_correction_rejetee_par_le_juge_ou_refusee_fait_refuser():
    juge = _JugeSuite(_CONTRAIRE_1404, _CONTRAIRE_1404)
    reponse = relire_conclusion(
        "Puis-je être remboursé ?", _acceptee("Oui, vous pouvez être remboursé."), [_ARTICLE_1404],
        _settings(second_juge_conclusion=True), juge, lambda c: _corrigee("Oui, toujours."),
    )
    assert reponse.refus is True and "second juge" in reponse.motif
    juge = _JugeSuite(_CONTRAIRE_1404)
    reponse = relire_conclusion(
        "Puis-je être remboursé ?", _acceptee("Oui, vous pouvez être remboursé."), [_ARTICLE_1404],
        _settings(second_juge_conclusion=True), juge,
        lambda c: ReponseGeneree(refus=True, motif="rien"),
    )
    assert reponse.refus is True and "second juge" in reponse.motif


def test_pas_de_correction_pour_une_deduction_ni_si_coupee():
    appels = []
    juge = _JugeSuite({
        "phrase": "le dégrèvement de cette cotisation est prononcé", "conclusion_juste": True,
        "deduction": "Vous ne paierez donc jamais cette taxe.",
    })
    relire_conclusion(
        "Q ?", _acceptee("Oui, le dégrèvement est prononcé. Vous ne paierez donc jamais cette taxe."),
        [_ARTICLE_1404], _settings(second_juge_conclusion=True), juge, lambda c: appels.append(c),
    )
    juge = _JugeSuite(_CONTRAIRE_1404)
    reponse = relire_conclusion(
        "Q ?", _acceptee("Oui, vous pouvez être remboursé."), [_ARTICLE_1404],
        _settings(second_juge_conclusion=True, correction_conclusion=False), juge, lambda c: appels.append(c),
    )
    assert appels == [] and reponse.refus is True


def test_second_juge_coupe_ou_absent_ne_relit_pas():
    juge = _JugeConclusion({"phrase": "le dégrèvement de cette cotisation est prononcé", "conclusion_juste": False})
    texte = "Oui, vous pouvez être remboursé."
    assert relire_conclusion("Q ?", _acceptee(texte), [_ARTICLE_1404], _settings(), juge).reponse == texte
    assert relire_conclusion("Q ?", _acceptee(texte), [_ARTICLE_1404], _settings(second_juge_conclusion=True), None).reponse == texte
    assert juge.appels == 0


def test_repondre_passe_la_reponse_au_second_juge_et_pas_au_redacteur_des_roles():
    # Second juge dédié (Kimi) : qwen, rédacteur des rôles, n'est plus appelé à relire.
    juge = _JugeConclusion({
        "phrase": "Le redevable légal est imposé au titre de la même année",
        "conclusion_juste": False, "deduction": "",
    })
    secours = _RedacteurTexte("inutilisé")
    reponse = repondre(
        "Puis-je être remboursé ?", _RetrieverFake([_ARTICLE_1404]),
        _LLMFake(_redaction("1404", "le dégrèvement de cette cotisation est prononcé", "Oui, vous serez remboursé.")),
        _NLIToujoursFonde(), _settings(controle_completude="non", second_juge_conclusion=True, correction_conclusion=False),
        redacteur_roles=secours, second_juge=juge,
    )
    assert juge.appels == 1 and reponse.refus
    assert secours.redactions == 0


class _RedacteurQuiRefuseDabord:
    """Refuse, sauf quand la consigne de réponse conditionnelle est jointe."""

    def __init__(self):
        self.messages = []

    def generer(self, consigne, question):
        self.messages.append(question)
        if "Une première lecture a refusé" in question:
            return _REPONSE_OK
        return json.dumps({"refus": True, "motif": "absence de données", "reponse": "", "citations": []})


def test_refus_du_redacteur_suivi_d_une_reponse_conditionnelle():
    # c03 (2026-12-09) : refus pour un fait absent de la question ; la seconde
    # rédaction donne la règle avec ses conditions et repasse les garde-fous.
    # Désactivée par défaut depuis le 2026-12-12 (0 juste sur 3 acceptées).
    llm = _RedacteurQuiRefuseDabord()
    reponse = repondre(
        "Quel préavis ?", _RetrieverFake([_ARTICLE_15]), llm, _NLIToujoursFonde(),
        _settings(controle_completude="non", reponse_conditionnelle_sur_refus=True),
    )
    assert not reponse.refus
    assert len(llm.messages) == 2


def test_reponse_conditionnelle_desactivee_par_defaut():
    llm = _RedacteurQuiRefuseDabord()
    reponse = repondre(
        "Quel préavis ?", _RetrieverFake([_ARTICLE_15]), llm, _NLIToujoursFonde(),
        _settings(controle_completude="non"),
    )
    assert reponse.refus and len(llm.messages) == 1


def test_reecriture_qui_perd_un_nombre():
    from app.rag.pipeline import perd_un_nombre

    assert perd_un_nombre("commerce vendu 480 000 € ?", "Comment est imposée la vente d'un commerce ?")
    assert not perd_un_nombre("commerce vendu 480 000 € ?", "vente d'un commerce à 480000 euros")
    assert not perd_un_nombre("préavis de 3 mois ?", "Le préavis est-il de 3 mois ?")
    assert not perd_un_nombre("mon proprio veut me virer", "Le bailleur peut-il donner congé ?")


def test_nombre_ecrit_en_lettres_n_est_pas_perdu():
    from app.rag.pipeline import perd_un_nombre

    assert not perd_un_nombre("un bail de 9 mois", "le bail de neuf mois")
    assert perd_un_nombre("parti il y a 2 mois, on est 3", "le colocataire sortant")



def test_correction_qui_omet_l_autorite_de_l_article_est_refaite():
    # z032 : la correction rendait « le juge peut autoriser l'administrateur à
    # céder » par « l'administrateur peut céder ». Terme décisif de la règle
    # et de la phrase absent → une seule rédaction de plus qui le nomme.
    from app.rag.generator import DefautConclusion, termes_omis

    defaut = DefautConclusion(motif="m", regle="Oui, avec l'autorisation du juge.",
                              phrase="le juge peut autoriser la cession")
    assert termes_omis(defaut, _corrigee("Oui, l'administrateur peut céder.")) == ["autoris", "juge"]
    assert termes_omis(defaut, _corrigee("Oui, si le juge l'autorise.")) == []
    assert termes_omis(defaut, ReponseGeneree(refus=True, motif="x")) == []


def test_relire_conclusion_refait_la_correction_sans_le_terme_decisif(monkeypatch):
    from app.rag import pipeline as p
    from app.rag.generator import DefautConclusion

    defaut = DefautConclusion(motif="m", regle="Oui, avec l'autorisation du juge.",
                              phrase="le juge peut autoriser la cession")
    verdicts = [defaut, None]
    monkeypatch.setattr(p, "verifier_conclusion", lambda *a: verdicts.pop(0))
    consignes = []
    textes = ["Oui, l'administrateur peut céder.", "Oui, si le juge l'autorise."]

    def corriger(consigne: str) -> ReponseGeneree:
        consignes.append(consigne)
        return _corrigee(textes.pop(0))

    reponse = p.relire_conclusion(
        "Q ?", _acceptee("Non."), [_ARTICLE_1404], _settings(second_juge_conclusion=True),
        object(), corriger,
    )
    assert reponse.refus is False and reponse.reponse == "Oui, si le juge l'autorise."
    assert len(consignes) == 2 and "juge" in consignes[1]
    # Toujours omis après la seconde rédaction : refus, sans relire.
    verdicts[:] = [defaut]
    reponse = p.relire_conclusion(
        "Q ?", _acceptee("Non."), [_ARTICLE_1404], _settings(second_juge_conclusion=True),
        object(), lambda c: _corrigee("Oui, l'administrateur peut céder."),
    )
    assert reponse.refus is True


def test_correction_qui_commence_par_mais_est_refaite():
    from app.rag.generator import DefautConclusion, termes_omis

    defaut = DefautConclusion(motif="m", regle="Oui, avec l'autorisation du juge.",
                              phrase="le juge peut autoriser la cession")
    omis = termes_omis(defaut, _corrigee("Mais la cession demande l'autorisation du juge."))
    assert len(omis) == 1 and "mais" in omis[0]
    assert termes_omis(defaut, _corrigee("Oui, mais seulement si le juge l'autorise.")) == []


def test_controle_de_completude_garde_la_consigne_de_correction(monkeypatch):
    # z032 (2026-12-16) : la seconde rédaction de complétude, par le 20b et
    # sans la consigne du second juge, redonnait la réponse fausse d'origine.
    from app.rag import pipeline as p

    appels = []
    monkeypatch.setattr(p, "role_double", lambda texte: None)
    monkeypatch.setattr(p, "roles_a_verifier", lambda *a: False)
    monkeypatch.setattr(p, "_completude_a_controler", lambda *a: True)
    monkeypatch.setattr(p, "verifier_completude", lambda *a: "règle omise")
    monkeypatch.setattr(p, "situation_hors_regime", lambda *a: None)

    def rediger(question, resultats, llm, *a, **kw):
        appels.append((llm, kw.get("complement")))
        return _corrigee("Oui, si le juge l'autorise.")

    monkeypatch.setattr(p, "_rediger_et_verifier", rediger)
    llm, qwen = object(), object()
    p._controler("Q ?", _corrigee("Oui."), [_ARTICLE_1404], llm, None, _settings(), None, qwen, "CONSIGNE")
    assert appels == [(qwen, "CONSIGNE")]
    appels.clear()
    p._controler("Q ?", _corrigee("Oui."), [_ARTICLE_1404], llm, None, _settings(), None, qwen)
    assert appels == [(llm, None)]


def _precision_fonds_ou_murs():
    from app.rag.generator import OptionPrecision, Precision
    from app.rag.precision import AIGUILLAGES

    aiguillage = AIGUILLAGES[0]
    return Precision(question=aiguillage.question, options=[
        OptionPrecision(libelle=libelle, question=f"Plus-value d'un commerce ? Précision : {fait}.")
        for libelle, fait in aiguillage.options
    ])


def test_repondre_reponse_tapee_a_une_precision_sans_reecriture_de_suivi():
    # Test réel du 2026-12-18 : « fond de cmmerce » réécrit par suivi.py
    # perdait la plus-value. La question du choix est cherchée telle quelle.
    attente = _precision_fonds_ou_murs()
    retriever = _RetrieverFake([_ARTICLE_15])
    historique = [Echange(question="Plus-value d'un commerce ?", reponse="")]
    reponse = repondre(
        "fond de cmmerce", retriever, _LLMSuivi("question réécrite à tort"), _NLIToujoursFonde(),
        _settings(), historique=historique, precision_en_attente=attente,
    )
    assert retriever.question_recue == attente.options[0].question
    assert reponse.question_comprise == attente.options[0].question


def test_repondre_reponse_ambigue_redemande_la_precision_sans_recherche():
    attente = _precision_fonds_ou_murs()
    retriever = _RetrieverFake([_ARTICLE_15])
    reponse = repondre(
        "je ne sais pas", retriever, _LLMFake(_REPONSE_OK), _NLIToujoursFonde(), _settings(),
        precision_en_attente=attente,
    )
    assert reponse.refus and reponse.precision == attente
    assert retriever.question_recue is None


def test_repondre_precision_tranchee_secours_sur_les_seuls_articles_du_regime():
    # Test réel du 2026-12-18 : choix « fonds de commerce », 12 articles dont
    # du bruit (248 E, loi Hoguet). 1re rédaction sur tous les articles ;
    # refusée, rédaction de secours sur les seuls articles du régime.
    attente = _precision_fonds_ou_murs()
    pro = _ResultatFake("code_impot", "Les plus-values sont exonérées.", article="238 quindecies")
    pro.metadata["section"] = "Exonération des plus-values réalisées lors de la cession d'une entreprise"
    bruit = _ResultatFake("loi_hoguet", "La carte professionnelle est délivrée.", article="7")
    recus = []

    class _LLMEspion:
        def generer(self, consigne, question):
            recus.append(question)
            return json.dumps({"refus": True, "motif": "information insuffisante", "citations": []})

    repondre(
        attente.options[0].question, _RetrieverFake([bruit, pro]), _LLMEspion(), _NLIToujoursFonde(),
        _settings(reformuler_langage_courant=False, decomposer_questions=False),
    )
    redactions = [q for q in recus if "exonérées" in q]
    assert "carte professionnelle" in redactions[0]
    secours = [q for q in redactions if "carte professionnelle" not in q]
    # Secours : rédaction ordinaire puis « règle et conditions ».
    assert len(secours) >= 2


def test_repondre_precision_tranchee_reponse_acceptee_sans_secours():
    attente = _precision_fonds_ou_murs()
    retriever = _RetrieverFake([_ARTICLE_15])
    recus = []

    class _LLMEspion:
        def generer(self, consigne, question):
            recus.append(question)
            return _REPONSE_OK

    reponse = repondre(
        attente.options[0].question, retriever, _LLMEspion(), _NLIToujoursFonde(),
        _settings(reformuler_langage_courant=False, decomposer_questions=False),
    )
    assert reponse.refus is False


class _JugeContraireUneFois:
    """Second juge factice : conclusion contraire au 1er appel, juste ensuite."""

    def __init__(self):
        self.appels = 0

    def generer(self, consigne: str, question: str) -> str:
        self.appels += 1
        return json.dumps({
            "phrase": "Les plus-values sont exonérées", "conclusion_juste": self.appels > 1, "deduction": "",
        })


def test_repondre_precision_tranchee_secours_apres_refus_du_second_juge():
    # Passage réel du 2026-12-18 : 1re rédaction acceptée puis rejetée par
    # Kimi (150 U appliqué au fonds) ; le secours sur le régime doit suivre.
    attente = _precision_fonds_ou_murs()
    pro = _ResultatFake("code_impot", "Les plus-values sont exonérées.", article="238 quindecies")
    pro.metadata["section"] = "Exonération des plus-values réalisées lors de la cession d'une entreprise"
    bruit = _ResultatFake("loi_hoguet", "La carte professionnelle est délivrée.", article="7")
    redaction = json.dumps({"refus": False, "reponse": "Les plus-values sont exonérées.", "citations": [
        {"doc_id": "code_impot", "article": "238 quindecies", "passage": "Les plus-values sont exonérées."}]})
    juge = _JugeContraireUneFois()
    reponse = repondre(
        attente.options[0].question, _RetrieverFake([bruit, pro]), _LLMFake(redaction), _NLIToujoursFonde(),
        _settings(reformuler_langage_courant=False, decomposer_questions=False, controle_completude="non",
                  second_juge_conclusion=True, correction_conclusion=False),
        second_juge=juge,
    )
    assert juge.appels == 2
    assert reponse.refus is False


def test_suite_de_meme_situation_redige_d_abord_sur_le_regime_choisi():
    from app.rag.generator import CONTEXTE_CONVERSATION

    marque = (
        "Précision : il s'agit de la vente du fonds de commerce, dans le cadre "
        "d'une activité professionnelle."
    )
    fonds = _ResultatFake(
        "code_impot", "Les plus-values sont exonérées si le prix est inférieur à 500 000 €.",
        article="238 quindecies",
    )
    fonds.metadata["section"] = (
        "Exonération des plus-values réalisées lors de la cession d'une entreprise individuelle"
    )
    murs = _ResultatFake("code_impot", "La taxe est due au taux de 2 %.", article="1609 nonies G")
    murs.metadata["section"] = "Taxe sur les plus-values de cession d'immeubles"
    recus = []

    class _LLM:
        def generer(self, consigne, question):
            recus.append(question)
            return _REPONSE_OK

    jeton = CONTEXTE_CONVERSATION.set("Exonération totale sous 500 000 €.")
    try:
        from app.rag.pipeline import _repondre_question

        _repondre_question(
            f"Calcul de la plus-value du fonds ? {marque}", _RetrieverFake([fonds, murs]), _LLM(),
            _NLIToujoursFonde(), _settings(), 5, None,
        )
    finally:
        CONTEXTE_CONVERSATION.reset(jeton)
    assert "238 quindecies" in recus[0] and "1609 nonies G" not in recus[0]
    # Première rédaction déjà « règle et conditions ».
    from app.rag.generator import CONSIGNE_REPONSE_CONDITIONNELLE

    assert CONSIGNE_REPONSE_CONDITIONNELLE in recus[0]
