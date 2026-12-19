"""Chaîne d'ingestion : d'un texte de loi aux morceaux prêts à rechercher.

Les briques précédentes traitent chacune une étape isolée (découpage, contexte,
embeddings, rangement). Ce module les met bout à bout : un texte de loi entre,
des morceaux indexés sortent.

Étapes enchaînées (cf. CLAUDE.md, section Flux) :
  1. découper le texte en articles            (chunking.py)
  2. situer chaque article dans la loi         (contextualizer.py, facultatif)
  3. transformer chaque article en vecteur,
     plus un par fenêtre d'un article long     (embeddings.py, fenetres.py)
  4. ranger les morceaux dans la base           (vector_store.py)

L'étape 2 est facultative : elle demande un appel de modèle de langage par
article. Sans elle, le texte brut de l'article est indexé tel quel.

La recherche par mots-clés (BM25) n'est pas construite ici : son index se bâtit
d'un bloc à partir de tous les morceaux d'un coup (bm25_index.py). documents_bm25
en fournit la matière à partir des morceaux préparés ; construire_index_bm25
la fournit à partir de ce qui est déjà rangé en base (utile au démarrage de
l'application, où l'on ne repart pas des textes bruts).

Le second axe du fichier est la requête (cf. CLAUDE.md, section Flux) :
repondre enchaîne la recherche hybride, la génération de la réponse citée, et
les deux garde-fous (vérification des citations puis de la fidélité).

Contenu du fichier :
- RapportIngestion : bilan chiffré d'une ingestion (combien d'articles, dont
  combien d'abrogés).
- TEXTES_NON_CONSOLIDES, fichiers_du_corpus : textes de data/clean/ indexés,
  liste commune à l'ingestion réelle et à l'évaluation.
- lire_source : texte et articles d'un fichier du corpus, réponse de l'API
  Légifrance (.json, legifrance.py) ou texte extrait d'un PDF (.txt).
- identifiant_chunk : identifiant stable d'un article — même loi et même numéro
  donnent toujours le même identifiant, d'une ingestion à l'autre.
- preparer_morceaux : étapes 1 à 3, sans toucher à la base.
- ingerer_document : les quatre étapes, rangement en base compris.
- documents_bm25 : convertit des morceaux préparés en entrées pour l'index BM25,
  avec les questions de chaque article (questions_articles.py).
- construire_index_bm25 : reconstruit l'index BM25 à partir de la base.
- construire_retriever : assemble la recherche hybride à partir de ses
  composants et du réglage du garde-fou étage 1.
- repondre : orchestration complète d'une requête (recherche + génération +
  garde-fous), tracée dans Langfuse quand configuré (observability/tracing.py).
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol
from uuid import UUID, uuid5

from pydantic import BaseModel

from app.config import Settings
from app.observability.tracing import trace
from app.rag.bm25_index import BM25Document, BM25Index
from app.rag.champ import (
    CADRE_DANS,
    CADRE_FIN_DU_BAIL,
    CADRE_HORS,
    ajouter_champs,
    article_de_champ,
    articles_de_branche,
    assembler_branches,
    decision_de_champ,
    droit_commun_fin_du_bail,
    hors_du_champ,
    note_de_champ,
    qualifier_situation,
    sous_question,
)
from app.rag.chunking import RawChunk, decouper_en_articles
from app.rag.contextualizer import ContextGenerator, contextualiser_chunks
from app.rag.decomposition import ajouter_sous_questions, decomposer
from app.rag.fenetres import fenetres_article
from app.rag.generator import (
    CONSIGNE_REPONSE_CONDITIONNELLE,
    CONSIGNE_TERMES_OMIS,
    CONTEXTE_CONVERSATION,
    Precision,
    ReponseGeneree,
    ajouter_precision,
    appliquer_defaut_conclusion,
    articles_regime_commun,
    completude_a_verifier,
    conclusion_inversee,
    consigne_correction,
    corriger_citations,
    generer_reponse,
    joindre_omission,
    rappeler_champ,
    rappeler_regime_particulier,
    refus_de_citation,
    regime_particulier_non_nomme,
    role_double,
    roles_a_verifier,
    situation_hors_regime,
    termes_omis,
    verifier_citations,
    verifier_completude,
    verifier_conclusion,
    verifier_fidelite,
    verifier_roles,
)
from app.rag.langage_courant import reformuler_en_termes_juridiques
from app.rag.legifrance import articles_legifrance
from app.rag.montants import normaliser_montants
from app.rag.nli import ScoreNLI
from app.rag.precision import (
    MOTIF_PRECISION,
    articles_du_regime_choisi,
    demander_precision,
    garder_precision,
    repondre_a_precision,
    reporter_precision,
    reserver_ou_demander,
)
from app.rag.questions_articles import charger_questions
from app.rag.retriever import HybridRetriever
from app.rag.suivi import Echange, reformuler_question
from app.rag.vector_store import Chunk, MorceauStocke

# Espace de noms fixe pour dériver l'identifiant d'un article de façon
# déterministe. Conséquence : réingérer la même loi réécrit les mêmes morceaux
# (upsert) au lieu d'en créer des doublons.
NS_CHUNK = UUID("00000000-0000-0000-0000-000000000001")

# Lois modificatives en version Journal officiel, non indexées. Leurs articles
# ne sont pas du droit autonome mais des consignes de modification d'autres
# textes (« Après l'article 24-1 de la loi n° 89-462, il est inséré… »), figées
# à la date de publication. Leur effet se lit dans les versions consolidées des
# textes modifiés, déjà présentes dans le corpus. Les indexer fait citer du droit
# périmé : la garantie universelle des loyers d'ALUR passait devant l'article 24
# de la loi de 1989 pour une question sur les impayés. Mesuré sur le golden sans
# ALUR : MRR 0,686 → 0,706, hit@3 81 % → 87 %.
TEXTES_NON_CONSOLIDES = {"loi_ALUR.txt"}


def fichiers_du_corpus(dossier: Path) -> list[str]:
    """Noms des textes de dossier indexés en production : tous les .txt sauf
    TEXTES_NON_CONSOLIDES. L'évaluation lit la même liste, pour mesurer le
    système réellement interrogé et non un sous-ensemble plus facile.

    Un texte téléchargé depuis l'API Légifrance (<doc_id>.json) remplace le
    texte extrait du PDF de même nom (<doc_id>.txt)."""
    textes = {p.stem: p.name for p in dossier.glob("*.txt") if p.name not in TEXTES_NON_CONSOLIDES}
    textes.update({p.stem: p.name for p in dossier.glob("*.json")})
    return sorted(textes.values())


def lire_source(chemin: Path) -> tuple[str, list[RawChunk]]:
    """Texte entier et articles d'un fichier du corpus, doc_id = nom du
    fichier sans extension. Le texte entier ne sert qu'à la contextualisation
    (contextualizer.py) : pour une réponse de l'API, il est recomposé à partir
    des articles."""
    doc_id = chemin.stem
    if chemin.suffix == ".json":
        articles = articles_legifrance(json.loads(chemin.read_text(encoding="utf-8")), doc_id)
        return "\n\n".join(a.content for a in articles), articles
    texte = chemin.read_text(encoding="utf-8")
    return texte, decouper_en_articles(texte, doc_id)


class _Embeddings(Protocol):
    """Partie du fournisseur d'embeddings utilisée ici : la vectorisation de
    plusieurs textes à ranger."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class _VectorStore(Protocol):
    """Partie de la base vectorielle utilisée ici : remplacer les morceaux d'un
    document, puis insérer les nouveaux."""

    def upsert(self, chunks: list[Chunk]) -> None: ...

    def delete_by_doc(self, doc_id: str) -> None: ...


class _VectorStoreLecture(Protocol):
    """Partie de la base vectorielle utilisée pour reconstruire l'index BM25 :
    la lecture de tous les morceaux rangés, sans leur vecteur."""

    def tous(self) -> list[MorceauStocke]: ...


class _LLM(Protocol):
    """Partie d'un fournisseur de modèle de langage utilisée ici : générer une
    réponse brute, et jouer le juge de repli du garde-fou étage 2."""

    def generer(self, consigne: str, question: str) -> str: ...


class _NLI(Protocol):
    """Partie d'un fournisseur NLI utilisée ici : les scores d'implication et
    de contradiction d'extraits de texte source face à une affirmation."""

    def evaluer(self, premisses: list[str], hypothese: str) -> list[ScoreNLI]: ...


class RapportIngestion(BaseModel):
    """Bilan d'une ingestion, pour vérifier d'un coup d'œil qu'une loi est
    entrée correctement."""

    doc_id: str
    articles_indexes: int
    articles_abroges: int
    contextualise: bool


def identifiant_chunk(doc_id: str, article: str) -> UUID:
    """Identifiant stable d'un article, dérivé de sa loi et de son numéro.

    Deux ingestions du même texte produisent les mêmes identifiants : la seconde
    remplace la première au lieu d'ajouter des doublons. Les deux recherches
    (sens et mots-clés) partagent ainsi le même identifiant pour un article
    donné, ce dont la fusion RRF a besoin.
    """
    return uuid5(NS_CHUNK, f"{doc_id}:{article}")


def preparer_morceaux(
    texte: str,
    doc_id: str,
    *,
    embeddings: _Embeddings,
    contextualizer: ContextGenerator | None = None,
    articles: list[RawChunk] | None = None,
) -> list[Chunk]:
    """Découpe, situe (facultatif) puis vectorise un texte de loi.

    Renvoie les morceaux prêts à ranger, sans toucher à la base. Utile quand on
    veut garder les morceaux en mémoire (évaluation, démo) plutôt que les
    envoyer dans PostgreSQL.

    doc_id nomme la loi (en général le nom du fichier sans extension) ; il relie
    entre eux tous les morceaux d'un même texte.

    articles, s'il est fourni (texte déjà structuré, cf. lire_source), remplace
    le découpage du texte.

    Lève une erreur si le texte ne contient aucun article exploitable.
    """
    if articles is None:
        articles = decouper_en_articles(texte, doc_id)
    if not articles:
        raise ValueError(
            f"Aucun article trouvé dans le texte de « {doc_id} » : rien à indexer."
        )

    if contextualizer is not None:
        articles = contextualiser_chunks(articles, texte, contextualizer)

    # Le texte seul est vectorisé. Le chemin de sections ajouté après lui,
    # mesuré le 2026-10-28 (textes de l'API) : golden MRR 0,794 → 0,801 (q32),
    # mais questions neuves 0,659 → 0,646, hit@5 88 % → 76 %. Écarté.
    vecteurs = embeddings.embed_documents([a.content for a in articles])
    # Fenêtres des articles longs (fenetres.py), vectorisées en un seul appel
    # puis rendues à leur article.
    fenetres = [fenetres_article(a.content) for a in articles]
    vecteurs_fenetres = iter(
        embeddings.embed_documents([f for liste in fenetres for f in liste])
        if any(fenetres)
        else []
    )

    return [
        Chunk(
            id=identifiant_chunk(doc_id, article.article),
            doc_id=doc_id,
            content=article.content,
            embedding=vecteur,
            metadata={
                "article": article.article,
                "abroge": article.abroge,
                "section": article.section,
                "titre": article.titre,
            },
            fenetres=[next(vecteurs_fenetres) for _ in liste],
        )
        for article, vecteur, liste in zip(articles, vecteurs, fenetres, strict=True)
    ]


def ingerer_document(
    texte: str,
    doc_id: str,
    *,
    embeddings: _Embeddings,
    vector_store: _VectorStore,
    contextualizer: ContextGenerator | None = None,
    articles: list[RawChunk] | None = None,
) -> RapportIngestion:
    """Enchaîne les quatre étapes, rangement en base compris.

    Les anciens morceaux de la loi sont retirés avant l'insertion des nouveaux :
    sans cela, un article supprimé d'une version à jour resterait en base.
    """
    morceaux = preparer_morceaux(
        texte, doc_id, embeddings=embeddings, contextualizer=contextualizer,
        articles=articles,
    )

    vector_store.delete_by_doc(doc_id)
    vector_store.upsert(morceaux)

    return RapportIngestion(
        doc_id=doc_id,
        articles_indexes=len(morceaux),
        articles_abroges=sum(1 for m in morceaux if m.metadata.get("abroge")),
        contextualise=contextualizer is not None,
    )


def documents_bm25(
    morceaux: Sequence[Chunk | MorceauStocke],
    questions: dict[tuple[str, str], list[str]] | None = None,
) -> list[BM25Document]:
    """Convertit des morceaux (préparés ou relus en base) en entrées pour
    l'index BM25, qui n'a pas besoin des vecteurs. Le chemin de sections de
    chaque article et ses questions (questions_articles.py) sont indexés avec
    lui, sans entrer dans son texte.

    Le chemin de sections remplace un signal que le PDF donnait par accident :
    294 articles du code des impôts y traînaient en fin de texte les intitulés
    de leur hiérarchie (« Impôt sur le revenu », « Revenus imposables »). Sans
    eux (textes de l'API Légifrance, 2026-10-28), l'article 32 (micro-foncier,
    q40) sortait des candidats. Avec le chemin : golden MRR 0,774 → 0,794, q40
    1re ; questions neuves 0,662 → 0,659 (une question perd un rang)."""
    questions = charger_questions() if questions is None else questions
    return [
        BM25Document(
            id=m.id,
            doc_id=m.doc_id,
            content=m.content,
            metadata=m.metadata,
            complement="\n".join(
                ([m.metadata["section"]] if m.metadata.get("section") else [])
                + questions.get((m.doc_id, m.metadata.get("article")), [])
            ),
        )
        for m in morceaux
    ]


class _EmbeddingsRequete(Protocol):
    """Partie d'un fournisseur d'embeddings utilisée par le retriever : la
    vectorisation d'une question (distincte de embed_documents, utilisée à
    l'ingestion — cf. embeddings.py)."""

    def embed_query(self, text: str) -> list[float]: ...


class _RechercheDense(Protocol):
    def search(self, query_embedding: list[float], k: int) -> list: ...


class _RechercheSparse(Protocol):
    """Index BM25 : recherche par mots-clés, et article retrouvé par son
    numéro pour suivre les renvois (cf. renvois.py)."""

    def search(self, query: str, k: int) -> list: ...

    def article(self, famille: str, numero: str): ...


class _Reranker(Protocol):
    def rerank(self, query: str, documents: list[str]) -> list[tuple[int, float]]: ...


def construire_index_bm25(
    vector_store: _VectorStoreLecture,
    questions: dict[tuple[str, str], list[str]] | None = None,
) -> BM25Index:
    """Reconstruit l'index BM25 (en mémoire) à partir de ce qui est déjà rangé
    en base.

    Utile au démarrage de l'application : contrairement à l'ingestion, où les
    morceaux sortent de preparer_morceaux, ici on repart de la base — c'est
    elle qui fait foi sur ce qui a été ingéré.

    Même conversion que l'évaluation (documents_bm25), questions des articles
    comprises : jusqu'au 2026-10-16, l'index de production en était privé
    alors que le gate les mesurait (q28 et q31, loi Hoguet, perdues en base).
    """
    return BM25Index(documents_bm25(vector_store.tous(), questions))


def construire_retriever(
    settings: Settings,
    embeddings: _EmbeddingsRequete,
    vector_store: _RechercheDense,
    bm25_index: _RechercheSparse,
    reranker: _Reranker | None = None,
) -> HybridRetriever:
    """Assemble la recherche hybride à partir de ses composants déjà construits
    et du réglage du garde-fou étage 1.

    Le seuil de retrieval n'a de sens qu'avec un reclasseur : lui seul produit
    un score interprétable dans l'absolu (cf. retriever.py, en-tête). Sans
    reclasseur, il est ignoré plutôt que transmis à tort.
    """
    return HybridRetriever(
        embeddings=embeddings,
        recherche_dense=vector_store,
        recherche_sparse=bm25_index,
        reranker=reranker,
        k_par_source=settings.k_par_source,
        k_avant_rerank=settings.k_avant_rerank,
        seuil_rerank=settings.seuil_garde_fou_retrieval if reranker is not None else None,
        index_articles=bm25_index,
        rerank_meilleure_fenetre=settings.rerank_meilleure_fenetre,
        garder_consensus=settings.garder_consensus,
    )


@trace("repondre")
def repondre(
    question: str,
    retriever: HybridRetriever,
    llm: _LLM,
    nli: _NLI,
    settings: Settings,
    k: int | None = None,
    juge: _LLM | None = None,
    historique: list[Echange] | None = None,
    redacteur_roles: _LLM | None = None,
    reformulateur: _LLM | None = None,
    redacteur_champ: _LLM | None = None,
    second_juge: _LLM | None = None,
    precision_en_attente: Precision | None = None,
) -> ReponseGeneree:
    """Orchestration complète d'une requête : recherche puis génération sous
    deux garde-fous (cf. CLAUDE.md, section garde-fou anti-hallucination).

    Le garde-fou étage 1 (seuil sur le score de reclassement) agit déjà dans
    retriever.search, avant même l'appel de ce module : ses résultats sont
    vides si aucun morceau n'est assez fiable, ce que generer_reponse traite
    comme un refus. Les étages suivants agissent ici, dans l'ordre :
      1. génération de la réponse (le LLM peut lui-même refuser) ;
      2. vérification des citations contre le texte réellement récupéré,
         après une seconde chance unique si certaines sont introuvables ;
      3. vérification de la fidélité de la réponse aux articles cités (NLI).

    k fixe le nombre d'articles envoyés au LLM ; par défaut
    settings.k_articles_generation. juge sert de juge de repli pour la
    fidélité ; par défaut llm.

    historique : les échanges précédents de la conversation. Une question de
    suivi est d'abord réécrite en question autonome (suivi.py), qui sert
    ensuite à la recherche et à la génération.

    redacteur_roles rédige la réponse refaite après un écart de rôles
    (settings.llm_modele_roles) ; par défaut llm.

    reformulateur réécrit en termes juridiques une question refusée par
    l'étage 1 (settings.llm_modele_langage_courant) ; par défaut llm.
    """
    if k is None:
        k = settings.k_articles_generation
    question_posee = question
    precedente = None
    # Précision en attente (« fonds de commerce ou murs ? ») et réponse tapée :
    # le choix reconnu donne la question complète, sans réécriture de suivi ;
    # un message ambigu fait redemander ; une autre question ferme la mémoire.
    suite = repondre_a_precision(question, precision_en_attente) if precision_en_attente else None
    if isinstance(suite, Precision):
        return ReponseGeneree(refus=True, motif=MOTIF_PRECISION, precision=suite)
    if suite is not None:
        question = suite
    else:
        reecrite = reformuler_question(question, historique or [], llm)
        # Précision choisie au tour précédent gardée par le suivi (precision.py).
        question = reporter_precision(
            reecrite, question_posee, [e.question for e in historique or []]
        )
        # Même situation (précision reportée) : la réponse vérifiée du tour
        # précédent est montrée au rédacteur, qui la poursuit (« fais le
        # calcul » repartait de zéro et oubliait l'exonération du 238
        # quindecies donnée juste avant ; test réel du 2026-12-19).
        if question != reecrite and historique and historique[-1].reponse:
            precedente = historique[-1].reponse
    # « 180k » écrit « 180 000 € », comme dans les textes (montants.py).
    question = normaliser_montants(question)
    jeton = CONTEXTE_CONVERSATION.set(precedente)
    try:
        reponse = _repondre_question(
            question, retriever, llm, nli, settings, k, juge, redacteur_roles, reformulateur,
            redacteur_champ, second_juge,
        )
    finally:
        CONTEXTE_CONVERSATION.reset(jeton)
    # Question réécrite pour la conversation (suivi.py) ; une réécriture en
    # termes juridiques, faite ensuite, est plus proche de ce qui a été cherché.
    if question != question_posee and reponse.question_comprise is None:
        reponse = reponse.model_copy(update={"question_comprise": question})
    return reponse


def rechercher(
    question: str,
    retriever: HybridRetriever,
    reformulateur: _LLM,
    settings: Settings,
    k: int,
    decomposeur: _LLM | None = None,
) -> tuple[str, list]:
    """La question réellement cherchée et les articles à envoyer au rédacteur :
    ceux de la recherche (_rechercher), précédés de l'article de champ
    d'application de leur titre quand la question parle d'un critère de ce
    champ (champ.py), puis ceux de ses points de droit (decomposition.py) si
    decomposeur est fourni."""
    question_cherchee, resultats = _rechercher(question, retriever, reformulateur, settings, k)
    # Article de champ choisi d'après la seule recherche de la question : un
    # article de la loi de 1989 venu d'une sous-question le faisait ajouter en
    # tête d'une question sur la loi Hoguet (v070, 2026-11-29).
    if settings.champ_application:
        resultats = ajouter_champs(question, resultats, getattr(retriever, "_index_articles", None))
    if decomposeur is not None:
        resultats = ajouter_points_de_droit(question, resultats, retriever, decomposeur, settings, k)
    return question_cherchee, resultats


def ajouter_points_de_droit(
    question: str,
    resultats: list,
    retriever: HybridRetriever,
    decomposeur: _LLM,
    settings: Settings,
    k: int,
) -> list:
    """Les résultats, suivis des articles des points de droit de la question
    (decomposition.py).

    Seulement si la question posée passe l'étage 1 : les sous-questions
    trouvaient des articles à 8 questions hors corpus refusées jusque-là
    (xh06, xh08, vh01…, eval/reculs.py, 2026-11-29)."""
    if not resultats or not settings.decomposer_questions:
        return resultats
    autres = [
        retriever.search(sq, k=k, k_avant_rerank=settings.k_avant_rerank_sous_questions)
        for sq in decomposer(question, decomposeur)
    ]
    return ajouter_sous_questions(resultats, autres, k)


def _rechercher(
    question: str, retriever: HybridRetriever, reformulateur: _LLM, settings: Settings, k: int
) -> tuple[str, list]:
    """La question réellement cherchée et ses résultats.

    Si l'étage 1 refuse (aucun résultat) ou si le meilleur score du
    reclasseur reste sous seuil_reformulation_langage_courant, la question
    est réécrite en termes juridiques (langage_courant.py) et cherchée une
    seconde fois, au même seuil. Les articles des deux recherches sont alors
    réunis (jusqu'à 2 × k) : une question familière qui passait l'étage 1
    avec un mauvais article (« jai trop payé de charges… », 0,28) retrouve le
    bon (0,87), sans perdre ceux de la recherche d'origine. La question
    retenue est celle dont le premier article est le mieux noté."""
    resultats = retriever.search(question, k=k)
    if not settings.reformuler_langage_courant:
        return question, resultats
    # Sans reclasseur (score_rerank absent), seul le refus de l'étage 1 déclenche.
    meilleur = (getattr(resultats[0], "score_rerank", None) or 1.0) if resultats else 0.0
    if resultats and meilleur >= settings.seuil_reformulation_langage_courant:
        return question, resultats
    reecrite = reformuler_en_termes_juridiques(question, reformulateur)
    if reecrite is None:
        return question, resultats
    reecrite = garder_precision(question, reecrite)
    autres = retriever.search(reecrite, k=k)
    if not autres:
        return question, resultats
    if not resultats:
        # Même règle qu'en dessous : une réécriture qui perd un nombre sert à
        # la recherche, la question posée reste celle du rédacteur et des
        # contrôles (s02, 2026-12-12 : « il y a 2 mois » effacé, la conclusion
        # « Non » sur un délai de six mois non écoulé n'était plus repérée).
        return (question if perd_un_nombre(question, reecrite) else reecrite), autres
    # Ajout, jamais remplacement : les articles des deux recherches sont
    # gardés, classés par note du reclasseur. Remplacer la recherche d'origine
    # perdait le bon article quand la réécriture effaçait une précision
    # (m35 « construction neuve », l10, n06 : eval/reculs.py, 2026-11-17).
    plus_haut = (getattr(autres[0], "score_rerank", None) or 0.0) > meilleur
    # Réécriture qui perd un nombre de la question (montant, durée) : elle
    # sert à la recherche, mais le rédacteur reçoit la question posée. c03
    # (2026-12-09) : « 480 000 € » effacé, l'exonération de l'art. 238
    # quindecies (prix ≤ 500 000 €) n'avait plus de prise.
    retenir = plus_haut and not perd_un_nombre(question, reecrite)
    return (reecrite if retenir else question), _sans_doublon(resultats + autres)


# Nombres écrits en lettres par la réécriture (« 9 mois » → « neuf mois »).
_NOMBRES_EN_LETTRES = {
    "un": "1", "une": "1", "deux": "2", "trois": "3", "quatre": "4", "cinq": "5", "six": "6",
    "sept": "7", "huit": "8", "neuf": "9", "dix": "10", "onze": "11", "douze": "12",
    "quinze": "15", "vingt": "20", "trente": "30", "cent": "100",
}


def perd_un_nombre(question: str, reecrite: str) -> bool:
    """Un nombre de la question (480 000, 15 %, 3) manque-t-il à sa réécriture ?
    Séparateurs ignorés (« 480 000 » vaut « 480000 ») ; un nombre écrit en
    lettres (« neuf ») vaut son chiffre."""
    separateurs = r"[\s  .,]"
    trouves = re.findall(rf"\d(?:\d|{separateurs}(?=\d))*", question)
    chiffres = {re.sub(r"\D", "", n) for n in trouves}
    ecrits = {re.sub(r"\D", "", n) for n in re.findall(rf"\d(?:\d|{separateurs}(?=\d))*", reecrite)}
    ecrits |= {_NOMBRES_EN_LETTRES[m] for m in re.findall(r"\w+", reecrite.lower()) if m in _NOMBRES_EN_LETTRES}
    return bool(chiffres - ecrits)


def _sans_doublon(resultats: list) -> list:
    """Résultats classés par note du reclasseur, un seul par article."""
    vus, gardes = set(), []
    for r in sorted(resultats, key=lambda r: getattr(r, "score_rerank", None) or 0.0, reverse=True):
        cle = (r.doc_id, r.metadata.get("article")) if r.metadata.get("article") else r.id
        if cle not in vus:
            vus.add(cle)
            gardes.append(r)
    return gardes


def _repondre_question(
    question: str,
    retriever: HybridRetriever,
    llm: _LLM,
    nli: _NLI,
    settings: Settings,
    k: int,
    juge: _LLM | None,
    redacteur_roles: _LLM | None = None,
    reformulateur: _LLM | None = None,
    redacteur_champ: _LLM | None = None,
    second_juge: _LLM | None = None,
) -> ReponseGeneree:
    """Recherche, génération et garde-fous pour une question autonome.

    Une réponse vérifiée que le contrôle de complétude juge trompeuse par
    omission est rédigée une seconde fois, l'élément omis signalé au LLM, et
    repasse les mêmes garde-fous. Une seule fois : chaque tour consomme du
    quota gratuit.

    Si la seconde rédaction échoue aux garde-fous, la première est gardée :
    déjà vérifiée phrase par phrase, elle vaut mieux qu'un refus. Le contrôle
    signale aussi des omissions qui n'en sont pas, et la seconde rédaction
    transformait alors une bonne réponse en refus (q16, 2026-10-21). Si un
    article cité relève d'un régime particulier, la première est gardée avec
    ce régime rappelé (ajouter_precision, t15)."""
    question_posee = question
    question, resultats = rechercher(question, retriever, reformulateur or llm, settings, k)
    reponse = repondre_selon_champ(
        question_posee, question, resultats, retriever, llm, nli, settings, k, juge,
        redacteur_roles, redacteur_champ or reformulateur or llm,
    )
    if reponse is None:
        def rediger(
            q: str, articles: list, conditionnelle: bool = False, d_abord: bool = False
        ) -> ReponseGeneree:
            """Rédaction, contrôles et relecture de la conclusion (second juge)."""
            redigee = _verifier_question(
                q, articles, llm, nli, settings, juge, redacteur_roles,
                conditionnelle_sur_refus=conditionnelle, conditionnelle_d_abord=d_abord,
            )

            def corriger(complement: str) -> ReponseGeneree:
                refaite = _rediger_et_verifier(
                    q, articles, redacteur_roles or llm, nli, settings, juge, complement=complement,
                )
                return _controler(
                    q, refaite, articles, llm, nli, settings, juge, redacteur_roles, complement
                )

            return relire_conclusion(q, redigee, articles, settings, second_juge, corriger)

        # Suite d'une même situation (réponse précédente transmise, régime déjà
        # choisi) : rédaction sur les articles du régime d'abord. Test réel du
        # 2026-12-19 (« fais le calcul ») : 4 refus « pas d'article applicable »
        # sur tous les articles avant que ce chemin réponde juste, 92 s.
        premier_regime = (
            articles_du_regime_choisi(question_posee, resultats)
            if CONTEXTE_CONVERSATION.get() else None
        )
        if premier_regime is not None:
            suite = rediger(question_posee, premier_regime, d_abord=True)
            if not suite.refus:
                return suite
        # Points de droit ajoutés sur le seul chemin habituel : les réponses
        # par branches ont leur propre sous-question (champ.sous_question), et
        # les articles de la décomposition y faisaient refuser s12 (25-15,
        # préavis d'un mois du bail mobilité, 2 refus sur 2 ; juste sans).
        # Après le chemin de suite, qui rédige sur les seuls articles du
        # régime : la décomposition ne lui sert pas (9 s, 2026-12-19).
        if redacteur_champ is not None:
            resultats = ajouter_points_de_droit(
                question_posee, resultats, retriever, redacteur_champ, settings, k
            )
        reponse = rediger(question, resultats)
        # Refus (rédacteur, fidélité ou second juge) d'une question dont une
        # précision a choisi le régime (fonds de commerce ou murs) : rédaction
        # de secours sur les seuls articles de ce régime, à partir de la
        # question posée (qui porte la précision), avec la règle et ses
        # conditions si elle est refusée à son tour. En secours seulement : sur
        # ces seuls articles, c04 perdait le 200 B (taux) et ne parlait plus que
        # de la surtaxe du 1609 nonies G (2026-12-18).
        regime = articles_du_regime_choisi(question_posee, resultats) if reponse.refus else None
        if regime is not None:
            secours = rediger(question_posee, regime, conditionnelle=True)
            if not secours.refus:
                reponse, question, resultats = secours, question_posee, regime
        # Condition de champ d'application (art. 2 de la loi de 1989) jointe
        # sans appel LLM, même à un refus (s01, 2026-11-23).
        reponse = note_de_champ(question_posee, reponse, resultats)
    # Refus dû à un fait manquant qui départage deux régimes (fonds de
    # commerce ou murs) : remplacé par une question à choix fermés, sans
    # appel LLM (precision.py, c01).
    reponse = demander_precision(question_posee, reponse, resultats, question)
    if question != question_posee:
        reponse = reponse.model_copy(update={"question_comprise": question})
    return reponse


def repondre_selon_champ(
    question_posee: str,
    question: str,
    resultats: list,
    retriever: HybridRetriever,
    llm: _LLM,
    nli: _NLI,
    settings: Settings,
    k: int,
    juge: _LLM | None,
    redacteur_roles: _LLM | None,
    qualifieur: _LLM,
) -> ReponseGeneree | None:
    """Réponse rédigée selon la condition de résidence principale (champ.py),
    quand la question la met en jeu et que les faits l'écartent (« hors ») ou
    ne permettent pas de la trancher (« incertain ») ; None sinon (chemin
    habituel). Hors champ : rédaction sans les titres de la loi de 1989
    concernés, avec les articles d'une seconde recherche qui les écarte
    (s11 : sans elle, l'article 1737 du Code civil, « le bail cesse de plein
    droit à l'expiration du terme », n'était pas retrouvé et la réponse
    disait l'inverse) ; incertain : une rédaction par hypothèse. Chaque
    rédaction passe les contrôles habituels (_verifier_question)."""
    if not settings.champ_application or article_de_champ(resultats) is None:
        return None
    qualification = qualifier_situation(question_posee, qualifieur)
    decision = decision_de_champ(qualification) if qualification else None
    if decision is None:
        return None

    # Sous-question sans les faits d'occupation (champ.sous_question), une
    # seule pour les deux branches.
    sq = sous_question(question_posee, qualifieur)

    def branche(nom: str, cadre: str) -> ReponseGeneree | None:
        articles = articles_de_branche(resultats, nom)
        # Sous-question cherchée en plus de la question posée dans chaque
        # branche (ajout, jamais remplacement), filtrée hors champ. Branche
        # « dans » : rédigée aussi à la place de la question posée, dont les
        # faits (« il n'y vit pas ») contredisent l'hypothèse de la branche ;
        # le rédacteur cherchait alors une règle sur l'hébergement et refusait
        # (s01, 2026-11-28, même avec l'article 15 fourni). Branche « hors » :
        # les faits vont dans le sens de l'hypothèse et restent (s12 rédigée
        # sur la sous-question seule : refusée, sur la question posée : juste).
        exclure = hors_du_champ if nom == "hors" else None
        redigee = question
        if sq:
            articles = _sans_doublon(articles + retriever.search(sq, k=k, exclure=exclure))
            if nom == "dans":
                redigee = sq
        if nom == "hors":
            articles = _sans_doublon(articles + retriever.search(question, k=k, exclure=hors_du_champ))
            # Règles de la fin du bail en droit commun, en tête (cf. champ.py).
            communs = droit_commun_fin_du_bail(
                question_posee, getattr(retriever, "_index_articles", None)
            )
            deja = {(c.doc_id, str(c.metadata.get("article"))) for c in communs}
            articles = communs + [
                r for r in articles if (r.doc_id, str(r.metadata.get("article"))) not in deja
            ]
            if communs:
                cadre = f"{cadre} {CADRE_FIN_DU_BAIL}"
        if not articles:
            return None
        # Rédacteur des branches : le modèle de la qualification (qwen sans
        # raisonnement, get_llm_champ) si settings.redacteur_branches_champ
        # vaut « champ » ; le juge reste celui des autres réponses.
        redacteur = qualifieur if settings.redacteur_branches_champ == "champ" else llm
        return _verifier_question(
            f"{redigee}\n\n{cadre}", articles, redacteur, nli, settings, juge or llm,
            redacteur_roles,
        )

    hors = branche("hors", CADRE_HORS)
    dans = branche("dans", CADRE_DANS) if decision == "incertain" else None
    return assembler_branches(question_posee, resultats, qualification, decision, dans=dans, hors=hors)


def relire_conclusion(
    question: str,
    reponse: ReponseGeneree,
    resultats: list,
    settings: Settings,
    second_juge: _LLM | None,
    corriger: Callable[[str], ReponseGeneree] | None = None,
) -> ReponseGeneree:
    """Réponse acceptée relue par un second juge, d'un autre modèle que le
    premier (Kimi, app/rag/kimi.py) : conclusion contraire aux articles
    cités → refus ; déduction qu'ils ne permettent pas → phrase retirée
    (generator.verifier_conclusion : v103, v168, t05).

    Conclusion contraire avec `corriger` : une rédaction refaite avec la
    règle et la phrase du juge (generator.consigne_correction), qui repasse
    tous les contrôles puis ce juge ; acceptée seulement si les deux
    l'acceptent, refus sinon. Une seule fois. Un juge trompé peut faire
    changer une réponse juste (arXiv 2506.03332) : ici, la réponse d'origine
    était de toute façon refusée, et la correction est revérifiée.

    Chemin habituel seulement : les réponses par branches sont des
    hypothèses (« si… »), que ce juge n'a pas été mesuré à relire."""
    if reponse.refus or second_juge is None or not settings.second_juge_conclusion:
        return reponse
    defaut = verifier_conclusion(question, reponse, resultats, second_juge)
    if defaut is None:
        return reponse
    refusee = appliquer_defaut_conclusion(reponse, defaut)
    consigne = consigne_correction(defaut)
    if corriger is None or consigne is None or not settings.correction_conclusion:
        return refusee
    corrigee = corriger(consigne)
    # Autorité ou formalité de l'article perdue par la correction (z032 :
    # « le juge peut autoriser ») : une seule rédaction de plus, qui les nomme.
    omis = termes_omis(defaut, corrigee)
    if omis:
        corrigee = corriger(consigne + CONSIGNE_TERMES_OMIS.format(termes=", ".join(omis)))
        if termes_omis(defaut, corrigee):
            return refusee
    if corrigee.refus or verifier_conclusion(question, corrigee, resultats, second_juge) is not None:
        return refusee
    return corrigee

def _verifier_question(
    question: str,
    resultats: list,
    llm: _LLM,
    nli: _NLI,
    settings: Settings,
    juge: _LLM | None,
    redacteur_roles: _LLM | None = None,
    conditionnelle_sur_refus: bool = False,
    conditionnelle_d_abord: bool = False,
) -> ReponseGeneree:
    """Rédaction et contrôles d'une question déjà cherchée (cf.
    _repondre_question).

    conditionnelle_d_abord : la première rédaction est déjà « règle et
    conditions » (suite d'une même situation sur le régime choisi, où la
    rédaction ordinaire refusait à chaque essai : 4 sur 4, 2026-12-19).

    conditionnelle_sur_refus : seconde rédaction « règle et conditions »
    (CONSIGNE_REPONSE_CONDITIONNELLE) après tout refus, du rédacteur ou de la
    fidélité ; réservée aux articles d'un régime choisi par une précision
    (precision.articles_du_regime_choisi), seul cadre où elle est mesurée
    juste (3/3 le 2026-12-18 ; sur tous les articles retrouvés, elle
    appliquait le 150 U à un fonds de commerce).

    Réponse fondée sur le seul régime locatif particulier (meublé, bail
    mobilité) que la question ne nomme pas : rédigée une seconde fois sur les
    articles du régime commun, la règle particulière rappelée en précision ;
    si cette rédaction est refusée, la réponse d'origine est gardée, présentée
    comme valant pour ce seul régime (regime_particulier_non_nomme, s02).

    Même seconde rédaction quand la première, refusée par la fidélité, ne
    s'appuyait que sur un tel régime (m15 : art. 41-16, deux copropriétaires,
    l'art. 22 fourni) ; si elle échoue aussi, le refus reste."""
    brouillons: list[ReponseGeneree] = []
    reponse = _rediger_et_verifier(
        question, resultats, llm, nli, settings, juge, brouillons=brouillons,
        complement=CONSIGNE_REPONSE_CONDITIONNELLE if conditionnelle_d_abord else None,
    )
    # Refus du rédacteur lui-même (aucun brouillon) : seconde rédaction qui
    # donne la règle avec ses conditions si seul un fait de la question
    # manque (CONSIGNE_REPONSE_CONDITIONNELLE, c03).
    if reponse.refus and resultats and not conditionnelle_d_abord and (
        conditionnelle_sur_refus or (not brouillons and settings.reponse_conditionnelle_sur_refus)
    ):
        conditionnelle = _rediger_et_verifier(
            question, resultats, llm, nli, settings, juge, brouillons=brouillons,
            complement=CONSIGNE_REPONSE_CONDITIONNELLE,
        )
        if not conditionnelle.refus or brouillons:
            reponse = conditionnelle
    # Rédaction proposée (brouillon aux citations vérifiées) puis rejetée par
    # la fidélité : une seconde rédaction, par un autre modèle, passe les
    # mêmes garde-fous. Rejet-échantillonnage : une réponse déjà acceptée
    # n'est jamais touchée ; un refus du rédacteur lui-même (rien dans les
    # articles) non plus, pour ne pas forcer une réponse hors corpus.
    # Refus du rédacteur lui-même : même seconde rédaction, sans consigne
    # qui pousse à répondre (seconde_redaction_sur_refus_redacteur, m13).
    if (
        reponse.refus and redacteur_roles is not None and resultats
        and (
            (brouillons and settings.seconde_redaction_sur_refus)
            or (
                not brouillons and not refus_de_citation(reponse)
                and settings.seconde_redaction_sur_refus_redacteur
            )
        )
    ):
        autre = _rediger_et_verifier(question, resultats, redacteur_roles, nli, settings, juge)
        if not autre.refus:
            reponse = autre
    finale = _controler(question, reponse, resultats, llm, nli, settings, juge, redacteur_roles)
    # Contrôle de la réponse finale, celle que lit l'utilisateur : dans s02,
    # c'est la rédaction de complétude qui ne citait plus que l'article 25-13.
    particuliere, refusee = finale, False
    if reponse.refus and brouillons and regime_particulier_non_nomme(question, brouillons[0], resultats):
        particuliere, refusee = brouillons[0], True
    elif not regime_particulier_non_nomme(question, finale, resultats):
        return finale
    # Rédaction sur le régime commun refusée : la réponse particulière est
    # gardée, présentée comme valant pour ce seul régime (s02 en réel :
    # rédacteur qui refuse malgré l'article 8-1 fourni).
    communs = articles_regime_commun(resultats)
    if not communs:
        return finale if refusee else reserver_ou_demander(question, finale, resultats)
    commune = _rediger_et_verifier(question, communs, llm, nli, settings, juge)
    if not commune.refus:
        commune = _controler(question, commune, communs, llm, nli, settings, juge, redacteur_roles)
    if commune.refus:
        return finale if refusee else reserver_ou_demander(question, finale, resultats)
    # Passages de la réponse refusée : vérifiés mot pour mot (citations), seule
    # sa rédaction était infidèle ; ils sont rappelés tels quels.
    return rappeler_regime_particulier(commune, particuliere, resultats)


def _controler(
    question: str,
    reponse: ReponseGeneree,
    resultats: list,
    llm: _LLM,
    nli: _NLI,
    settings: Settings,
    juge: _LLM | None,
    redacteur_roles: _LLM | None,
    complement: str | None = None,
) -> ReponseGeneree:
    """Contrôles d'une réponse rédigée : rôles, complétude, régime (cf.
    _verifier_question).

    `complement` : consigne de la rédaction contrôlée (correction du second
    juge), gardée par les rédactions refaites ici, et la seconde rédaction de
    complétude confiée alors au même rédacteur (qwen). Sans cela, celle-ci
    (20b, sans la consigne) redonnait la réponse fausse d'origine (z032,
    2026-12-16)."""
    # Article dont le cas ne correspond pas à la situation décrite (v108) :
    # rédaction refaite avec l'écart signalé, et la première réponse n'est
    # pas gardée en repli, contrairement à la complétude : elle applique
    # peut-être la règle d'un autre cas. Une seule fois (quota gratuit).
    # Même acteur sous deux rôles de l'article (role_double, sans LLM) :
    # écart sûr, le juge le laissait passer (v108, 2026-12-13).
    ecart = None if reponse.refus else role_double(reponse.reponse)
    if ecart is not None or roles_a_verifier(question, reponse, resultats):
        ecart = ecart or verifier_roles(question, reponse, resultats, juge or llm)
        if ecart is not None:
            article_signale = _premier_article(reponse)
            # Rédacteur dédié (qwen) : les gpt-oss inversaient les rôles même
            # avec l'écart signalé (v108, 2026-11-11 : 0/6 contre 3/3).
            reponse = _rediger_et_verifier(
                question, resultats, redacteur_roles or llm, nli, settings, juge, ecart_roles=ecart,
                complement=complement,
            )
            # Seconde rédaction qui s'appuie encore sur l'article signalé
            # (v108 en réel, 2026-11-10 : art. 555 recité) : contrôle refait,
            # refus si l'écart persiste. Deux signalements de suite sont
            # exigés, car un seul signale parfois une réponse juste (v003).
            if _premier_article(reponse) == article_signale and (
                (not reponse.refus and role_double(reponse.reponse))
                or verifier_roles(question, reponse, resultats, juge or llm)
            ):
                return ReponseGeneree(
                    refus=True,
                    motif=f"l'article {article_signale} ne vise pas la situation décrite",
                )
    if not _completude_a_controler(reponse, resultats, settings):
        return rappeler_champ(reponse, resultats)
    omission = verifier_completude(question, reponse, resultats, juge or llm)
    if omission is None:
        return rappeler_champ(reponse, resultats)
    # L'écart des rôles éventuel accompagne l'omission : sans lui, la
    # rédaction de complétude revenait à l'article écarté (v108, 2026-11-10).
    seconde = _rediger_et_verifier(
        question, resultats, (redacteur_roles or llm) if complement else llm, nli, settings, juge,
        omission, ecart_roles=ecart, complement=complement,
    )
    # Rédaction de complétude qui change d'article de tête : ce nouvel
    # article n'a pas eu le contrôle des rôles ; écart → première gardée.
    if (
        _premier_article(seconde) not in (None, _premier_article(reponse))
        and roles_a_verifier(question, seconde, resultats)
        and verifier_roles(question, seconde, resultats, juge or llm)
    ):
        return rappeler_champ(reponse, resultats)
    # Seconde rédaction qui renverse la conclusion au lieu de la compléter
    # (n08 : « ne peut pas être loué » → « Oui, peut être loué, mais… ») :
    # la première est gardée, la règle omise jointe telle quelle.
    inversee = conclusion_inversee(reponse, seconde)
    finale = seconde if not (seconde.refus or inversee) else reponse
    # Question d'un autre cadre que le régime particulier des articles cités
    # (yh06 : logement de fonction auquel était appliqué le préavis des
    # meublés, par la première rédaction comme par la seconde) : refus, le
    # rappel du régime ne rendrait pas la réponse juste.
    mots = situation_hors_regime(question, finale, resultats, juge or llm)
    if mots is not None:
        return ReponseGeneree(
            refus=True,
            motif=f"les articles trouvés relèvent d'un régime particulier qui ne vise pas « {mots} »",
        )
    if inversee:
        return rappeler_champ(joindre_omission(reponse, omission, resultats), resultats)
    return rappeler_champ(ajouter_precision(reponse, resultats) if seconde.refus else seconde, resultats)


def _premier_article(reponse: ReponseGeneree) -> str | None:
    """Numéro du premier article cité par une réponse acceptée, sinon None."""
    if reponse.refus or not reponse.citations:
        return None
    return str(reponse.citations[0].article)


def _completude_a_controler(reponse: ReponseGeneree, resultats: list, settings: Settings) -> bool:
    """Le contrôle de complétude s'applique-t-il à cette réponse, selon le
    réglage controle_completude ?"""
    if settings.controle_completude == "non":
        return False
    if settings.controle_completude == "toujours":
        return not reponse.refus
    return completude_a_verifier(reponse, resultats)


def _rediger_et_verifier(
    question: str,
    resultats: list,
    llm: _LLM,
    nli: _NLI,
    settings: Settings,
    juge: _LLM | None,
    omission: str | None = None,
    ecart_roles: str | None = None,
    brouillons: list[ReponseGeneree] | None = None,
    complement: str | None = None,
) -> ReponseGeneree:
    """Rédaction de la réponse puis garde-fous : citations, puis fidélité.

    `brouillons`, s'il est fourni, reçoit la rédaction aux citations
    vérifiées, avant le contrôle de fidélité (cf. _verifier_question)."""
    reponse = generer_reponse(question, resultats, llm, omission, ecart_roles, complement)
    reponse = corriger_citations(question, resultats, llm, reponse)
    reponse = verifier_citations(reponse, resultats)
    if brouillons is not None and not reponse.refus:
        brouillons.append(reponse)
    return verifier_fidelite(
        reponse,
        resultats,
        nli,
        settings.seuil_nli_haut,
        settings.seuil_nli_contradiction,
        llm=juge or llm,
        question=question,
    )
