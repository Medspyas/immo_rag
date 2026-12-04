"""Recherche hybride : combinaison de la recherche par le sens et par mots-clés.

Les deux recherches sont exécutées : celle par le sens (vector_store.py) et
celle par mots-clés (bm25_index.py). Leurs deux classements sont ensuite
fusionnés en un seul. Les scores des deux méthodes n'étant pas comparables
(échelles différentes), la fusion ne tient compte que du rang de chaque
document dans chaque classement. C'est le principe de la méthode RRF
(Reciprocal Rank Fusion).

Construction du module en trois temps (cf. CLAUDE.md) :
  1. la fusion seule (fusion_rrf)          [fait]
  2. le raccordement des deux recherches   [fait]
  3. le reclassement fin par-dessus        [ici, via reranker.py]

Le reclassement est facultatif. Sans reclasseur, l'ordre des résultats est
celui de la fusion. Avec un reclasseur, les meilleurs candidats de la fusion
sont soumis à un cross-encoder (reranker.py) qui relit la question et chaque
texte ensemble ; l'ordre final suit alors le score du cross-encoder.

Garde-fou étage 1 (cf. CLAUDE.md) : un morceau dont le score de reclassement
tombe sous seuil_rerank est écarté des résultats, avant même d'atteindre le
LLM générateur. C'est le seul score des trois (RRF, dense, reclassement) dont
l'échelle est interprétable dans l'absolu (0 à 1, cross-encoder) ; le score
RRF et le cosinus dense ne le sont pas (mesuré : le cosinus dense des
questions hors corpus chevauche celui des questions du corpus). Sans
reclasseur, ce filtre n'a pas d'effet : il n'existe alors aucun score sur
lequel le fonder.

Contenu du fichier :
- fusion_rrf : fusionne plusieurs classements d'identifiants en un seul.
- RetrievalResult : un morceau retrouvé après fusion, avec son rang dans
  chaque recherche et, le cas échéant, son score de reclassement.
- HybridRetriever : enchaîne les deux recherches, leur fusion, l'ajout des
  articles cités par les meilleurs candidats, le reclassement facultatif et
  le garde-fou de retrieval.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel, Field

from app.rag.fenetres import fenetres_article
from app.rag.questions_articles import charger_questions
from app.rag.renvois import articles_cites, famille_document
from app.rag.sigles import developper_sigles


def _scores_rrf(classements: list[list[UUID]], k: int = 60) -> dict[UUID, float]:
    """Calcule le score de fusion de chaque identifiant.

    Pour chaque classement où il figure, l'identifiant reçoit 1 / (k + rang) :
    un meilleur rang rapporte davantage. k (60, valeur d'origine de la méthode)
    atténue l'écart entre les premières places. Un identifiant absent d'un
    classement n'en reçoit rien, sans pénalité.
    """
    scores: dict[UUID, float] = {}
    for classement in classements:
        for rang, doc_id in enumerate(classement, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rang)
    return scores


def _titre_a_reclasser(resultat: _ResultatRecherche) -> str:
    """Titre de la loi (et chapitre pour un code) montré au reclasseur."""
    metadata = resultat.metadata or {}
    titre = metadata.get("titre") or ""
    chapitre = _chapitre_de_code(titre, metadata.get("section") or "") if titre else ""
    return f"{titre} — {chapitre}" if chapitre else titre


def _fenetres_a_reclasser(resultat: _ResultatRecherche) -> list[str]:
    """Fenêtres d'un article long (fenetres.py), chacune précédée du titre de
    sa loi : le reclasseur ne lit que les ~512 premiers tokens d'un texte, une
    règle placée plus loin lui est invisible (rerank_fenetres)."""
    titre = _titre_a_reclasser(resultat)
    return [f"{titre}\n{f}" if titre else f for f in fenetres_article(resultat.content)]


def _meilleure_fenetre_a_reclasser(resultat: _ResultatRecherche) -> list[str]:
    """La fenêtre qui a fait retrouver l'article par le sens (rang porté par
    le résultat de la recherche dense), précédée du titre de sa loi ; vide
    si l'article a été retrouvé par son texte entier ou par BM25 seul."""
    rang = getattr(resultat, "fenetre", None)
    if rang is None:
        return []
    fenetres = fenetres_article(resultat.content)
    if not 0 <= rang < len(fenetres):
        return []
    # Début de l'article (son objet) devant la fenêtre : isolée, une phrase
    # qui cite un sujet en passant paraît répondre à une question hors corpus
    # (t42, loi SRU : l'art. 279-0 bis A, TVA, cite les quotas de logements
    # sociaux).
    debut = _debut_article(resultat.content, CHAPEAU_FENETRE)
    texte = f"{debut} […] {fenetres[rang]}" if debut else fenetres[rang]
    titre = _titre_a_reclasser(resultat)
    return [f"{titre}\n{texte}" if titre else texte]


# Caractères du début de l'article montrés devant sa meilleure fenêtre.
CHAPEAU_FENETRE = 500
# Retenue sur le score de la meilleure fenêtre : un passage court et ciblé est
# noté plus haut que l'article entier qui le contient ; sans retenue, des
# questions hors corpus montaient (vh13 0,23 → 0,74, t42 franchissait le
# seuil de l'étage 1). Mesures du 2026-11-12 : cf. config.rerank_meilleure_fenetre.
MARGE_FENETRE = 0.3


def _debut_article(contenu: str, longueur: int) -> str:
    """Les `longueur` premiers caractères de l'article, coupés à un mot."""
    if longueur <= 0:
        return ""
    if len(contenu) <= longueur:
        return contenu
    return contenu[: contenu.rfind(" ", 0, longueur)]


def _texte_a_reclasser(resultat: _ResultatRecherche) -> str:
    """Texte soumis au reclasseur : l'article précédé du titre de sa loi (et
    du chapitre pour un code), puis des questions générées pour l'article
    quand il en a (cf. PREFIXE_QUESTIONS).

    Le texte d'un article ne dit presque jamais de quelle loi il fait partie
    (l'article 1er de la loi Hoguet ne contient ni « Hoguet » ni « agent
    immobilier »). Mesuré le 2026-10-02 sur le golden dataset : avec le titre,
    hit@1 45 % → 52 %, MRR 0,60 → 0,64, et le meilleur score d'une question
    hors corpus baisse (0,23 → 0,13), ce qui éloigne les refus du seuil de
    l'étage 1. L'intitulé de section en plus classait mieux encore mais
    remontait une question hors corpus jusqu'au seuil : écarté.

    Seul le reclasseur voit ce titre : les embeddings et l'index BM25 restent
    calculés sur l'article seul (un résumé ajouté devant chaque article avait
    dégradé la recherche dense, cf. contextual retrieval).

    Un long article est jugé sur ses ~512 premiers tokens seulement. Noter
    chaque article sur son meilleur passage a été mesuré le 2026-10-03 et
    écarté : MRR 0,655 → 0,618, et une question hors corpus montait à 0,61,
    au-dessus du seuil de l'étage 1 (plus de passages, plus de chances qu'un
    passage sans rapport obtienne une note élevée)."""
    metadata = resultat.metadata or {}
    titre = _titre_a_reclasser(resultat)
    if not titre:
        return resultat.content
    glose = _glose_renvoi(resultat)
    if glose:
        titre = f"{titre}\n{glose}"
    questions = charger_questions().get((resultat.doc_id, metadata.get("article")))
    if questions:
        titre = f"{titre}\n{PREFIXE_QUESTIONS}{' '.join(questions)}"
    return f"{titre}\n{resultat.content}"


# Renvois à une définition, glosés pour le reclasseur seulement : (doc_id,
# motif du renvoi, glose). Les articles de la loi Hoguet désignent les
# professionnels par « les personnes visées à l'article 1er » (14 articles)
# sans jamais écrire « agent immobilier » : le reclasseur notait 0,024
# l'article 6 (mandat écrit) face à « Un agent immobilier peut-il vendre sur
# simple accord oral ? » (n13), 0,169 avec la glose (2026-10-29). Les
# dénominations reprennent l'article 14 de la loi. Gate : golden MRR
# 0,781 → 0,797, questions neuves 0,662 → 0,685 (hit@5 82 % → 94 %), jeu
# de test figé et scores hors corpus inchangés. Même glose pour le droit de
# l'article 683 du CGI : écartée, 4 articles seulement (cas par cas).
GLOSES_RENVOIS = [
    (
        "Loi_hoguet",
        re.compile(r"(?:visée?s?|mentionnée?s?) (?:à|au)(?: même)? (?:l')?article 1er"),
        (
            "Les personnes visées à l'article 1er sont les agents immobiliers, "
            "administrateurs de biens et syndics de copropriété."
        ),
    ),
]


def _glose_renvoi(resultat: _ResultatRecherche) -> str:
    """Glose du renvoi à une définition que fait l'article, vide sinon."""
    return next(
        (
            glose for doc_id, motif, glose in GLOSES_RENVOIS
            if resultat.doc_id == doc_id and motif.search(resultat.content)
        ),
        "",
    )


# Annonce des questions générées (doc2query) placées entre le titre et
# l'article : placées avant le texte, elles restent dans les ~512 tokens que
# le reclasseur lit, même pour un long article. Mesuré le 2026-10-15 sur le
# golden (corpus complet) : hit@1 60 % → 67,5 %, hit@5 90 % → 92,5 %, MRR
# 0,725 → 0,765 ; Hoguet art. 7 (q31) introuvable → 1er. hit@3 90 % → 87,5 %
# (deux questions passent du 3e au 4e rang, toujours parmi les 5 articles
# envoyés au LLM). Scores hors corpus sous le seuil de l'étage 1 inchangés en
# verdict (le plus haut d'entre eux 0,04 → 0,22). Après le texte : sans effet
# (MRR 0,724), les questions tombaient hors de la fenêtre lue.
PREFIXE_QUESTIONS = "Questions auxquelles l'article répond : "


# Préfixe d'un intitulé de chapitre (« Chapitre II bis : »), retiré pour ne
# garder que son objet.
_PREFIXE_CHAPITRE = re.compile(r"^Chapitre\s+[^:]*:\s*")


def _chapitre_de_code(titre: str, section: str) -> str:
    """Objet du chapitre d'un article de code (« Impôt sur la fortune
    immobilière »), vide pour une loi.

    Pour un code, le titre seul (« Code général des impôts ») ne dit rien de
    l'impôt dont traite l'article : l'article 977 parle de « l'impôt » sans
    jamais nommer l'IFI, et le reclasseur le notait 0,15 face à « Quels sont
    les taux de l'impôt sur la fortune immobilière ? ». Avec l'objet du
    chapitre : 0,97, en tête. Mesuré le 2026-10-15 sur le golden : MRR
    0,723 → 0,725, meilleur score hors corpus 0,83 → 0,78. Seul le chapitre
    est ajouté, pas toute la hiérarchie (l'intitulé de section complet,
    mesuré le 2026-10-02, remontait une question hors corpus)."""
    if not titre.startswith("Code"):
        return ""
    chapitres = [n.strip() for n in section.split(">") if n.strip().startswith("Chapitre")]
    return _PREFIXE_CHAPITRE.sub("", chapitres[-1]) if chapitres else ""


def fusion_rrf(classements: list[list[UUID]], k: int = 60) -> list[UUID]:
    """Fusionne plusieurs classements d'identifiants en un seul.

    Les deux recherches classent parfois différemment un même morceau, et leurs
    scores ne sont pas comparables. La fusion ne considère donc que le rang de
    chaque morceau dans chaque classement, jamais les scores.
    """
    scores = _scores_rrf(classements, k)
    return sorted(scores, key=lambda doc_id: scores[doc_id], reverse=True)


# --- Étapes 2 et 3 : les deux recherches, leur fusion, le reclassement ------


class _ResultatRecherche(Protocol):
    """Partie commune aux résultats des deux recherches : de quoi identifier un
    morceau et le restituer. Les scores des deux recherches ne sont pas utilisés
    ici ; la fusion ne considère que les rangs."""

    id: UUID
    doc_id: str
    content: str
    metadata: dict


class _RechercheDense(Protocol):
    def search(self, query_embedding: list[float], k: int) -> list[_ResultatRecherche]: ...


class _RechercheSparse(Protocol):
    def search(self, query: str, k: int) -> list[_ResultatRecherche]: ...


class _Embeddings(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


class _Reranker(Protocol):
    def rerank(self, query: str, documents: list[str]) -> list[tuple[int, float]]: ...


class _IndexArticles(Protocol):
    def article(self, famille: str, numero: str) -> _ResultatRecherche | None: ...


# Renvois suivis (renvois.py) : articles cités par les N_SOURCES_RENVOIS
# premiers candidats de la fusion, au plus N_MAX_RENVOIS ajoutés au
# reclasseur. Mesuré le 2026-10-19 sur le golden (50 questions, corpus
# complet) : MRR 0,789 → 0,802, hit@10 96 % → 100 %, aucune question en
# recul, meilleur score hors corpus inchangé. q55 (l'art. 7 de la loi de 1989
# renvoie à l'art. 1724 du code civil) introuvable → 2e ; q23 (art. 25 de la
# loi de 1965, cité par l'art. 24) introuvable → 6e. En moyenne 2,2 articles
# de plus à reclasser par question. Avec 5 et 5 : q23 reste introuvable.
N_SOURCES_RENVOIS = 10
N_MAX_RENVOIS = 10


class RetrievalResult(BaseModel):
    """Un morceau retrouvé par la recherche hybride.

    score_rrf ordonne les morceaux issus de la fusion. rang_dense et rang_bm25
    indiquent le rang du morceau dans chaque recherche, ou None s'il n'y
    figurait pas : cette information retrace l'origine du résultat.

    score_rerank est le score du cross-encoder (entre 0 et 1), présent seulement
    lorsqu'un reclasseur a été fourni. C'est lui qui portera le garde-fou de
    retrieval ; il vaut None en son absence.
    """

    id: UUID
    doc_id: str
    content: str
    metadata: dict = Field(default_factory=dict)
    score_rrf: float
    rang_dense: int | None = None
    rang_bm25: int | None = None
    score_rerank: float | None = None


class HybridRetriever:
    """Enchaîne les deux recherches, leur fusion et un reclassement facultatif.

    Les composants utilisés (embeddings, recherche par le sens, recherche par
    mots-clés, reclasseur) sont fournis en paramètres, non instanciés ici : le
    module reste testable sans base ni modèle. pipeline.py les raccordera depuis
    .env.

    k_par_source : nombre de morceaux demandés à chaque recherche avant fusion.
    Ce nombre dépasse le total final afin qu'un morceau mal classé par une
    recherche mais bien classé par l'autre puisse remonter.

    reranker : reclasseur facultatif. Fourni, il réordonne les meilleurs
    candidats de la fusion. Absent (None), l'ordre reste celui de la fusion.

    k_avant_rerank : nombre de candidats de la fusion soumis au reclasseur. Le
    cross-encoder traite chaque candidat séparément ; ce plafond limite son
    coût. Sans effet lorsque reranker vaut None.

    index_articles : retrouve un article par son numéro (BM25Index.article).
    Fourni avec un reclasseur, les articles cités par les meilleurs candidats
    sont ajoutés à ceux qu'il note (cf. N_SOURCES_RENVOIS). Sans effet sans
    reclasseur : un article ajouté n'a pas de rang dans la fusion.

    seuil_rerank : garde-fou étage 1. Fourni avec un reclasseur, la recherche
    ne renvoie rien lorsque le meilleur score de reclassement tombe sous ce
    seuil ; sinon les k meilleurs candidats sont renvoyés. Sans effet lorsque
    reranker vaut None (aucun score de reclassement à comparer).

    rerank_fenetres : un article long est noté aussi sur chacune de ses
    fenêtres et garde son meilleur score (cf. _fenetres_a_reclasser).

    rerank_meilleure_fenetre : un article long retrouvé par l'une de ses
    fenêtres (recherche par le sens) est noté aussi sur cette seule fenêtre,
    et garde son meilleur score. x013 (2026-11-12) : la règle de la caution
    (art. 8-1, car. 2 969 sur 3 567) restait invisible au reclasseur.

    garder_consensus : l'article classé 1er à la fois par la recherche par le
    sens et par la recherche par mots-clés reste parmi les k résultats, à la
    dernière place s'il en était sorti au reclassement. y040 (2026-11-13) :
    l'article 1383 J (zones de développement prioritaire), 1er des deux
    recherches, tombait au 9e rang derrière d'autres articles d'exonération
    notés presque autant (0,968 contre 0,993) ; la réponse appliquait la règle
    d'un autre régime.
    """

    def __init__(
        self,
        embeddings: _Embeddings,
        recherche_dense: _RechercheDense,
        recherche_sparse: _RechercheSparse,
        reranker: _Reranker | None = None,
        k_par_source: int = 20,
        k_rrf: int = 60,
        k_avant_rerank: int = 20,
        seuil_rerank: float | None = None,
        index_articles: _IndexArticles | None = None,
        rerank_fenetres: bool = False,
        rerank_meilleure_fenetre: bool = False,
        garder_consensus: bool = False,
    ):
        self._embeddings = embeddings
        self._dense = recherche_dense
        self._sparse = recherche_sparse
        self._reranker = reranker
        self._k_par_source = k_par_source
        self._k_rrf = k_rrf
        self._k_avant_rerank = k_avant_rerank
        self._seuil_rerank = seuil_rerank
        self._index_articles = index_articles
        self._rerank_fenetres = rerank_fenetres
        self._rerank_meilleure_fenetre = rerank_meilleure_fenetre
        self._garder_consensus = garder_consensus

    def search(
        self,
        query: str,
        k: int = 10,
        exclure: Callable[[str, dict], bool] | None = None,
        k_avant_rerank: int | None = None,
    ) -> list[RetrievalResult]:
        """Les k morceaux les mieux placés pour la question.

        L'ordre vient de la fusion RRF, ou du reclasseur lorsqu'il est fourni.
        Renvoie une liste vide lorsque les deux recherches ne renvoient rien.

        La question est cherchée telle quelle, ses sigles seulement développés
        (sigles.py). La reformuler avant la recherche
        (dans les mots de la loi, ou en passage de loi hypothétique « HyDE ») a
        été mesuré le 2026-10-03 et écarté : MRR 0,686 → 0,657 et 0,644, et une
        question hors corpus montait au-dessus du seuil de l'étage 1 (jusqu'à
        0,47) ; le passage hypothétique inventait en outre des chiffres.

        exclure(doc_id, metadata) écarte des candidats avant le reclasseur
        (textes qui ne s'appliquent pas à la situation, champ.py) ; chaque
        recherche va alors trois fois plus loin, pour que les places
        libérées reviennent aux autres textes.

        k_avant_rerank remplace, pour cette recherche seulement, le nombre de
        candidats soumis au reclasseur (recherches d'appoint moins coûteuses,
        decomposition.py).
        """
        # Sigles développés (« IFI » → « IFI (impôt sur la fortune
        # immobilière) ») pour les trois étapes : cf. sigles.py.
        query = developper_sigles(query)
        embedding_requete = self._embeddings.embed_query(query)
        profondeur = self._k_par_source * (3 if exclure else 1)
        resultats_denses = self._dense.search(embedding_requete, k=profondeur)
        resultats_sparses = self._sparse.search(query, k=profondeur)
        if exclure:
            resultats_denses = [r for r in resultats_denses if not exclure(r.doc_id, r.metadata)]
            resultats_sparses = [r for r in resultats_sparses if not exclure(r.doc_id, r.metadata)]

        # Un morceau peut provenir des deux recherches ; le contenu étant
        # identique, seule la première occurrence est conservée.
        par_id: dict[UUID, _ResultatRecherche] = {}
        for resultat in [*resultats_denses, *resultats_sparses]:
            par_id.setdefault(resultat.id, resultat)

        rang_dense = {r.id: i for i, r in enumerate(resultats_denses, start=1)}
        rang_bm25 = {r.id: i for i, r in enumerate(resultats_sparses, start=1)}

        scores = _scores_rrf([list(rang_dense), list(rang_bm25)], k=self._k_rrf)
        ids_ordonnes = sorted(scores, key=lambda i: scores[i], reverse=True)

        def _resultat(chunk_id: UUID, score_rerank: float | None = None) -> RetrievalResult:
            source = par_id[chunk_id]
            return RetrievalResult(
                id=chunk_id,
                doc_id=source.doc_id,
                content=source.content,
                metadata=source.metadata,
                score_rrf=scores[chunk_id],
                rang_dense=rang_dense.get(chunk_id),
                rang_bm25=rang_bm25.get(chunk_id),
                score_rerank=score_rerank,
            )

        if self._reranker is None:
            return [_resultat(chunk_id) for chunk_id in ids_ordonnes[:k]]

        # Seuls les meilleurs candidats de la fusion sont soumis au reclasseur ;
        # leur ordre final est celui qu'il renvoie, pas celui de la fusion.
        candidats = ids_ordonnes[: k_avant_rerank or self._k_avant_rerank]
        for article in self._articles_cites(candidats, par_id):
            if exclure and exclure(article.doc_id, article.metadata):
                continue
            candidats.append(article.id)
            par_id[article.id] = article
            scores[article.id] = 0.0
        # Chaque texte noté renvoie à son candidat (position dans candidats) :
        # l'article entier, puis ses fenêtres si rerank_fenetres.
        textes: list[str] = []
        proprietaires: list[int] = []
        # Retenue soustraite au score de chaque texte (MARGE_FENETRE pour la
        # meilleure fenêtre, 0 sinon).
        retenues: list[float] = []
        for position, chunk_id in enumerate(candidats):
            source = par_id[chunk_id]
            a_noter = [_texte_a_reclasser(source)]
            retenue = [0.0]
            if self._rerank_fenetres:
                a_noter += _fenetres_a_reclasser(source)
            elif self._rerank_meilleure_fenetre:
                fenetre = _meilleure_fenetre_a_reclasser(source)
                a_noter += fenetre
                retenue += [MARGE_FENETRE] * len(fenetre)
            textes += a_noter
            proprietaires += [position] * len(a_noter)
            retenues += retenue + [0.0] * (len(a_noter) - len(retenue))
        meilleurs: dict[int, float] = {}
        for indice, score in self._reranker.rerank(query, textes):
            position = proprietaires[indice]
            note = score - retenues[indice]
            meilleurs[position] = max(note, meilleurs.get(position, note))
        classement = sorted(meilleurs.items(), key=lambda paire: paire[1], reverse=True)

        # Garde-fou étage 1 : si même le meilleur candidat est sous le seuil,
        # rien de pertinent n'a été trouvé, refus (résultats vides) plutôt
        # qu'un appel de génération inutile. Le seuil juge la recherche dans
        # son ensemble, pas chaque article : écarter aussi les articles
        # suivants sous le seuil privait le LLM de l'article qui répond
        # (mesuré le 2026-10-03 : q26, l'article 3 de la loi Hoguet noté
        # 0,27 derrière un article à 0,46 ; q12, l'article 10 « trois ans »
        # écarté, seul l'article 11 transmis, d'où la réponse fausse « un an »).
        meilleur = max((score for _, score in classement), default=None)
        if self._seuil_rerank is not None and (meilleur is None or meilleur < self._seuil_rerank):
            return []

        retenus = classement[:k]
        if self._garder_consensus and k > 0:
            consensus = next(
                (
                    paire for paire in classement[k:]
                    if rang_dense.get(candidats[paire[0]]) == 1
                    and rang_bm25.get(candidats[paire[0]]) == 1
                ),
                None,
            )
            if consensus is not None:
                retenus = retenus[: k - 1] + [consensus]
        return [_resultat(candidats[indice], score_rerank=score) for indice, score in retenus]

    def _articles_cites(
        self, candidats: list[UUID], par_id: dict[UUID, _ResultatRecherche]
    ) -> list[_ResultatRecherche]:
        """Articles cités par les premiers candidats, absents des candidats,
        dans l'ordre des renvois et dans la limite de N_MAX_RENVOIS."""
        if self._index_articles is None:
            return []
        ajoutes: list[_ResultatRecherche] = []
        deja = set(candidats)
        for chunk_id in candidats[:N_SOURCES_RENVOIS]:
            source = par_id[chunk_id]
            for famille, numero in articles_cites(source.content, famille_document(source.doc_id)):
                article = self._index_articles.article(famille, numero)
                if article is None or article.id in deja:
                    continue
                if len(ajoutes) == N_MAX_RENVOIS:
                    return ajoutes
                ajoutes.append(article)
                deja.add(article.id)
        return ajoutes
