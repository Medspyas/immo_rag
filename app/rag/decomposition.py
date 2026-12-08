"""Décomposition d'une question en points de droit, cherchés en plus d'elle.

Une question de situation mêle souvent plusieurs points de droit (« un coloc
est parti, le proprio dit que lui et son garant doivent encore payer » :
solidarité du colocataire sortant ET de sa caution). Cherchée telle quelle,
elle ne retrouve que l'article le plus proche de ses mots ; les autres points
restent sans texte, et la réponse est refusée ou incomplète.

Méthode (décomposition alignée sur les textes, DaR, arXiv 2605.24454) : un
LLM liste les points de droit que la réponse doit trancher, chacun en
question juridique autonome dans les termes des textes ; chacune est
cherchée, et ses articles sont AJOUTÉS après ceux de la question posée,
jamais à leur place. Analogie : avant d'aller en bibliothèque, on écrit sur
une fiche les deux ou trois questions précises à vérifier, et on ramène les
livres de chacune en plus de ceux trouvés pour la question d'origine.

Mesuré en local (eval/reculs.py, 522 questions de 9 jeux, 2026-11-29) :
points de droit des questions-situations 14 → 18/21 (s02 art. 8-1, s07
art. 7, s08 art. 150 U et 150 VC) ; bon article retrouvé pour 9 autres
questions (q23, y026, m13, m26, l21, l36, v099, t15, t27) ; aucun bon
article perdu, aucune question hors corpus qui passe l'étage 1.

Coût : un appel LLM court par question, et une recherche par sous-question.
Ces recherches d'appoint soumettent 10 candidats au reclasseur au lieu de 40
(settings.k_avant_rerank_sous_questions) : le reclasseur sur processeur
domine le temps de réponse. Passages notés : +55 % (environ 22 s → 33 s sur
processeur), contre ×3 avec 40 candidats.
"""
from __future__ import annotations

import json
import logging

from app.rag.appels import generer_court

logger = logging.getLogger(__name__)

CONSIGNE_DECOMPOSITION = """Tu prépares une recherche dans des textes de loi français. On te donne la \
question d'un utilisateur sur sa situation.

Liste les points de droit (1 à 3) que la réponse doit trancher. Pour chacun, écris UNE \
question juridique autonome et générale, avec les termes des textes de loi (« bailleur », \
« locataire », « copropriétaire », « syndicat des copropriétaires », « plus-value », \
« dépôt de garantie »…), sans les détails personnels (prénoms, liens de famille, dates).
- N'ajoute aucun numéro d'article, aucun nom de loi ou de code.
- Ne réponds pas à la question.

Réponds UNIQUEMENT par ce JSON : {"questions": ["...", "..."]}"""

SOUS_QUESTIONS_MAX = 3


def decomposer(question: str, llm) -> list[str]:
    """Les points de droit de la question, en questions autonomes (au plus
    SOUS_QUESTIONS_MAX) ; liste vide si la réponse du modèle est illisible
    (la recherche de la question posée reste alors seule)."""
    from app.rag.langage_courant import QUESTION_MAX_CARACTERES

    try:
        brut = json.loads(generer_court(llm, CONSIGNE_DECOMPOSITION, question)).get("questions", [])
    except Exception:  # repli : recherche de la question posée seule
        logger.warning("Décomposition de la question impossible", exc_info=True)
        return []
    if not isinstance(brut, list):
        return []
    vues = {question.strip().casefold()}
    gardees: list[str] = []
    for texte in brut:
        if not isinstance(texte, str):
            continue
        texte = texte.strip()
        if not texte or len(texte) > QUESTION_MAX_CARACTERES or texte.casefold() in vues:
            continue
        vues.add(texte.casefold())
        gardees.append(texte)
    return gardees[:SOUS_QUESTIONS_MAX]


def ajouter_sous_questions(resultats: list, autres: list[list], k: int) -> list:
    """Les résultats de la question posée, inchangés et en tête, suivis d'au
    plus k articles nouveaux venus des sous-questions, les mieux notés par le
    reclasseur d'abord.

    En tête et inchangés : le rédacteur voit d'abord exactement ce qu'il
    voyait sans décomposition (l'ordre compte, le bloc d'articles s'arrête au
    budget de caractères, generator._bloc_articles)."""

    def cle(r) -> tuple:
        article = r.metadata.get("article")
        return (r.doc_id, str(article)) if article else (r.id,)

    deja = {cle(r) for r in resultats}
    nouveaux: dict[tuple, object] = {}
    for liste in autres:
        for r in liste:
            c = cle(r)
            if c in deja:
                continue
            meilleur = nouveaux.get(c)
            if meilleur is None or (r.score_rerank or 0.0) > (meilleur.score_rerank or 0.0):
                nouveaux[c] = r
    ajoutes = sorted(nouveaux.values(), key=lambda r: r.score_rerank or 0.0, reverse=True)
    # Classer tous les articles par note du reclasseur (en gardant le premier
    # en tête) mettait l'article 9 de m13 en 2e place, mais faisait reculer le
    # bon article de 44 questions sur 522 (m35 9e → 14e, l20 2e → 7e,
    # eval/reculs.py, 2026-11-29) : écarté.
    # Variante plus étroite (seul le meilleur article des sous-questions en
    # 2e place s'il dépasse le 1er d'origine) : 24 questions perdent un rang
    # et l'art. 9 de m13 reste 8e (2026-12-01) : écartée aussi.
    return list(resultats) + ajoutes[:k]
