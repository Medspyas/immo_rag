"""Appels LLM à réponse courte (qualification, sous-question, décomposition).

Groq réserve d'avance, sur le quota de jetons de sortie par minute, le
plafond de réponse demandé (max_tokens), même si la réponse est bien plus
courte. qwen3.8-27b n'a que 1 000 jetons de sortie par minute : avec 1 000
réservés par appel, un deuxième appel dans la minute attend que le quota se
reconstitue (~11 s par appel sur s01, 2026-12-06) ou passe en silence au
modèle de relais (gpt-oss) : dans le cache de l'éval, qwen n'avait lui-même
répondu qu'à 34 % des qualifications et 65 % des décompositions.

Ces réponses sont courtes : 928 caractères au plus (≈ 300 jetons) sur 852
réponses gardées en cache. Analogie : réserver une table pour 2 au lieu de
10 laisse de la place aux clients suivants.
"""

from __future__ import annotations

# Plafond de réponse des appels courts : la plus longue réponse observée
# (≈ 300 jetons) avec une marge.
MAX_TOKENS_COURT = 400


def generer_court(llm, consigne: str, question: str) -> str:
    """Appel dont la réponse attendue est courte : le modèle réserve
    MAX_TOKENS_COURT s'il sait le faire (méthode generer_court), sinon appel
    habituel (doublures de test, autres fournisseurs)."""
    methode = getattr(type(llm), "generer_court", None)
    if methode is None:
        return llm.generer(consigne, question)
    return llm.generer_court(consigne, question)


def generer_court_sans_relais(llm, consigne: str, question: str) -> str:
    """Appel court qui ne doit pas changer de modèle : le modèle de tête d'une
    cascade attend sa limite par minute au lieu de passer au relais.

    Qualification de la situation (s12, 2026-12-08) : mesurée avec qwen
    seulement ; relayée en silence à gpt-oss-20b quand la réécriture avait vidé
    le quota de qwen, elle lisait « ma résidence secondaire » comme « inconnu »
    (mauvais chemin, refus). Attendre qwen pour tout le bloc champ portait s01
    de 37 à 125 s : seule cette décision attend, les rédactions gardent le
    relais (vérifiées ensuite par les garde-fous)."""
    methode = getattr(type(llm), "generer_court_sans_relais", None)
    if methode is None:
        return generer_court(llm, consigne, question)
    return llm.generer_court_sans_relais(consigne, question)
