"""Kimi (Moonshot), second juge de la conclusion.

Payant, sur un crédit prépayé : exception à la règle « 100 % gratuit »,
décidée par l'utilisateur le 2026-12-13. Seul juge mesuré fiable sur les
conclusions fausses tirées de citations exactes (v103, v168, t05 : 3/3,
eval/mesurer_conclusion.py, 2026-12-03), là où les modèles gratuits de Groq
échouaient (vote du 120b : 0/3). Il ne rédige rien et ne remplace aucun
autre juge. Sans clé (KIMI_API_KEY), aucun second juge : la réponse
garde les seuls garde-fous gratuits.

Même contrat que les LLM du produit (generator.LLM).
"""
from __future__ import annotations

import time

import httpx

from app.config import Settings
from app.rag.generator import LLM, ModeleIndisponible

KIMI_URL = "https://api.moonshot.ai/v1/chat/completions"
KIMI_MODELE = "kimi-k3"
# Raisonnement coupé (2026-12-19) : avec lui, 15 à 55 s par relecture (47 s
# sur le 2e tour « fonds de commerce », moitié du temps de réponse) ; sans
# lui, 3 à 10 s. Verdicts mesurés sans raisonnement : 7/7 fausses attrapées
# (v103, v168, t05 ; z032, z047, z056, z060 sur 2 tirages), 3 justes
# signalées sur 36 au lieu de 7 (aucune nouvelle). z014 passe dans les deux
# modes. Réponse JSON courte : 150 à 400 jetons.
KIMI_RAISONNEMENT = {"type": "disabled"}
KIMI_MAX_TOKENS = 4096
KIMI_MAX_ESSAIS = 3
KIMI_ATTENTE_SECONDES = 10


class KimiLLM(LLM):
    """Appel HTTP direct à l'API Moonshot (même forme que celle d'OpenAI).

    Les jetons consommés sont cumulés dans `jetons` pour suivre la dépense
    du crédit. client et dormir sont remplaçables dans les tests."""

    def __init__(self, api_key: str, model: str = KIMI_MODELE, client=None, dormir=None):
        self._client = client or httpx.Client(timeout=300.0)
        self._cle = api_key
        self._model = model
        self._dormir = dormir or time.sleep
        self.nom = f"kimi/{model}"
        self.jetons = 0

    def generer(self, consigne: str, question: str) -> str:
        corps = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": consigne},
                {"role": "user", "content": question},
            ],
            "response_format": {"type": "json_object"},
            "thinking": KIMI_RAISONNEMENT,
            "max_tokens": KIMI_MAX_TOKENS,
        }
        for essai in range(KIMI_MAX_ESSAIS + 1):
            try:
                reponse = self._client.post(
                    KIMI_URL, json=corps, headers={"Authorization": f"Bearer {self._cle}"}
                )
            except httpx.HTTPError as exc:
                raise ModeleIndisponible(f"{self.nom} : {exc}") from exc
            # 429 : débit dépassé ; 5xx : panne passagère.
            passager = reponse.status_code == 429 or reponse.status_code >= 500
            if passager and essai < KIMI_MAX_ESSAIS:
                self._dormir(KIMI_ATTENTE_SECONDES)
                continue
            if reponse.status_code != 200:
                raise ModeleIndisponible(f"{self.nom} : {reponse.status_code} {reponse.text[:200]}")
            donnees = reponse.json()
            self.jetons += donnees.get("usage", {}).get("total_tokens", 0)
            return donnees["choices"][0]["message"]["content"]
        raise ModeleIndisponible(f"{self.nom} : aucun essai")


def get_second_juge(settings: Settings) -> KimiLLM | None:
    """Second juge de la conclusion, ou None sans clé ou si coupé."""
    if not settings.second_juge_conclusion or not settings.kimi_api_key:
        return None
    return KimiLLM(settings.kimi_api_key)
