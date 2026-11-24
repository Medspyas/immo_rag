"""Limite du nombre de questions (protection du quota Groq gratuit).

Chaque question coûte plusieurs appels au LLM : sans limite, un robot qui
envoie des centaines de questions épuise le quota du jour en quelques
minutes, et le site ne répond plus à personne.

Principe de la « fenêtre glissante » : on garde l'heure des dernières
questions ; celles plus vieilles que la fenêtre (une minute, un jour) sont
oubliées ; s'il en reste déjà le maximum, la nouvelle est refusée. Le compte
est tenu en mémoire : il repart à zéro au redémarrage du serveur, ce qui
suffit pour un seul serveur.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable


class FenetreGlissante:
    """Au plus `maximum` passages par clé sur `duree` secondes.

    La clé est l'adresse du visiteur (limite par personne) ou une clé fixe
    (limite pour tout le site). `horloge` est remplaçable dans les tests."""

    def __init__(self, duree: float, horloge: Callable[[], float] = time.monotonic):
        self.duree = duree
        self._horloge = horloge
        self._passages: dict[str, deque[float]] = {}
        # FastAPI sert les routes synchrones dans plusieurs fils d'exécution.
        self._verrou = threading.Lock()

    def attente(self, cle: str, maximum: int) -> float:
        """0 si le passage est accepté (et compté) ; sinon secondes à attendre
        avant le prochain passage possible. `maximum` à 0 : pas de limite."""
        if maximum <= 0:
            return 0.0
        maintenant = self._horloge()
        with self._verrou:
            passages = self._passages.setdefault(cle, deque())
            while passages and passages[0] <= maintenant - self.duree:
                passages.popleft()
            if len(passages) >= maximum:
                return passages[0] + self.duree - maintenant
            passages.append(maintenant)
            # Clés sans passage récent retirées : la mémoire ne grossit pas
            # avec le nombre de visiteurs passés.
            if len(self._passages) > 10_000:
                for k in [k for k, d in self._passages.items() if not d]:
                    del self._passages[k]
            return 0.0

    def vider(self) -> None:
        """Oublie tous les passages (tests)."""
        with self._verrou:
            self._passages.clear()
