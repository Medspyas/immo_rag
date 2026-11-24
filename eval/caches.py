"""Caches disque des mesures : une remesure ne recalcule que ce qui a changé.

Profil du 2026-11-17 : 92 % du temps d'une recherche est le reclasseur
(~2 s par question sur carte graphique), et une passe de bout en bout attend
surtout Groq. Or, pour un même texte, ces deux étapes donnent la même sortie :
- le reclasseur est déterministe : même question + même passage → même note ;
- les LLM sont appelés à température 0 ; la sortie peut varier légèrement
  d'un appel à l'autre, et c'est justement ce bruit qu'une comparaison avant /
  après doit écarter.

Après une modification du code, seules les paires (question, passage) et les
messages LLM réellement nouveaux sont calculés ; tout le reste est relu. Les
chiffres d'une remesure sont donc identiques à un calcul complet pour le
reclasseur, et figés pour les LLM (même rédaction, même verdict du juge tant
que le message envoyé n'a pas changé).

Réservé à l'évaluation : la production n'utilise jamais ces caches.
Clé = modèle + textes exacts : changer de modèle ou de consigne invalide
naturellement les entrées concernées. `--sans-cache` dans les scripts pour
forcer un calcul complet (mesurer la variabilité du juge, par exemple).

Contenu du fichier :
- RerankerEnCache : reclasseur dont les notes sont gardées par paire.
- LLMEnCache : modèle de langage dont les réponses sont gardées par message.
- envelopper_llm : met en cache un LLM optionnel (None reste None).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

from app.rag.reranker import RerankProvider

FICHIER = Path(__file__).resolve().parent.parent / ".cache" / "eval_cache.sqlite"


def _cle(*parties: str) -> str:
    return hashlib.sha256("\x00".join(parties).encode("utf-8")).hexdigest()


class _Base:
    """Table clé → valeur dans un fichier SQLite partagé entre les scripts."""

    def __init__(self, table: str, fichier: Path = FICHIER):
        fichier.parent.mkdir(exist_ok=True)
        self._conn = sqlite3.connect(fichier, check_same_thread=False)
        self._verrou = threading.Lock()
        self._table = table
        with self._verrou:
            self._conn.execute(f"CREATE TABLE IF NOT EXISTS {table} (cle TEXT PRIMARY KEY, valeur)")
            self._conn.commit()

    def lire(self, cles: list[str]) -> dict:
        trouves = {}
        with self._verrou:
            for debut in range(0, len(cles), 500):
                lot = cles[debut : debut + 500]
                marques = ",".join("?" * len(lot))
                for cle, valeur in self._conn.execute(
                    f"SELECT cle, valeur FROM {self._table} WHERE cle IN ({marques})", lot
                ):
                    trouves[cle] = valeur
        return trouves

    def ecrire(self, paires: dict) -> None:
        with self._verrou:
            self._conn.executemany(
                f"INSERT OR REPLACE INTO {self._table} (cle, valeur) VALUES (?, ?)", paires.items()
            )
            self._conn.commit()


class RerankerEnCache(RerankProvider):
    """Note chaque paire (question, passage) une seule fois, toutes passes confondues."""

    def __init__(self, interne: RerankProvider, nom_modele: str, fichier: Path = FICHIER):
        self._interne = interne
        self._nom = nom_modele
        self._base = _Base("rerank", fichier)
        self.calcules = 0
        self.relus = 0

    def rerank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        if not documents:
            return []
        cles = [_cle(self._nom, query, d) for d in documents]
        connus = self._base.lire(cles)
        manquants = [i for i, c in enumerate(cles) if c not in connus]
        if manquants:
            notes = self._interne.rerank(query, [documents[i] for i in manquants])
            nouveaux = {cles[manquants[j]]: score for j, score in notes}
            self._base.ecrire(nouveaux)
            connus.update(nouveaux)
        self.calcules += len(manquants)
        self.relus += len(documents) - len(manquants)
        scores = [connus[c] for c in cles]
        ordre = sorted(range(len(documents)), key=lambda i: scores[i], reverse=True)
        return [(i, scores[i]) for i in ordre]


class LLMEnCache:
    """Réponse brute gardée par (modèle, consigne, message). Les erreurs
    (quota, JSON invalide) ne sont jamais gardées : l'appel sera retenté."""

    def __init__(self, interne, fichier: Path = FICHIER):
        self._interne = interne
        self._base = _Base("llm", fichier)
        self.appels = 0
        self.relus = 0

    def generer(self, consigne: str, question: str) -> str:
        cle = _cle(_nom_llm(self._interne), consigne, question)
        connu = self._base.lire([cle])
        historique = getattr(self._interne, "historique", None)
        if cle in connu:
            valeur = json.loads(connu[cle])
            # Une cascade note le modèle qui a répondu (run_eval le trace).
            if historique is not None and valeur.get("modele"):
                historique.append(valeur["modele"])
            self.relus += 1
            return valeur["brut"]
        avant = len(historique) if historique is not None else 0
        brut = self._interne.generer(consigne, question)
        modele = historique[-1] if historique and len(historique) > avant else None
        self._base.ecrire({cle: json.dumps({"brut": brut, "modele": modele}, ensure_ascii=False)})
        self.appels += 1
        return brut

    def __getattr__(self, nom):
        # nom, historique, max_tokens… : ceux du modèle enveloppé.
        return getattr(self._interne, nom)


def reclasseur_eval(settings, cache: bool = True) -> RerankProvider:
    """Le reclasseur de la configuration, mis en cache sauf demande contraire.
    Le moteur (local / onnx) fait partie de la clé : ses notes peuvent
    différer à la dernière décimale."""
    from app.rag.reranker import get_rerank_provider

    reclasseur = get_rerank_provider(settings)
    if not cache:
        return reclasseur
    nom = f"{settings.rerank_provider}|{settings.rerank_model}|{settings.rerank_max_length}"
    return RerankerEnCache(reclasseur, nom)


def _nom_llm(llm) -> str:
    """Nom du modèle, ou de la suite de modèles d'une cascade."""
    nom = getattr(llm, "nom", None)
    if nom:
        return str(nom)
    modeles = getattr(llm, "_modeles", None)
    if modeles:
        return "cascade:" + "+".join(_nom_llm(m) for m in modeles)
    return type(llm).__name__


def envelopper_llm(llm):
    return None if llm is None else LLMEnCache(llm)
