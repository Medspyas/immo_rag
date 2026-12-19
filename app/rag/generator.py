"""Génération de la réponse à partir des articles récupérés.

La recherche (retriever.py) fournit une liste d'articles jugés pertinents pour
la question. Ce module demande à un modèle de langage de rédiger une réponse
en français, structurée, fondée uniquement sur ces articles, et de citer pour
chaque affirmation le passage exact qui la soutient.

Trois garde-fous encadrent cette génération (cf. CLAUDE.md) :
  - étage 1 (retrieval, dans retriever.py) : hors du périmètre de ce fichier ;
  - le modèle doit lui-même refuser si les articles ne contiennent pas de quoi
    répondre, plutôt que de compléter avec des connaissances extérieures ;
  - étage 2 (verifier_citations) : chaque passage cité est vérifié contre le
    texte réel de l'article — une citation qu'on ne retrouve pas dans une
    source réellement récupérée invalide la réponse, qui bascule en refus ;
  - étage 2, suite (verifier_fidelite) : même une citation authentique ne
    garantit pas que le texte rédigé par le LLM colle à ce qu'elle dit (le
    LLM peut broder à côté). La réponse est décomposée en affirmations, et
    chacune est confrontée aux articles cités par un modèle NLI, avec repli
    sur un juge LLM pour les cas où le score NLI seul ne tranche pas.

Contenu du fichier :
- Citation : un passage d'article invoqué à l'appui de la réponse.
- ReponseGeneree : la réponse rédigée, ou un refus motivé, avec ses citations.
- LLM : contrat commun aux fournisseurs de modèle de langage.
- GroqLLM : implémentation Groq (gratuite, par défaut).
- ModeleIndisponible : erreur d'un modèle saturé ou momentanément en panne.
- LLMEnCascade : passe au modèle suivant quand le premier est saturé.
- get_llm : sélectionne l'implémentation selon .env.
- generer_reponse : construit la consigne, appelle le modèle, lit sa réponse.
- verifier_citations : confronte chaque passage cité au texte des articles.
- verifier_fidelite : confronte chaque affirmation de la réponse aux articles
  cités, via un modèle NLI (garde-fou étage 2).
"""
from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from abc import ABC, abstractmethod
from contextvars import ContextVar
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import pairwise
from typing import Protocol

from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.rag.appels import MAX_TOKENS_COURT, generer_court
from app.rag.bm25_index import tokeniser_fr
from app.rag.champ import consigne_champ, glose_article
from app.rag.nli import ScoreNLI

logger = logging.getLogger(__name__)

# Écartées le 2026-10-29 (jeu de test figé, 19 questions) : deux règles contre
# les refus à tort (« un article qui interdit répond à « peut-on ? » », « ne
# refuse pas pour une différence de vocabulaire »). Le rédacteur répondait
# davantage, mais faux : t14 (procurations données et non reçues) et t15
# (copropriétaire majoritaire « décide seul ») acceptées à tort.
CONSIGNE ="""Tu es un assistant documentaire pour des professionnels de l'immobilier \
(agents, gestionnaires, syndics). Tu réponds à des questions de réglementation.

Règles impératives :
- Réponds UNIQUEMENT à partir des articles fournis ci-dessous. N'utilise aucune \
connaissance extérieure, même si tu penses la connaître.
- Si les articles ne permettent pas de répondre, refuse : il vaut mieux ne pas \
répondre qu'inventer, dans un domaine réglementé.
- Réponds à la question posée, pas à une question voisine. Si elle demande une \
information précise (une durée, un délai, un montant, un taux, un seuil, une \
majorité) et qu'aucun article ne la donne, refuse, même si les articles \
traitent du même sujet.
- Pour nommer la loi ou le code, reprends la ligne « Texte » de l'article, \
jamais un autre nom.
- Un article signalé « ABROGÉ » ne doit pas être présenté comme le droit en vigueur.
- La ligne « Situé dans » indique le régime auquel un article s'applique \
(par exemple les logements meublés, ou le bail mobilité). Une règle propre à \
un régime particulier ne doit jamais être présentée comme la règle générale : \
précise toujours le régime concerné, et donne d'abord la règle générale \
lorsqu'un article la fournit.
- La ligne « Champ d'application » borne un article à l'application d'un autre \
texte (par exemple une déduction fiscale) : ne présente pas sa règle comme celle \
d'un autre sujet, et nomme ce cadre dans la réponse.
- N'affirme pas qu'une règle ou une exception est la seule (« uniquement », \
« seulement ») si l'article ne le dit pas : d'autres textes peuvent en prévoir.
- Ne transforme pas une règle de calcul en égalité (« est égale à ») : \
garde le verbe de l'article (« établie d'après », « sous déduction de »).
- Réponds en français, dans une langue claire, en structurant la réponse quand \
c'est utile (cas, étapes, conditions).
- Pour chaque affirmation, cite le passage EXACT qui la fonde : recopie mot pour \
mot une phrase ou une portion de phrase de l'article, pas l'article entier.
- Une citation contient UNE seule phrase ou UN seul élément de liste, sans rien \
retirer au milieu. Pour appuyer une liste, fais une citation par élément, ou \
cite seulement la phrase qui introduit la liste.

Réponds au format JSON, sans texte autour :
{"refus": false, "reponse": "<ta réponse en français>", "citations": [{"doc_id": \
"<identifiant du document>", "article": "<numéro>", "passage": "<phrase exacte \
recopiée de l'article>"}]}

En cas de refus :
{"refus": true, "motif": "<raison courte>", "reponse": "", "citations": []}"""


class Citation(BaseModel):
    """Un passage d'article cité à l'appui de la réponse.

    passage est censé être recopié mot pour mot depuis l'article ; l'étape de
    vérification confirmera ou non cette correspondance.
    """

    doc_id: str
    article: str
    passage: str


class OptionPrecision(BaseModel):
    """Un choix proposé à l'utilisateur et la question complète envoyée s'il
    le retient."""

    libelle: str
    question: str


class Precision(BaseModel):
    """Question posée à l'utilisateur quand la réponse dépend d'un fait que sa
    question ne donne pas (« fonds de commerce ou murs ? »)."""

    question: str
    options: list[OptionPrecision]


class ReponseGeneree(BaseModel):
    """Le résultat de la génération.

    refus vaut True lorsque le modèle estime que les articles ne permettent pas
    de répondre ; motif en donne alors la raison et reponse reste vide. Sinon,
    reponse contient le texte rédigé et citations la liste des passages
    invoqués.

    question_comprise : la question réellement traitée, quand une question de
    suivi a été réécrite à partir de la conversation (suivi.py) ; None sinon.
    Affichée à l'utilisateur, qui voit ainsi comment sa question a été lue.
    """

    refus: bool
    motif: str | None = None
    reponse: str = ""
    citations: list[Citation] = Field(default_factory=list)
    question_comprise: str | None = None
    # Refus remplacé par une demande de précision à choix fermés (precision.py).
    precision: Precision | None = None


class _ResultatRecherche(Protocol):
    """Partie d'un résultat de recherche utilisée ici : le texte de l'article et
    ses repères."""

    doc_id: str
    content: str
    metadata: dict


# Nombre de nouvelles tentatives du client Groq sur erreur temporaire (limite
# de débit 429, surcharge 5xx). Partagé avec contextualizer.py.
GROQ_MAX_ESSAIS = 6


class LLM(ABC):
    """Contrat commun aux fournisseurs de modèle de langage."""

    @abstractmethod
    def generer(self, consigne: str, question: str) -> str:
        """Renvoie la réponse brute du modèle (chaîne JSON attendue)."""


# Plafond de réponse réservé par appel. Groq refuse d'avance (429 « Request
# too large ») une requête dont max_tokens dépasse la limite de tokens de
# sortie par minute du modèle : qwen3.8-27b plafonne à 1000 (vérifié le
# 2026-11-12 : 1024 refusé à chaque appel, 1000 accepté). Sans ce réglage,
# chaque appel à qwen passait en silence au modèle de relais.
MAX_TOKENS_REPONSE = 1024
_MAX_TOKENS_PAR_MODELE = {"qwen/qwen3.8-27b": 1000}


class GroqLLM(LLM):
    """Implémentation Groq : gratuite, retenue par défaut."""

    def __init__(self, api_key: str, model: str, max_essais: int = GROQ_MAX_ESSAIS):
        from groq import Groq

        # Le forfait gratuit Groq plafonne les tokens par minute : deux appels
        # rapprochés (rédaction puis juge de repli) peuvent le dépasser
        # (429, constaté le 2026-09-24). Le client réessaie alors après
        # l'attente indiquée par Groq ; 2 essais par défaut ne suffisaient pas.
        # Dans une cascade (LLMEnCascade), max_essais=0 : un modèle saturé
        # passe la main au suivant au lieu d'attendre.
        self._client = Groq(api_key=api_key, max_retries=max_essais)
        self._model = model
        self.nom = model
        self.max_tokens = _MAX_TOKENS_PAR_MODELE.get(model, MAX_TOKENS_REPONSE)
        # Effort de raisonnement envoyé à Groq (cf. _appeler).
        self.raisonnement = "low"

    def generer(self, consigne: str, question: str) -> str:
        return self._generer(consigne, question, self.max_tokens)

    def generer_court(self, consigne: str, question: str) -> str:
        """Réponse courte attendue : moins de jetons réservés sur le quota de
        sortie par minute (cf. appels.py). Seulement sans raisonnement : un
        modèle qui raisonne (gpt-oss, « low ») prend son raisonnement sur ce
        plafond, et un plafond réduit lui laisserait un JSON vide."""
        if self.raisonnement != "none":
            return self.generer(consigne, question)
        return self._generer(consigne, question, min(self.max_tokens, MAX_TOKENS_COURT))

    def _generer(self, consigne: str, question: str, max_tokens: int) -> str:
        from groq import (
            APIConnectionError,
            APIStatusError,
            InternalServerError,
            RateLimitError,
        )

        try:
            return self._appeler(consigne, question, max_tokens)
        except RateLimitError as exc:
            # Groq signale le plafond journalier (« tokens per day (TPD) »,
            # « requests per day ») par le même code 429 que le plafond par
            # minute : seul le message les distingue.
            if "per day" in str(exc):
                raise QuotaJournalierEpuise(f"{self._model} : {exc}") from exc
            raise ModeleIndisponible(f"{self._model} : {exc}") from exc
        except (InternalServerError, APIConnectionError) as exc:
            raise ModeleIndisponible(f"{self._model} : {exc}") from exc
        except APIStatusError as exc:
            # 413 : une seule requête dépasse le plafond de tokens par minute du
            # modèle. Un autre modèle de la cascade peut l'accepter ; sinon
            # l'API répond 503 plutôt que de planter.
            if exc.status_code == 413:
                raise ModeleIndisponible(f"{self._model} : {exc}") from exc
            # 400 json_validate_failed : le modèle n'a pas produit de JSON
            # valide (sortie vide, constaté sur le juge, 2026-10-06). Un autre
            # modèle de la cascade peut réussir ; sinon l'API répond 503.
            if exc.status_code == 400 and "json_validate_failed" in str(exc):
                # JSON coupé au plafond de sortie (« max completion tokens
                # reached ») : un second essai avec un plafond doublé. vh13
                # (2026-12-12) : le 20b puis le 120b coupés deux fois sur des
                # tableaux de plafonds, l'API aurait répondu 503.
                if "max completion tokens" in str(exc) and max_tokens < 2 * self.max_tokens:
                    return self._generer(consigne, question, 2 * self.max_tokens)
                raise ModeleIndisponible(f"{self._model} : {exc}") from exc
            raise

    def _appeler(self, consigne: str, question: str, max_tokens: int | None = None) -> str:
        reponse = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": consigne},
                {"role": "user", "content": question},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
            max_tokens=max_tokens or self.max_tokens,
            # openai/gpt-oss-20b (modèle par défaut) raisonne avant de répondre ;
            # ce raisonnement consomme max_tokens en priorité. Sans ce réglage,
            # un raisonnement long épuise le budget avant d'atteindre la
            # réponse JSON, qui arrive vide (constaté en conditions réelles,
            # 2026-09-21, sur le juge de repli de verifier_fidelite — même
            # cause que dans contextualizer.py, corrigée là le 2026-09-18).
            reasoning_effort=self.raisonnement,
        )
        # Temps passé chez Groq et jetons produits (journal de la cascade) :
        # la différence avec la durée mesurée de l'appel est l'attente.
        usage = getattr(reponse, "usage", None)
        self.dernier_usage = {
            "jetons_sortie": getattr(usage, "completion_tokens", None),
            "duree_groq": getattr(usage, "total_time", None),
            # « length » : réponse coupée au plafond max_tokens.
            "fin": getattr(reponse.choices[0], "finish_reason", None),
        }
        return reponse.choices[0].message.content


class ModeleIndisponible(Exception):
    """Le modèle ne peut pas répondre maintenant : quota atteint, surcharge ou
    coupure réseau. Un autre modèle peut prendre le relais."""


class QuotaJournalierEpuise(ModeleIndisponible):
    """Le quota du jour du modèle est consommé : attendre quelques secondes
    n'y change rien, il ne répondra plus avant des heures."""


def _raison(exc: Exception) -> str:
    """Code d'erreur Groq d'un refus, pour le journal de la cascade."""
    texte = str(exc)
    for code in ("413", "429", "json_validate_failed", "400", "500", "503"):
        if code in texte:
            return code
    return type(exc.__cause__ or exc).__name__


class LLMEnCascade(LLM):
    """Répartit les appels sur plusieurs modèles pour contourner le quota.

    Le forfait gratuit Groq plafonne chaque modèle séparément (8000 tokens par
    minute chacun, vérifié le 2026-09-29 sur les compteurs renvoyés par Groq).
    Un modèle saturé renvoie aussitôt ModeleIndisponible et l'appel passe au
    suivant, sans attente. Si tous sont saturés, un modèle de
    `derniers_recours` (même modèle, mais qui attend la fin de la limite puis
    réessaie) répond : celui du premier modèle dont le quota du jour n'est pas
    épuisé. Attendre un modèle épuisé pour la journée bloquait l'appel puis
    échouait, alors qu'un autre modèle pouvait répondre (constaté le
    2026-10-03 : quota journalier du juge gpt-oss-120b consommé).
    """

    def __init__(self, modeles: list[LLM], derniers_recours: list[LLM]):
        if len(modeles) != len(derniers_recours):
            raise ValueError("un dernier recours par modèle de la cascade")
        self._modeles = modeles
        self._derniers_recours = derniers_recours
        # Modèles qui ont effectivement répondu, dans l'ordre des appels : les
        # modèles ne jugent pas tous pareil, l'évaluation doit savoir lequel a
        # tranché (run_eval.py).
        self.historique: list[str] = []
        # Un relevé par appel réussi : modèle qui a répondu, durée totale,
        # temps passé chez Groq, jetons produits, modèles refusés avant lui.
        # Durée nettement plus longue que le temps Groq = attente de quota
        # (diagnostic des ~11 s par appel qwen sur s01, 2026-12-07).
        self.journal: list[dict] = []

    def generer(self, consigne: str, question: str) -> str:
        return self._generer(consigne, question, court=False)

    def generer_court(self, consigne: str, question: str) -> str:
        """Même cascade, chaque modèle réservant peu de jetons (appels.py)."""
        return self._generer(consigne, question, court=True)

    def generer_court_sans_relais(self, consigne: str, question: str) -> str:
        """Appel court confié au seul modèle de tête, qui attend la fin de sa
        limite par minute au lieu de passer la main (cf. appels.py)."""
        debut = time.perf_counter()
        recours = self._derniers_recours[0]
        brut = generer_court(recours, consigne, question)
        usage = getattr(recours, "dernier_usage", None) or {}
        nom = getattr(recours, "nom", "?")
        self.historique.append(nom)
        self.journal.append({
            "modele": f"{nom} (sans relais)",
            "duree": round(time.perf_counter() - debut, 2),
            "duree_groq": usage.get("duree_groq"),
            "jetons_sortie": usage.get("jetons_sortie"),
            "fin": usage.get("fin"),
            "refuses": [],
            "court": True,
        })
        return brut

    def _generer(self, consigne: str, question: str, court: bool) -> str:
        debut = time.perf_counter()
        refuses: list[str] = []

        def appeler(modele: LLM) -> str:
            if court:
                return generer_court(modele, consigne, question)
            return modele.generer(consigne, question)

        def noter(modele: LLM, nom: str) -> None:
            self.historique.append(nom)
            usage = getattr(modele, "dernier_usage", None) or {}
            self.journal.append({
                "modele": nom,
                "duree": round(time.perf_counter() - debut, 2),
                "duree_groq": usage.get("duree_groq"),
                "jetons_sortie": usage.get("jetons_sortie"),
                "fin": usage.get("fin"),
                "refuses": refuses,
                "court": court,
            })
            logger.info("LLM %s en %.1f s (refusés avant : %s)", nom,
                        time.perf_counter() - debut, ", ".join(refuses) or "aucun")

        epuises: set[int] = set()
        for rang, modele in enumerate(self._modeles):
            try:
                brut = appeler(modele)
                noter(modele, getattr(modele, "nom", "?"))
                return brut
            except QuotaJournalierEpuise:
                epuises.add(rang)
                refuses.append(f"{getattr(modele, 'nom', '?')} (jour)")
            except ModeleIndisponible as exc:
                # Raison abrégée (429 par minute, 413 trop long, JSON invalide).
                refuses.append(f"{getattr(modele, 'nom', '?')} [{_raison(exc)}]")
                continue
        # Un dernier recours qui échoue encore (JSON invalide, 2026-11-11 :
        # qwen sur x024) passe la main au suivant au lieu d'arrêter l'appel.
        derniere_erreur: ModeleIndisponible | None = None
        for rang, recours in enumerate(self._derniers_recours):
            if rang in epuises:
                continue
            try:
                brut = appeler(recours)
            except QuotaJournalierEpuise:
                epuises.add(rang)
                continue
            except ModeleIndisponible as exc:
                derniere_erreur = exc
                continue
            noter(recours, f"{getattr(recours, 'nom', '?')} (attente)")
            return brut
        if derniere_erreur is not None:
            raise derniere_erreur
        raise QuotaJournalierEpuise("quota du jour épuisé pour tous les modèles")


def get_llm(settings: Settings, premier: str | None = None, raisonnement: str | None = None) -> LLM:
    """Sélectionne l'implémentation selon le réglage LLM_PROVIDER de .env.

    Avec des modèles de relais (llm_modeles_relais), les appels passent par
    une cascade : llm_model d'abord, puis les relais dans l'ordre. premier
    place un autre modèle en tête (cf. get_llm_juge). Quand le quota du jour
    est épuisé partout, l'appel échoue (QuotaJournalierEpuise) : l'ancien
    secours Mistral (ministral-14b) a été retiré le 2026-10-23, ses réponses
    n'étaient acceptées qu'à 48 % contre 87 % pour gpt-oss-20b (traces du
    golden) — mieux vaut pas de réponse qu'une réponse dégradée.

    raisonnement : effort de raisonnement du modèle de tête seulement (les
    relais gardent « low »).
    """
    if settings.llm_provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY manquant dans .env")
        cle = settings.groq_api_key
        tete = premier or settings.llm_model
        noms = list(dict.fromkeys([tete, settings.llm_model, *settings.llm_modeles_relais]))
        modeles: list[LLM] = [GroqLLM(cle, nom, max_essais=0) for nom in noms]
        recours: list[LLM] = [GroqLLM(cle, nom) for nom in noms]
        if raisonnement:
            for m in (modeles[0], recours[0]):
                m.raisonnement = raisonnement
        if len(modeles) == 1:
            return recours[0]
        return LLMEnCascade(modeles, derniers_recours=recours)
    raise ValueError(f"Fournisseur LLM inconnu : {settings.llm_provider}")


def get_llm_juge(settings: Settings) -> LLM:
    """LLM du juge de repli de verifier_fidelite : llm_modele_juge en tête,
    les modèles de génération en relais."""
    return get_llm(settings, premier=settings.llm_modele_juge)


def get_llm_roles(settings: Settings) -> LLM | None:
    """Rédacteur de la rédaction refaite après un écart de rôles :
    llm_modele_roles en tête, les modèles de génération en relais ; None si
    non réglé (la rédaction reste confiée au rédacteur habituel)."""
    if not settings.llm_modele_roles:
        return None
    return get_llm(settings, premier=settings.llm_modele_roles)


def get_llm_champ(settings: Settings) -> LLM | None:
    """Modèle de la qualification de la situation et des rédactions par
    branches (champ.py) : llm_modele_roles (qwen) sans raisonnement. Avec
    « low », qwen raisonne quand même et son raisonnement épuisait les 1 000
    jetons de sortie avant le JSON (rédaction de s12, qualification de s01,
    2026-11-24). None si llm_modele_roles n'est pas réglé."""
    if not settings.llm_modele_roles:
        return None
    return get_llm(settings, premier=settings.llm_modele_roles, raisonnement="none")


def get_llm_langage_courant(settings: Settings) -> LLM | None:
    """Modèle de la réécriture en termes juridiques (langage_courant.py) :
    llm_modele_langage_courant en tête, les modèles de génération en relais ;
    None si non réglé (la réécriture reste confiée au rédacteur habituel)."""
    if not settings.llm_modele_langage_courant:
        return None
    return get_llm(
        settings,
        premier=settings.llm_modele_langage_courant,
        raisonnement=settings.llm_raisonnement_langage_courant,
    )


# Budget de caractères pour le bloc d'articles envoyé au LLM. Le forfait
# gratuit Groq plafonne openai/gpt-oss-20b à 8000 tokens/minute — une seule
# requête dépassant déjà ce plafond échoue, peu importe le débit accumulé.
# Constaté en conditions réelles (2026-09-22, eval/run_eval.py) : k=10
# articles complets peut demander plus de 10 000 tokens pour une seule
# question (10120 tokens demandés pour ~39 000 caractères de consigne +
# message, soit environ 4,3 caractères par token). Le budget laisse la place
# à la consigne, à la question et à max_tokens=1024 de réponse, avec marge.
LONGUEUR_MAX_CONTEXTE_CARACTERES = 24_000


def _bloc_articles(
    resultats: list[_ResultatRecherche],
    budget: int = LONGUEUR_MAX_CONTEXTE_CARACTERES,
    requete: str = "",
) -> str:
    """Met en forme les articles récupérés pour la consigne.

    Les articles arrivent déjà triés par pertinence (retriever.py) : au-delà
    du budget de caractères, les suivants sont simplement omis plutôt que
    tronqués au milieu — une troncature casserait la vérification des
    citations, faite contre le texte complet de l'article dans `resultats`.
    Le premier article est toujours inclus. S'il dépasse le budget à lui
    seul (art. 31 du CGI, 51 800 caractères depuis les textes PISTE : 413
    de Groq sur t34, 2026-10-30), seuls ses alinéas les plus proches de
    `requete` sont montrés (_raccourcir) ; la citation reste vérifiée contre
    l'article complet.
    """
    blocs: list[str] = []
    longueur = 0
    for i, r in enumerate(resultats, start=1):
        article = r.metadata.get("article", "?")
        marque = " — ABROGÉ" if r.metadata.get("abroge") else ""
        section = r.metadata.get("section")
        # L'intitulé (« Titre Ier bis : … logements meublés … ») dit à quel
        # régime l'article s'applique, ce que son texte ne répète pas toujours.
        situation = f"\nSitué dans : {section}" if section else ""
        # Titre de la loi ou du code : sans lui, le modèle devinait le texte
        # d'après l'identifiant et le nommait mal (« code de la construction »
        # pour la loi de 1989, « code civil » pour son article 6).
        titre = r.metadata.get("titre")
        texte = f"\nTexte : {titre}" if titre else ""
        # Article qui ne vaut que pour l'application d'un autre article
        # (« Pour l'application du o du 1° du I de l'article 31 du CGI : »).
        champ = champ_application(r.content)
        portee = f"\nChamp d'application : {champ}" if champ else ""
        if r.metadata.get("champ_du_texte"):
            portee += f"\n{consigne_champ(article)}"
        glose = glose_article(r.doc_id, article)
        if glose:
            portee += f"\n{glose}"
        entete = (
            f"[{i}] Document : {r.doc_id} — Article {article}{marque}{texte}{situation}{portee}\n"
        )
        contenu = r.content
        if not blocs and len(entete) + len(contenu) > budget:
            contenu = _raccourcir(contenu, requete, budget - len(entete))
        bloc = entete + contenu
        if blocs and longueur + len(bloc) > budget:
            break
        blocs.append(bloc)
        longueur += len(bloc)
    return "\n\n".join(blocs)


def _raccourcir(contenu: str, requete: str, place: int) -> str:
    """Alinéas d'un article trop long qui partagent le plus de mots avec la
    requête, dans l'ordre du texte, jusqu'à `place` caractères ; « […] »
    marque chaque coupure. La première ligne (« Article 31 ») est gardée."""
    lignes = contenu.split("\n")
    mots = {m for m in re.findall(r"\w+", requete.lower()) if len(m) > 3}
    rangs = sorted(
        range(1, len(lignes)),
        key=lambda i: -len(mots & set(re.findall(r"\w+", lignes[i].lower()))),
    )
    gardees = {0}
    longueur = len(lignes[0])
    for i in rangs:
        if longueur + len(lignes[i]) + 1 > place:
            continue
        gardees.add(i)
        longueur += len(lignes[i]) + 1
    morceaux: list[str] = []
    for i, ligne in enumerate(lignes):
        if i in gardees:
            morceaux.append(ligne)
        elif morceaux[-1] != "[…]":
            morceaux.append("[…]")
    return "\n".join(morceaux)


# Ligne qui ouvre un exemple rédigé par le modèle : « Exemple : », « **Exemple
# concret** : », « ### Exemple de calcul », en tête de ligne ou de puce.
_LIGNE_EXEMPLE = re.compile(r"^\s*(?:#{1,6}\s*|[-*•]\s+)?(?:\*\*|__)?\s*exemples?\b", re.IGNORECASE)


def retirer_exemples(texte: str) -> str:
    """Retire de la réponse les exemples que le rédacteur invente pour
    illustrer (« Exemple concret : si le dépôt de 1 000 €… »), avec la liste
    qui les détaille.

    Un exemple chiffré ne vient d'aucun article : il n'a pas de source à
    citer, et le garde-fou refusait la réponse entière à cause de lui
    (montant absent des articles, ou juge). Mesuré le 2026-10-24 sur les
    traces : 18 réponses sur 696 contenaient un exemple, 13 refusées (72 %).
    Le retirer, sans rien réécrire, garde la règle sourcée et seulement elle.
    Un « par exemple » au fil d'une phrase n'est pas touché."""
    lignes = texte.splitlines()
    gardees: list[str] = []
    i = 0
    while i < len(lignes):
        if not _LIGNE_EXEMPLE.match(lignes[i]):
            gardees.append(lignes[i])
            i += 1
            continue
        # La ligne d'exemple, puis ses détails : les lignes plus en retrait
        # qu'elle, et, si elle annonce une liste (« Exemple de calcul : »), les
        # puces qui suivent. Un élément numéroté au même niveau est une autre
        # règle et reste (q13 : « 2. En cas de vente par lots… » après un
        # sous-élément « - Exemple : … », retiré à tort sinon).
        retrait = len(lignes[i]) - len(lignes[i].lstrip())
        annonce_liste = _GRAS.sub("", lignes[i]).rstrip().endswith(":")
        i += 1
        while i < len(lignes):
            ligne = lignes[i]
            if not ligne.strip():
                suite = next((x for x in lignes[i + 1 :] if x.strip()), "")
                if not (annonce_liste and re.match(r"\s*[-*•]\s", suite)):
                    break
            elif len(ligne) - len(ligne.lstrip()) <= retrait and not (
                annonce_liste and re.match(r"\s*[-*•]\s", ligne)
            ):
                break
            i += 1
    return re.sub(r"\n{3,}", "\n\n", "\n".join(gardees)).strip()


def _lire_reponse(brut: str) -> ReponseGeneree:
    """Transforme la réponse JSON du modèle en ReponseGeneree.

    Toute réponse illisible (JSON invalide, champs manquants) est traitée comme
    un refus : une sortie non conforme ne doit pas être présentée à
    l'utilisateur comme une réponse fondée.
    """
    try:
        donnees = json.loads(brut)
        reponse = ReponseGeneree.model_validate(donnees)
    except (json.JSONDecodeError, ValidationError, TypeError):
        return ReponseGeneree(
            refus=True, motif="réponse du modèle illisible ou non conforme"
        )
    return sans_exemples(reponse)


# Ligne qui recopie un passage cité dans le texte (« – Passage : "…" ») :
# les passages sont déjà rendus dans les sources (test réel du 2026-12-19,
# aucune dans les 1 446 réponses des traces avant).
_LIGNE_PASSAGE = re.compile(r"(?m)^[ \t]*[-–—•*]?[ \t]*\**Passage\**[ \t]*:.*(?:\n|$)")


def sans_exemples(reponse: ReponseGeneree) -> ReponseGeneree:
    """La réponse privée de ses exemples (retirer_exemples) et des lignes qui
    recopient un passage cité. Une réponse qui n'était que cela reste
    entière : vide, elle n'aurait plus aucune affirmation à vérifier et
    passerait le garde-fou."""
    if reponse.refus:
        return reponse
    texte = retirer_exemples(_LIGNE_PASSAGE.sub("", reponse.reponse))
    if not re.search(r"\w", texte):
        return reponse
    return reponse.model_copy(update={"reponse": texte})


# Seconde rédaction après un refus du rédacteur. c03 (2026-12-09, choix
# « fonds de commerce » de la demande de précision) : refus « absence de
# données sur les recettes annuelles », alors que l'art. 238 quindecies règle
# le cas selon la valeur des éléments cédés. Un fait absent de la question ne
# doit pas faire refuser : la règle se donne avec ses conditions et le fait
# manquant est nommé (Chain of Condition, arXiv 2408.05442 ; CondAmbigQA,
# EMNLP 2025). Seulement après un refus, pour ne toucher à aucune réponse
# déjà acceptée ; la réponse repasse tous les garde-fous.
CONSIGNE_REPONSE_CONDITIONNELLE = """Une première lecture a refusé de répondre. \
Si c'est parce que la question ne donne pas un fait dont dépend la règle (un \
montant, une durée, la nature du bien, la situation d'une personne…), ne refuse \
pas pour cela : ne suppose pas ce fait, donne la règle des articles avec ses \
conditions, chacune dans les termes de l'article (« si … », « lorsque … »), \
puis indique quel fait manque pour conclure. Refuse si aucun article ne traite \
de la question posée."""


# Comparatif qui pose un seuil d'article, et montant en euros
# (« inférieur ou égal à 500 000 € », grandeur_confondue).
_COMPARATIF_SEUIL = re.compile(
    r"\b(?:inférieur|supérieur|excède|excèdent|n'excède|dépasse|dépassent|au plus|au moins|compris entre)",
    re.IGNORECASE,
)
_EUROS = re.compile(
    r"(?<![\d,])(\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:,\d+)?[ \u00a0\u202f]*(?:€|euros?\b)",
    re.IGNORECASE,
)

# Grandeur que mesure un montant : le prix d'une vente n'est pas un seuil de
# recettes (c03, 2026-12-12 : « le prix de vente de 480 000 € dépasse le seuil
# de 450 000 € », seuil de recettes annuelles de l'art. 151 septies).
_GRANDEURS = {
    "recettes": re.compile(r"\brecettes\b|chiffre d'affaires", re.IGNORECASE),
    "prix": re.compile(
        r"\bprix\b|valeur vénale|valeur des (?:éléments|droits|biens)|\bvend\w*|\bventes?\b|\bcession\b|\bcédée?s?\b",
        re.IGNORECASE,
    ),
    "loyer": re.compile(r"\bloyers?\b", re.IGNORECASE),
    "revenus": re.compile(r"\brevenus?\b|\bressources\b", re.IGNORECASE),
}
# Début de la proposition qui pose le seuil (« lorsque les recettes… sont
# inférieures »).
_DEBUT_CONDITION = re.compile(r"\b(?:lorsque|lorsqu'|si |dont|quand)", re.IGNORECASE)


def _grandeurs(texte: str) -> set[str]:
    return {nom for nom, motif in _GRANDEURS.items() if motif.search(texte)}


def _grandeurs_du_seuil(alinea: str, parent: str = "") -> set[str]:
    """Grandeurs nommées dans la proposition qui compare au seuil : du dernier
    « lorsque / si / dont » avant le comparatif jusqu'à lui. Élément de liste
    sans comparatif (« d) 450 000 € s'il s'agit… ») : celle de la ligne qui
    l'annonce (« … lorsque les recettes annuelles sont inférieures ou égales
    à : »)."""
    comparatif = _COMPARATIF_SEUIL.search(alinea)
    if not comparatif:
        return _grandeurs_du_seuil(parent) if parent else set()
    avant = alinea[: comparatif.start()]
    debuts = list(_DEBUT_CONDITION.finditer(avant))
    proposition = avant[debuts[-1].start():] if debuts else avant[-120:]
    return _grandeurs(proposition)


def _alineas_avec_parent(contenu: str) -> list[tuple[str, str]]:
    """Alinéas de l'article, chacun avec la dernière ligne qui annonce une
    liste (finie par « : ») avant lui."""
    paires: list[tuple[str, str]] = []
    parent = ""
    for ligne in contenu.split("\n"):
        paires.append((ligne, parent))
        if ligne.rstrip().endswith(":"):
            parent = ligne
    return paires


def _montants_euros(texte: str) -> list[int]:
    return [v for v in (int(re.sub(r"\D", "", m.group(1))) for m in _EUROS.finditer(texte)) if v > 0]


def grandeur_confondue(reponse: str, question: str, contextes: list[str]) -> str | None:
    """Phrase de la réponse qui compare le montant de la question à un seuil
    d'article mesurant une autre grandeur (prix de vente confronté à un seuil
    de recettes, c03), ou None.

    La grandeur du montant de la question est lue dans la phrase, sinon dans
    la question ; celle du seuil, dans la proposition de l'article qui le
    pose. Un seuil sans grandeur reconnue, ou une phrase sans grandeur, ne
    fait rien signaler."""
    montants_question = set(_montants_euros(question))
    if not montants_question:
        return None
    grandeurs_question = _grandeurs(question)
    for phrase in re.split(r"(?<=[.;!?])\s+|\n+", reponse):
        montants = _montants_euros(phrase)
        if not montants_question & set(montants):
            continue
        cote_question = _grandeurs(phrase) or grandeurs_question
        if not cote_question:
            continue
        for seuil in set(montants) - montants_question:
            mesure: set[str] = set()
            for contexte in contextes:
                for alinea, parent in _alineas_avec_parent(contexte):
                    if seuil in _montants_euros(alinea):
                        mesure |= _grandeurs_du_seuil(alinea, parent)
            if mesure and not mesure & cote_question:
                return phrase.strip()
    return None


# Réponse vérifiée du tour précédent, quand la question est la suite de la
# même situation (precision.reporter_precision) : montrée au rédacteur pour
# qu'il poursuive le raisonnement. Variable de contexte plutôt que paramètre :
# elle ne touche ni la recherche ni les contrôles, qui jugent chaque phrase
# sur les seuls articles cités.
CONTEXTE_CONVERSATION: ContextVar[str | None] = ContextVar("contexte_conversation", default=None)
REPONSE_PRECEDENTE_MAX = 4000
CONSIGNE_SUITE_CONVERSATION = """Réponse déjà donnée à l'utilisateur au tour \
précédent, vérifiée contre les textes :
{reponse}

La question posée en est la suite, sur la même situation : réponds-y en \
poursuivant ce raisonnement, sans le contredire, et applique-le aux faits et \
montants de la question. Ouvre ta réponse sur ce que cette règle donne pour \
la situation (seuil atteint ou non, exonération, conditions qui restent à \
vérifier), avec sa citation. Ne place pas en tête un calcul ou une définition \
qu'aucun article ne pose, et ne refuse pas parce qu'une formule de calcul \
manque : la règle applicable est celle de la réponse précédente. Chaque \
affirmation reste fondée sur les articles disponibles, avec sa citation."""


def generer_reponse(
    question: str,
    resultats: list[_ResultatRecherche],
    llm: LLM,
    omission: str | None = None,
    ecart_roles: str | None = None,
    complement: str | None = None,
) -> ReponseGeneree:
    """Rédige une réponse à la question à partir des articles récupérés.

    Renvoie un refus immédiat si aucun article n'a été récupéré : il n'y a alors
    aucune source sur laquelle fonder une réponse.

    omission : élément qu'une première réponse taisait (verifier_completude),
    signalé au LLM pour qu'il l'intègre en rédigeant de nouveau.
    ecart_roles : écart entre la situation de la question et le cas de
    l'article cité par une première réponse (verifier_roles).
    complement : consigne ajoutée au message (CONSIGNE_REPONSE_CONDITIONNELLE).
    """
    if not resultats:
        return ReponseGeneree(refus=True, motif="aucun passage pertinent trouvé")

    message = f"Question : {question}\n\nArticles disponibles :\n\n{_bloc_articles(resultats, requete=question)}"
    if omission:
        message += (
            "\n\nUne première réponse taisait l'élément suivant, qui change la réponse "
            f"à la question : {omission}\nIntègre-le, avec sa citation."
        )
    if ecart_roles:
        message += f"\n\n{ecart_roles}"
    if complement:
        message += f"\n\n{complement}"
    precedente = CONTEXTE_CONVERSATION.get()
    if precedente:
        message += "\n\n" + CONSIGNE_SUITE_CONVERSATION.format(
            reponse=precedente[:REPONSE_PRECEDENTE_MAX]
        )
    brut = llm.generer(CONSIGNE, message)
    return _lire_reponse(brut)


# --- Vérification des citations --------------------------------------------

# Part minimale du passage cité qui doit se retrouver telle quelle dans
# l'article pour qu'un rapprochement approché soit accepté (léger écart de
# ponctuation ou de mot toléré, invention non).
SEUIL_CITATION = 0.85

# En dessous de cette longueur (après normalisation), seul un rapprochement
# exact est retenu : un fragment court se retrouverait trop facilement par
# hasard dans un long article.
_LONGUEUR_MIN_APPROX = 15
# Tolérance aux fautes de frappe dans une citation : longueur minimale d'un
# mot pour l'admettre, similarité minimale avec le mot d'origine, et marge
# (en caractères) autour de la zone de l'article où le passage est ancré.
_BLOC_MIN_APPROX = 5
_SIMILARITE_FAUTE_DE_FRAPPE = 0.8
_MARGE_APPROX = 20

# Points de suspension par lesquels le modèle abrège une citation : « ... »,
# « … » ou « [...] ». Une citation qui recolle l'introduction d'une
# énumération et l'un de ses éléments (« … à peine de nullité : 2° Le montant
# … »), ou plusieurs éléments sur plusieurs lignes, est coupée de même : chaque
# morceau doit figurer dans l'article, dans l'ordre. Ces citations exactes par
# morceaux étaient refusées (q17, q14, q22, traces de 2026-10-03 à 2026-10-06).
_ELLIPSE = re.compile(r"\[?(?:\.{3}|…)\]?|\n+|(?<=:)\s+(?=\d+\s*°|[a-z]\)|[-–•])")


def _normaliser(texte: str) -> str:
    """Ramène un texte à une forme comparable : sans accents, en minuscules,
    ponctuation et espaces multiples réduits à une espace simple."""
    # La ligature « œ » ne se décompose pas : « mise en œuvre » cité contre
    # « mise en oeuvre » dans l'article faisait refuser une citation exacte
    # (q25, 2026-10-06).
    texte = texte.replace("œ", "oe").replace("Œ", "OE").replace("æ", "ae").replace("Æ", "AE")
    sans_accents = "".join(
        c for c in unicodedata.normalize("NFKD", texte) if not unicodedata.combining(c)
    )
    return re.sub(r"[^a-z0-9]+", " ", sans_accents.lower()).strip()


def _passage_present(passage: str, contenu: str, seuil: float) -> bool:
    """Indique si le passage figure dans le contenu de l'article.

    Un passage abrégé par des points de suspension est découpé en fragments :
    chacun doit figurer dans l'article, dans l'ordre de la citation.
    """
    c = _normaliser(contenu)
    fragments = [f for f in (_normaliser(m) for m in _ELLIPSE.split(passage)) if f]
    if not fragments:
        return False
    debut = 0
    for fragment in fragments:
        position = c.find(fragment, debut)
        if position >= 0:
            debut = position + len(fragment)
        elif fragment.replace(" ", "") in c[debut:].replace(" ", ""):
            # Mots collés par l'extraction du PDF (« suivantsdu ») : même texte,
            # seules les espaces diffèrent.
            continue
        elif not _fragment_approche(fragment, c[debut:], seuil):
            return False
    return True


def _fragment_approche(p: str, c: str, seuil: float) -> bool:
    """Rapprochement approché d'un fragment déjà normalisé : pour un fragment
    assez long, un écart mineur est toléré tant que la plus longue portion
    commune couvre au moins `seuil` du fragment.

    Une faute de frappe au milieu d'une longue citation (« alinéau ») coupe
    cette portion commune en deux : le fragment est alors comparé mot à mot à
    la zone de l'article où il s'ancre (_fautes_de_frappe_seulement)."""
    if len(p) < _LONGUEUR_MIN_APPROX:
        return False
    ancre = SequenceMatcher(None, p, c, autojunk=False).find_longest_match(
        0, len(p), 0, len(c)
    )
    if ancre.size / len(p) >= seuil:
        return True
    debut = max(ancre.b - ancre.a - _MARGE_APPROX, 0)
    zone = c[debut : ancre.b - ancre.a + len(p) + _MARGE_APPROX]
    return _fautes_de_frappe_seulement(p.split(), zone.split())


def _passage_mot_a_mot(passage: str, contenu: str) -> bool:
    """Variante stricte de _passage_present : chaque fragment doit figurer dans
    l'article mot pour mot, à une faute de frappe ou une terminaison près
    (« justifier » pour « justifie »), sans le seuil de portion commune qui
    laissait passer une phrase réécrite partageant 85 % de ses lettres avec
    l'article."""
    mots_article = _normaliser(contenu).split()
    fragments = [f.split() for f in (_normaliser(m) for m in _ELLIPSE.split(passage)) if f]
    if not fragments:
        return False
    debut = 0
    for fragment in fragments:
        n = len(fragment)
        position = next(
            (
                i for i in range(debut, len(mots_article) - n + 1)
                if all(_meme_mot(a, b) for a, b in zip(fragment, mots_article[i : i + n]))
            ),
            None,
        )
        if position is None:
            return False
        debut = position + n
    return True


def _meme_mot(mot: str, original: str) -> bool:
    """Même mot, à une terminaison (« établie » / « établies ») ou une faute de
    frappe près. Un nombre doit être identique."""
    if mot == original:
        return True
    if any(ch.isdigit() for ch in mot + original) or min(len(mot), len(original)) < 4:
        return False
    court, long = sorted((mot, original), key=len)
    return (long.startswith(court) and len(long) - len(court) <= 3) or _faute_de_frappe(mot, original)


def _fautes_de_frappe_seulement(mots: list[str], zone: list[str]) -> bool:
    """Indique si les mots du fragment se retrouvent à la suite dans la zone,
    chacun à l'identique ou à une faute de frappe près.

    Aucun mot ajouté, retiré ou remplacé n'est toléré : « six mois » au lieu
    de « trois mois » change le sens. Une faute de frappe n'est admise que sur
    un mot long et sans chiffre, très proche de l'original."""
    operations = SequenceMatcher(None, mots, zone, autojunk=False).get_opcodes()
    # Seules comptent les opérations qui touchent le fragment, entre son
    # premier et son dernier mot : la zone déborde du passage de part et d'autre.
    internes = [op for op in operations if op[1] < op[2] or 0 < op[1] < len(mots)]
    for operation, i1, i2, j1, j2 in internes:
        if operation == "equal":
            continue
        if operation != "replace" or i2 - i1 != j2 - j1:
            return False
        if not all(_faute_de_frappe(a, b) for a, b in zip(mots[i1:i2], zone[j1:j2])):
            return False
    return True


def _faute_de_frappe(mot: str, original: str) -> bool:
    """Un mot long, sans chiffre, qui ne diffère de l'original que d'une ou
    deux lettres (« alineau » pour « alinea »)."""
    if min(len(mot), len(original)) < _BLOC_MIN_APPROX:
        return False
    if any(ch.isdigit() for ch in mot + original):
        return False
    return SequenceMatcher(None, mot, original).ratio() >= _SIMILARITE_FAUTE_DE_FRAPPE


def _articles_candidats(
    citation: Citation, resultats: list[_ResultatRecherche]
) -> list[_ResultatRecherche]:
    """Articles où chercher le passage : celui annoncé par la citation en
    priorité, sinon tous les articles récupérés (le modèle a pu mal reporter le
    numéro ou le document)."""
    exacts = [
        r
        for r in resultats
        if r.doc_id == citation.doc_id
        and str(r.metadata.get("article")) == str(citation.article)
    ]
    return exacts or list(resultats)


def citations_introuvables(
    reponse: ReponseGeneree,
    resultats: list[_ResultatRecherche],
    seuil: float = SEUIL_CITATION,
) -> list[Citation]:
    """Citations de la réponse qui ne se retrouvent dans aucun article récupéré."""
    return [
        citation
        for citation in reponse.citations
        if not any(
            _passage_present(citation.passage, r.content, seuil)
            for r in _articles_candidats(citation, resultats)
        )
    ]


def _phrase_la_plus_proche(citation: Citation, resultats: list[_ResultatRecherche]) -> str:
    """Phrase des articles candidats la plus ressemblante au passage cité,
    proposée au modèle comme modèle exact à recopier."""
    cible = _normaliser(citation.passage)
    phrases = [
        texte
        for r in _articles_candidats(citation, resultats)
        for _, texte in _phrases_source(r.content)
    ]
    return max(
        phrases,
        key=lambda p: SequenceMatcher(None, cible, _normaliser(p), autojunk=False).ratio(),
        default="",
    )


# Une citation tronquée n'est remplacée par la phrase entière de l'article que
# si elle en garde l'essentiel : assez de mots, et au moins cette part de la
# phrase d'origine.
_MOTS_MIN_TRONQUEE = 8
_PART_MIN_TRONQUEE = 0.6


def _sous_suite(mots: list[str], phrase: list[str]) -> bool:
    """Les mots de la citation figurent-ils dans la phrase, dans le même ordre,
    seuls des mots ayant été retirés ?"""
    reste = iter(phrase)
    return all(mot in reste for mot in mots)


def _phrase_entiere(citation: Citation, resultats: list[_ResultatRecherche]) -> str | None:
    """Phrase de l'article dont la citation n'est qu'une version amputée de
    quelques mots, ou None."""
    mots = _normaliser(citation.passage).split()
    if len(mots) < _MOTS_MIN_TRONQUEE:
        return None
    for r in _articles_candidats(citation, resultats):
        for _, phrase in _phrases_source(r.content):
            cible = _normaliser(phrase).split()
            if len(mots) >= _PART_MIN_TRONQUEE * len(cible) and _sous_suite(mots, cible):
                # Numéro de page du PDF collé en tête (« 34 Par dérogation… »).
                return re.sub(r"^\d+\s+(?=[A-ZÀ-Ý])", "", phrase)
    return None


def reparer_citations(
    reponse: ReponseGeneree,
    resultats: list[_ResultatRecherche],
    seuil: float = SEUIL_CITATION,
) -> ReponseGeneree:
    """Remplace une citation amputée de quelques mots par la phrase entière de
    l'article, sans appel de modèle.

    Le rédacteur retire parfois une incise au milieu d'une phrase citée
    (« les décisions, à l'exclusion de celles relatives au vote du budget
    prévisionnel [et à l'approbation des comptes], peuvent… », q20, refusée
    entière le 2026-10-22). Afficher la phrase complète montre à l'utilisateur
    le vrai texte de loi ; les affirmations de la réponse restent vérifiées
    ensuite (NLI, juge) contre les articles. Une citation qui ajoute ou change
    des mots n'est pas réparée ici."""
    if reponse.refus:
        return reponse
    introuvables = citations_introuvables(reponse, resultats, seuil)
    if not introuvables:
        return reponse
    citations = []
    for c in reponse.citations:
        entiere = _phrase_entiere(c, resultats) if c in introuvables else None
        citations.append(c.model_copy(update={"passage": entiere}) if entiere else c)
    return reponse.model_copy(update={"citations": citations})


def corriger_citations(
    question: str,
    resultats: list[_ResultatRecherche],
    llm: LLM,
    reponse: ReponseGeneree,
    seuil: float = SEUIL_CITATION,
) -> ReponseGeneree:
    """Seconde chance, unique, pour une réponse dont des citations sont
    introuvables.

    Un LLM reformule parfois légèrement le passage qu'il recopie (« Lorsque le
    congé émane » pour « Lorsqu'il émane ») : la vérification refuse à juste
    titre, mais la réponse pouvait être juste. Le modèle reçoit alors les
    citations fautives et doit renvoyer sa réponse avec des citations
    recopiées mot pour mot. La vérification n'est pas assouplie : la nouvelle
    réponse repasse ensuite par verifier_citations comme la première.

    Renvoie la réponse telle quelle si elle est un refus ou si toutes ses
    citations sont retrouvées (aucun appel supplémentaire).
    """
    if reponse.refus:
        return reponse
    reponse = reparer_citations(reponse, resultats, seuil)
    introuvables = citations_introuvables(reponse, resultats, seuil)
    if not introuvables:
        return reponse
    fautives = "\n".join(
        f"- Article {c.article} ({c.doc_id}) : « {c.passage} »\n"
        f"  phrase exacte la plus proche dans l'article : « {_phrase_la_plus_proche(c, resultats)} »"
        for c in introuvables
    )
    suite = (
        f"\n\nTa réponse précédente :\n{reponse.model_dump_json()}"
        f"\n\nCes citations ne figurent pas mot pour mot dans les articles :\n{fautives}"
        "\n\nRenvoie ta réponse complète, au même format JSON, en recopiant chaque "
        "citation exactement comme dans l'article (mêmes mots, même ordre). Une "
        "citation qui recolle plusieurs phrases ou éléments de liste doit être "
        "découpée en plusieurs citations, une par phrase ou élément, recopiés en "
        "entier. Si un passage exact ne fonde pas une affirmation, retire cette "
        "affirmation."
    )
    # La réponse précédente et les citations fautives s'ajoutent aux articles :
    # le bloc d'articles leur cède la place, sans quoi la requête dépassait le
    # plafond de Groq (413, 8412 tokens pour 8000, q02 le 2026-10-05).
    articles = _bloc_articles(resultats, LONGUEUR_MAX_CONTEXTE_CARACTERES - len(suite), question)
    message = f"Question : {question}\n\nArticles disponibles :\n\n{articles}{suite}"
    return _lire_reponse(llm.generer(CONSIGNE, message))


MOTIF_SANS_CITATION = "réponse sans citation"
MOTIF_CITATION_INTROUVABLE = "citation introuvable dans les sources"


def refus_de_citation(reponse: ReponseGeneree) -> bool:
    """Refus posé par verifier_citations, et non par le rédacteur lui-même."""
    motif = reponse.motif or ""
    return motif == MOTIF_SANS_CITATION or motif.startswith(MOTIF_CITATION_INTROUVABLE)


def verifier_citations(
    reponse: ReponseGeneree,
    resultats: list[_ResultatRecherche],
    seuil: float = SEUIL_CITATION,
) -> ReponseGeneree:
    """Confronte chaque passage cité au texte des articles réellement récupérés.

    Un refus est renvoyé tel quel. Une réponse sans citation, ou dont au moins
    une citation ne se retrouve dans aucune source, bascule en refus : dans un
    domaine réglementé, une citation inventée invalide la réponse entière.
    """
    if reponse.refus:
        return reponse

    if not reponse.citations:
        return ReponseGeneree(refus=True, motif=MOTIF_SANS_CITATION)

    introuvables = citations_introuvables(reponse, resultats, seuil)
    if introuvables:
        exemple = introuvables[0].passage
        return ReponseGeneree(
            refus=True,
            motif=f"{MOTIF_CITATION_INTROUVABLE} : « {exemple} »",
        )

    return reponse


# --- Garde-fou étage 2 : fidélité de la réponse aux articles cités ----------

# Découpe une ligne de réponse en phrases : un point, un point d'exclamation ou
# d'interrogation suivi d'une espace. Le point d'une référence légale (« L. 126-26 »,
# « R. 111-1 », « art. 3 ») ne termine pas la phrase : couper là produisait
# des fragments sans contenu (« 126-26 du code de la construction ») refusés
# par le juge (mesuré sur q03, q14, q22, q28 le 2026-10-03). De même pour
# « ex. » et « cf. » : « (ex. emploi, santé) » coupé laissait une affirmation
# finissant par « (ex. », refusée par le juge (q02 juste refusée, 2026-10-22).
# Une phrase citée entre guillemets finit avant le guillemet fermant : couper
# là laissait « » (article 1724 du code civil). » seul, refusé par le juge
# (q55 juste refusée, 2026-10-23) ; la coupe se fait après lui quand une
# nouvelle phrase commence (« … louée. » De plus, … »).
_SEPARATEUR_PHRASE = re.compile(
    r"(?<=[.!?])(?<!\b[LRDA]\.)(?<!\bart\.)(?<!\bex\.)(?<!\bcf\.)\s+(?![»”\"])"
    r"|(?<=[.!?]\s[»”\"])\s+(?=[«\"A-ZÀ-Ý])"
)
# Début d'un élément de liste : « 1. », « 2) », « a. », « b) », « - », « • », « * ».
# Sans les lettres, « a. Le locataire … » était coupé en deux phrases et « a. »
# devenait une affirmation refusée par le juge (q03, 2026-10-14).
_PUCE = re.compile(r"^\s*(?:\d+[.)]|[a-z][.)]|[-•*])\s+")
# Élément de liste numérotée écrit à la suite du précédent, sur la même ligne
# (« 1. Assurer … communes. 2. Mettre à jour … ») : remis à la ligne pour être
# vérifié seul.
_PUCE_EN_LIGNE = re.compile(r"(?<=[.;:])[ \t]+(?=\d{1,2}[.)][ \t])")
# Mise en forme markdown (gras, italique, titres) : le NLI la lit comme du
# texte, et « **Règles générales :** » ne finit plus par « : », donc passait
# pour une affirmation (réponses de Mistral surtout, constaté le 2026-10-11).
_GRAS = re.compile(r"\*\*|__")
_ITALIQUE = re.compile(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])")
# Un titre (« ## Règle ») n'affirme rien : la ligne est retirée entière.
_TITRE = re.compile(r"^[ \t]*#{1,6}[ \t].*$", re.MULTILINE)
# Intertitre écrit en gras sur sa propre ligne, numéroté ou non
# (« **2. Interdiction de recevoir des fonds** ») : un titre aussi, retiré
# avant le gras. Vérifié comme une affirmation, il faisait refuser une réponse
# juste (q54, rédigée par Kimi, 2026-10-23). Un intertitre qui finit par « : »
# introduit une liste et reste en place.
_TITRE_GRAS = re.compile(r"^[ \t]*(?:\d+[.)][ \t]*)?\*\*[^*\n]*[^*:\s]\*\*[ \t]*$", re.MULTILINE)
# « Oui, » / « Non. » en tête de réponse : une réaction à la question, pas une
# affirmation que le texte source pourrait impliquer.
_OUI_NON = re.compile(r"^(?:oui|non)\s*[,.:]\s*", re.IGNORECASE)
# « Par ailleurs, l'article 19 précise que … » : une formule d'attribution que
# le texte de l'article ne contient pas, et qui suffit à faire échouer le NLI
# alors que le fond est fidèle. L'attribution elle-même relève de
# verifier_citations ; seul le contenu rapporté est confronté aux sources.
_ATTRIBUTION = re.compile(
    r"^(?:(?:par ailleurs|en effet|de plus|en outre|ainsi|enfin)\s*,\s*)?"
    r"l['’]article\s+[^,«»]{1,60}?\s+"
    r"(?:précise|dispose|prévoit|indique|énonce|ajoute|stipule)\s+qu(?:e\s+|['’])",
    re.IGNORECASE,
)
# Même raison pour une référence entre parenthèses (« (article 1724 du code
# civil) », « (art. 6-2) », « (selon l'article 3 de la loi Hoguet) ») ou en tête de
# phrase (« Selon l'article 3 de la loi Hoguet, ») : mesuré le 2026-10-24, la
# phrase exacte de l'article 1724 est impliquée à 1,00, la même suivie de
# « (article 1724 du code civil) » à 0,00 — le NLI exige que l'extrait dise
# aussi « code civil ». Sur le golden du 2026-10-23, ces références envoyaient
# au juge LLM des affirmations recopiées de l'article.
_REFERENCE_ENTRE_PARENTHESES = re.compile(
    r"\s*\((?:[\w-]+\s*,\s*|(?:selon|cf\.|voir)\s+l?['’]?)?(?:articles?|art\.)\s+[^()]{1,80}\)",
    re.IGNORECASE
)
_SELON_ARTICLE = re.compile(
    r"^(?:selon|d['’]après|aux termes de|conformément à)\s+l['’]article\s+[^,«»]{1,80},\s*",
    re.IGNORECASE,
)
# Fragments qui n'affirment rien et que la découpe en phrases isole : un
# numéro d'étape écrit dans le texte (« article 20. 1. Le notaire… » donne
# « 1. », ou « 3 bis. » dans la numérotation légale), ou un renvoi seul
# après « etc. » (« (article 18-1 AA). »), éventuellement précédé de
# l'identifiant du document (« (loi_06_07_1989, article 24, I‑1) », q17 refusée
# à tort le 2026-10-16), ou désignant une plage d'éléments (« (Article 15, I,
# 1°‑5°) », q03 refusée à tort le 2026-10-17). La référence elle-même relève
# de verifier_citations.
_SANS_CONTENU = re.compile(
    r"^\(?\s*(?:\d+°?(?:\s*(?:bis|ter|quater))?|(?:\w+\s*,\s*)?(?:articles?|art\.)\s+[\w\s.,°‑-]{1,40})\s*\)?\s*[.;:]?$",
    re.IGNORECASE,
)
# Phrase d'annonce qui n'affirme rien du droit : « La réponse dépend de la
# situation concrète. » ouvrait une seconde rédaction juste de s02, jugée non
# fondée ; première phrase, elle faisait refuser toute la réponse (2026-12-12).
_ANNONCE_SANS_CONTENU = re.compile(
    r"^(?:la réponse|tout|cela|ça)\s+dépend\s+(?:de\s+la|de\s+votre|du|des)\s+"
    r"(?:situation|cas|circonstances)(?:\s+(?:concrète|précise|exacte|de\s+fait))?\s*[.:]?$"
    r"|^(?:deux|plusieurs|trois)\s+cas\s+(?:sont\s+à\s+distinguer|sont\s+possibles|se\s+présentent)\s*[.:]?$",
    re.IGNORECASE,
)
# Découpe d'un article en phrases : ponctuation forte, point-virgule ou
# deux-points (qui séparent les éléments d'une énumération légale).
_SEPARATEUR_PHRASE_SOURCE = re.compile(r"(?<=[.!?;:])\s+")
# Début d'un élément d'énumération légale : « a) », « 2° », « 3o » (PDF).
_ELEMENT_ENUMERATION = re.compile(r"^«?\s*(?:[a-z]\)|\d+\s*(?:°|o\b))")

# Un extrait regroupe quelques phrases consécutives de l'article : assez pour
# garder le contexte immédiat d'une phrase, assez court pour le modèle NLI,
# entraîné sur des prémisses de la taille d'une phrase (un article entier lui
# fait rejeter même des paraphrases quasi littérales — mesuré le 2026-09-24).
_PHRASES_PAR_EXTRAIT = 3
# Longueur maximale (en caractères) d'une énumération soumise d'un bloc au
# NLI : au-delà, le modèle tronque le texte et perd la fin de la liste.
_LONGUEUR_MAX_ENUMERATION = 1500
# Intitulé d'un régime à part : « Dispositions particulières aux syndicats dont
# le nombre de voix est réparti entre deux copropriétaires », logements meublés,
# bail mobilité, résidences-services. Le NLI ne lit que le texte de l'article,
# pas cet intitulé : il validait une règle propre aux copropriétés à deux
# présentée comme générale (q21, art. 41-15, mesuré le 2026-10-05).
_REGIME_PARTICULIER = re.compile(r"particuli|meublé|mobilité|résidences-services", re.IGNORECASE)
# Extrait qui déroge à une règle posée ailleurs (« La limite mentionnée au
# deuxième alinéa est rehaussée… ») : vraie mot à mot, une affirmation tirée
# de lui seul peut taire la règle générale. Le NLI fondait ainsi « jusqu'à
# 21 400 € » sans le plafond de 10 700 € (q58, art. 156, 2026-10-20).
_DEROGATION = re.compile(r"par dérogation|par exception|rehauss", re.IGNORECASE)
# Passage cité qui ne vaut que dans le cas posé juste avant dans l'article
# (« Dans ce cas, le vendeur doit… ») : recopié seul, il fait d'une règle
# conditionnelle une obligation générale (v065, art. 8-1 de la loi de 1965 :
# notification au syndic seulement si le règlement prévoit un droit de
# priorité, 2026-11-03).
_CAS_PRECEDENT = re.compile(
    r"^\W*(?:dans ce cas|en ce cas|dans cette hypothèse|dans ces cas|en pareil cas)\b",
    re.IGNORECASE,
)
# Article dont la première phrase borne la portée à l'application d'un autre
# texte : l'art. 2 terdecies G de l'annexe III du CGI fixe des plafonds de
# ressources « pour l'application du o du 1° du I de l'article 31 » (déduction
# fiscale du bailleur) ; le juge l'acceptait comme les plafonds pour obtenir un
# logement social (vh13, hors corpus, 2026-11-05).
# Même portée bornée, dite autrement (« Les plafonds de loyer et de ressources
# mentionnés au 3° du A du I de l'article 199 tricies du code général des
# impôts sont fixés comme suit : », art. 2 terdecies H, vh13 acceptée le
# 2026-12-12) : 11 articles du corpus, tous des annexes du CGI.
_CHAMP = re.compile(
    r"\A[^\n]*\n\s*(Pour l['’]application d[^:\n]{1,300}?"
    r"|(?:Les?|La|L['’])[^\n:]{1,250}?\b(?:mentionnée?s?|prévue?s?|visée?s?)\s+(?:au|à|aux|par)\b"
    r"[^\n:]{0,200}?\bl['’]article\s[^\n:]{1,200}?\b(?:sont|est)\s+(?:fixée?s?|déterminée?s?|calculée?s?)"
    r"[^\n:]{0,40}?)\s*:"
)


def champ_application(contenu: str) -> str | None:
    """Phrase qui borne la portée d'un article (« Pour l'application du … de
    l'article 31 du code général des impôts »), ou None."""
    m = _CHAMP.search(contenu)
    return m.group(1).strip() if m else None


# Acteurs juridiques (qui détient le droit, qui supporte l'obligation). Une
# affirmation qui nomme un acteur absent des articles cités part au juge : le
# NLI fondait « la commune dispose de six mois » sur l'art. 1904 du CGI, où ce
# délai est celui de l'administration fiscale (vh05, 2026-11-04). Un synonyme
# (« preneur » pour « locataire ») ne coûte qu'un appel au juge, pas un refus.
_ACTEURS = re.compile(
    r"\b(commune|maire|préfet|bailleur|locataire|preneur|syndic|syndicat|copropriétaire"
    r"|vendeur|acquéreur|acheteur|notaire|administration|trésor|indivisaire"
    r"|usufruitier|nu-propriétaire|mandataire|caution|organisme)s?\b",
    re.IGNORECASE,
)


def _acteurs(texte: str) -> set[str]:
    """Acteurs juridiques nommés dans un texte, au singulier et en minuscules."""
    return {m.group(1).lower() for m in _ACTEURS.finditer(texte)}


# Exception posée par une affirmation de la réponse (« sauf si… »).
_EXCEPTION = re.compile(r"\bsauf\b|à l'exception|excepté|hormis", re.IGNORECASE)
# Condition, délai ou terme posés par la suite d'une réponse : la réponse
# directe négative qui les précède est relue (CONSIGNE_JUGE_REPONSE_DIRECTE).
# Restreint aux réponses négatives (« ne reste pas tenu », n05) : sans cette
# restriction, 21 réponses acceptées sur ~90 auraient demandé un appel de plus.
_CONDITION = re.compile(
    r"\blorsqu|\bquand\b|\b(?:à|au) défaut\b|\bau plus tard\b|\bjusqu|\btant qu"
    r"|\bsous réserve\b|\bà condition\b|\bà compter\b|\bdans un délai\b",
    re.IGNORECASE,
)
_NEGATION = re.compile(r"\bne\b|\bn'|\bn’|\bnon\b", re.IGNORECASE)
# Réponse directe qui nie un droit ou une obligation dans sa proposition
# principale (« le bailleur ne peut pas exiger… », « ne reste pas tenu »),
# hors phrase qui commence par une condition (« Si l'assemblée ne nomme
# pas… »).
_NEGATION_PRINCIPALE = re.compile(
    r"\b(?:ne|n['’])\s*(?:peu[tv]e?n?t?|doi[tv]e?n?t?|reste(?:nt)?|est|sont|a|ont)\s+(?:pas|plus)\b",
    re.IGNORECASE,
)
_DEBUT_CONDITIONNEL = re.compile(r"^\W*(?:si|lorsqu|quand|sous|lors|dans le cas)\b", re.IGNORECASE)


def _negation_directe_a_relire(affirmations: list[str], affirmation: str) -> bool:
    """La première affirmation nie-t-elle un droit ou une obligation alors que
    la suite pose une condition ou un délai ? Elle part alors au juge même si
    le NLI la fonde, pour la relecture de la réponse directe.

    s02 (2026-12-09, 3 essais sur 3) : « Non, le bailleur ne peut pas exiger
    du colocataire parti et de sa caution qu'ils continuent à payer », suivi de
    la solidarité qui dure jusqu'à six mois après le congé ; le NLI fondait la
    phrase, la relecture prévue pour n05 n'était jamais appelée. Rejoué sur
    744 réponses acceptées des traces : 7 questions concernées."""
    return (
        bool(affirmations)
        and affirmation == affirmations[0]
        and _NEGATION_PRINCIPALE.search(affirmation) is not None
        and _DEBUT_CONDITIONNEL.search(_OUI_NON_TETE.sub("", affirmation)) is None
        and _CONDITION.search(" ".join(affirmations[1:])) is not None
    )
# Nombre d'extraits soumis au NLI pour chaque affirmation, retenus parmi ceux
# qui partagent le plus de mots avec elle : évite de passer tout l'article au
# modèle, ce qui coûterait un passage NLI par extrait.
_EXTRAITS_PAR_AFFIRMATION = 8

# Exception d'un article greffée sur la règle d'un autre : t05 (2026-10-30),
# « sauf étudiant ou apprenti » (art. 22-1, bailleur assuré) rattaché à
# l'interdiction de la cosignature des parents (art. 22-2), accepté.
CONSIGNE_JUGE_FIDELITE = """Tu vérifies si des affirmations sont fondées sur un texte source, dans le \
cadre d'un assistant juridique qui ne doit rien avancer que le texte ne dise \
vraiment.

Les affirmations sont numérotées. Pour chacune, réponds true si le texte source \
l'implique (dit la même chose, même reformulée, y compris le régime indiqué par \
l'intitulé « Situé dans ») ; false sinon (elle va au-delà du texte, le contredit, \
ou n'a pas de rapport avec lui). En droit, le présent de l'indicatif exprime une \
obligation : « un état des lieux est établi » signifie qu'il doit l'être. Si le \
texte réserve la règle à une condition ou à un cas particulier (« quand », \
« lorsque », « toutefois », un régime précis) et que l'affirmation la présente \
comme la règle générale sans cette condition, réponds false. De même si \
l'affirmation rattache à une règle une exception (« sauf… ») que le texte attache \
à une autre règle : chaque exception vaut seulement pour la phrase qui la porte. Un article doté \
d'une ligne « Champ d'application » ne vaut que dans ce cadre : une affirmation \
qui applique sa règle à un autre sujet (celui de la question, par exemple) est \
false.

La réponse complète est fournie seulement pour comprendre les renvois d'une \
affirmation (« ce délai », « il ») : elle n'est pas une source, seul le texte \
source fonde une affirmation.
La question de l'utilisateur, si elle est fournie, décrit sa situation (dates, \
type de bien, décision déjà prise par sa commune…). Une affirmation qui applique \
la règle du texte aux faits de cette situation est fondée si la règle l'est : ces \
faits n'ont pas à figurer dans le texte source. La question ne fonde en revanche \
jamais une règle de droit, une durée, un montant, une condition légale, ni qui \
détient un droit ou supporte une obligation : si le texte donne un délai à \
l'administration, il ne le donne pas à la commune.
Réponds UNIQUEMENT par ce JSON, sans texte autour, une valeur par affirmation \
dans l'ordre :
{"fondees": [true, false, ...]}"""


# Seconde lecture des seules affirmations à exception acceptées par le juge
# groupé : il acceptait une fois sur trois l'exception de l'art. 22-1 greffée
# sur la règle de l'art. 22-2 (t05, 2026-10-31). Recopier la phrase qui porte
# l'exception l'oblige à la lire avant de trancher.
CONSIGNE_JUGE_EXCEPTION = """Tu vérifies des affirmations d'un assistant juridique \
qui posent une règle et une exception (« sauf… », « à l'exception de… »).

Pour chaque affirmation :
1. recopie mot pour mot, depuis le texte source, la phrase qui porte l'exception ;
2. écris la règle que cette phrase soumet à l'exception, avec qui elle vise et ses \
conditions (« le cautionnement ne peut être demandé par un bailleur qui a souscrit \
une assurance ») ;
3. réponds true seulement si la règle de l'affirmation est cette règle-là, avec les \
mêmes personnes et les mêmes conditions ; false si l'affirmation rattache \
l'exception à une autre règle, en omet une condition, ou si aucune phrase du texte \
ne porte cette exception.

Réponds UNIQUEMENT par ce JSON, sans texte autour, un objet par affirmation dans \
l'ordre :
{"verdicts": [{"phrase": "<phrase recopiée>", "regle": "<règle soumise à \
l'exception>", "fondee": true}, ...]}"""


# Seconde lecture de la réponse directe (1re affirmation) quand la suite de la
# réponse pose des conditions ou un délai : n05 (2026-10-31), « ne reste pas
# tenu de payer la part des autres » en tête, puis la solidarité qui dure
# jusqu'au nouveau colocataire ou six mois. Le juge groupé l'acceptait 6/6,
# même averti qu'une nuance plus loin ne rattrape pas une phrase fausse.
CONSIGNE_JUGE_REPONSE_DIRECTE = """Tu vérifies la phrase qui donne la réponse \
directe d'un assistant juridique (la première phrase de sa réponse).

Pour chaque affirmation :
1. recopie mot pour mot, depuis le texte source, la phrase qui fonde cette réponse ;
2. écris la règle de cette phrase, avec ses conditions et ses délais (« la \
solidarité prend fin lorsqu'un nouveau colocataire figure au bail, au plus tard six \
mois après le congé ») ;
3. réponds true si l'affirmation, lue seule, reste vraie au regard de cette règle ; \
false si elle affirme sans réserve ce que la règle ne prévoit que sous une condition, \
après un délai ou jusqu'à un terme, ou si elle la contredit. Les phrases suivantes \
de la réponse ne corrigent pas une première phrase fausse.

Réponds UNIQUEMENT par ce JSON, sans texte autour, un objet par affirmation dans \
l'ordre :
{"verdicts": [{"phrase": "<phrase recopiée>", "regle": "<règle avec ses \
conditions>", "fondee": true}, ...]}"""


CONSIGNE_COMPLETUDE = """Tu relis la réponse d'un assistant juridique destiné à des \
professionnels de l'immobilier. Chaque phrase de la réponse a déjà été vérifiée : \
elle est vraie d'après les articles qu'elle cite. Tu cherches un seul défaut : la réponse \
présente comme la règle commune ce qui n'est qu'un régime d'exception.

Test : un professionnel applique la réponse au cas ordinaire visé par la question \
(location vide, copropriété ordinaire, contribuable sans situation particulière). \
Obtient-il un résultat faux, parce que la réponse :
- donne seulement le chiffre, le délai ou la règle d'une exception, d'une \
dérogation, d'un plafond majoré ou d'un régime particulier (meublé, zone, \
travaux…), sans la règle générale qui s'applique au cas ordinaire ;
- ou donne une règle qui, d'après l'article, ne vaut que sous une condition que \
le cas ordinaire ne remplit pas ;
- ou tait la règle qui répond directement à la question, posée par un article \
récupéré, au profit d'une règle voisine ou de procédure ?
Si oui, la réponse est trompeuse.

Ne sont PAS des défauts : une réponse qui donne la règle générale sans ses \
exceptions ; une liste ou une énumération incomplète ; une modalité de procédure, \
un délai annexe, une sanction ou une précision non demandés par la question. Si \
la question porte elle-même sur l'exception (« dans quels cas… », « en meublé… »), \
la réponse est complète. En cas de doute, la réponse est complète.

Si la réponse est trompeuse, recopie mot pour mot, depuis les articles récupérés, la \
phrase qui pose la règle générale omise ; si elle n'y figure pas, recopie l'intitulé \
du régime particulier signalé plus haut. Sans cette preuve, ton verdict est ignoré.

Réponds UNIQUEMENT par ce JSON, sans texte autour :
{"complete": true, "regle_generale": "", "manque": ""}
ou, si elle est trompeuse :
{"complete": false, "regle_generale": "<phrase recopiée mot pour mot>", \
"manque": "<la règle générale omise, en une phrase, avec son article>"}"""


class _NLI(Protocol):
    """Partie d'un fournisseur NLI utilisée ici : les scores d'implication et
    de contradiction d'extraits de texte source face à une affirmation."""

    def evaluer(self, premisses: list[str], hypothese: str) -> list[ScoreNLI]: ...


def _rattacher(introduction: str | None, element: str) -> str:
    """Élément de liste précédé de l'introduction qui lui donne son sujet.

    « notamment » n'est pas répété quand l'introduction le porte déjà
    (« Elle permet notamment notamment : », vu dans les traces).

    Un intitulé sans sujet (« Cas particuliers », « Précautions ») reste
    rattaché, bien qu'il fasse chuter le NLI sur une phrase exacte (1,00 →
    0,00) : essayé le 2026-10-24, l'élément seul a été validé par le NLI
    sans juge alors qu'il était faux (q56 : préavis du locataire « 3 ou 6
    mois », le délai de 6 mois est celui du bailleur) ou sans sujet (q28 :
    « Gestion immobilière. »). Mieux vaut un appel au juge de trop."""
    if not introduction:
        return element
    if re.search(r"\bnotamment$", introduction, re.IGNORECASE):
        return f"{introduction} : {element}"
    return f"{introduction} notamment : {element}"


def _forme_affirmation(phrase: str) -> str:
    """Phrase débarrassée de ce qui n'est pas à vérifier : « Oui, » en tête,
    formule d'attribution, référence d'article (cf. les expressions plus haut)."""
    return _REFERENCE_ENTRE_PARENTHESES.sub(
        "", _SELON_ARTICLE.sub("", _ATTRIBUTION.sub("", _OUI_NON.sub("", phrase)))
    ).strip()


def _decouper_en_affirmations(texte: str) -> list[str]:
    """Affirmations de la réponse, sans les références d'article (cf.
    _phrases_de_reponse)."""
    affirmations = [_forme_affirmation(a) for a in _phrases_de_reponse(texte)]
    # Une ligne faite seulement de ponctuation (un guillemet fermant « » »)
    # n'affirme rien, une question non plus (« Qui peut encaisser l'acompte ? »,
    # q54, 2026-10-23).
    return [
        a
        for a in affirmations
        if re.search(r"\w", a) and not _SANS_CONTENU.match(a) and not a.endswith("?")
        and not _ANNONCE_SANS_CONTENU.match(a)
    ]


def _phrases_de_reponse(texte: str) -> list[str]:
    """Découpe une réponse en affirmations, une par phrase ou par élément de
    liste.

    Une décomposition par phrase reste une approximation d'une décomposition
    en affirmations atomiques (une phrase peut porter plusieurs faits, cf.
    RAGAS faithfulness) — suffisante pour un garde-fou rapide en ligne, sans
    appel de modèle supplémentaire pour la décomposition elle-même.

    Les listes demandent un traitement à part : « Les missions du syndic
    sont : » n'affirme rien seule, et « Conserver l'immeuble » n'a pas de
    sujet. Chaque élément de liste est donc rattaché à la phrase qui
    l'introduit (celle qui se termine par « : »), pour former une affirmation
    complète que le NLI peut vérifier.

    Une liste écrite sur une seule ligne est d'abord remise à raison d'un
    élément par ligne : vérifiée d'un bloc, elle passait grâce à ses éléments
    exacts même quand l'un d'eux était faux (mesuré sur q22 le 2026-10-03 :
    implication 0,99 pour trois missions dont une prêtée à tort au syndic).
    """
    texte = _TITRE.sub("", _ITALIQUE.sub(r"\1", _GRAS.sub("", _TITRE_GRAS.sub("", texte))))
    affirmations: list[str] = []
    introduction: str | None = None
    # Introduction de la liste principale, rétablie après une sous-liste.
    introduction_principale: str | None = None
    for ligne in _PUCE_EN_LIGNE.sub("\n", texte).splitlines():
        if not ligne.strip():
            continue
        if _PUCE.match(ligne):
            if not ligne[:1].isspace():
                introduction = introduction_principale
            # Un élément de plusieurs phrases donne une affirmation par phrase ;
            # seule la première porte l'introduction de la liste.
            element = _PUCE.sub("", ligne).strip()
            sous_introduction: str | None = None
            for rang, phrase in enumerate(p.strip() for p in _SEPARATEUR_PHRASE.split(element)):
                if not phrase:
                    continue
                if phrase.endswith(":"):
                    # « 3. Saisine du juge : … Le juge peut : » puis une
                    # sous-liste : la phrase introduit les éléments suivants
                    # et n'affirme rien seule (q16, refus à tort le 2026-10-05).
                    sous_introduction = phrase[:-1].strip()
                    continue
                affirmations.append(_rattacher(introduction, phrase) if rang == 0 else phrase)
            if sous_introduction:
                introduction = sous_introduction
            continue
        for phrase in _SEPARATEUR_PHRASE.split(ligne.strip()):
            phrase = phrase.strip()
            if not phrase:
                continue
            if phrase.endswith(":"):
                introduction = introduction_principale = phrase[:-1].strip()
                continue
            introduction = introduction_principale = None
            affirmations.append(phrase)
    # Phrases telles qu'écrites, références d'article comprises : la
    # vérification les retire (_forme_affirmation), _acteur_hors_article en a
    # besoin.
    return affirmations


def _phrases_source(contexte: str) -> list[tuple[str | None, str]]:
    """Découpe un article en phrases, chacune avec l'introduction de
    l'énumération à laquelle elle appartient (ou None).

    Les textes issus de PDF gardent les retours à la ligne de la mise en page,
    y compris au milieu d'une phrase : les lignes sont donc recollées avant la
    découpe, seule la ponctuation marque une fin de phrase.

    Dans une énumération légale (« … doivent préciser : » puis des éléments
    terminés par « ; »), un élément seul n'a pas de sujet. L'introduction reste
    attachée aux éléments jusqu'au point qui clôt l'énumération. Un élément
    peut lui-même contenir un point (« a) … à l'article 24. Lorsque … ; ») :
    l'élément suivant (« b) », « 2° ») reprend alors la dernière introduction.
    """
    texte = " ".join(ligne.strip() for ligne in contexte.splitlines() if ligne.strip())
    phrases: list[tuple[str | None, str]] = []
    introduction: str | None = None
    derniere_introduction: str | None = None
    for phrase in _SEPARATEUR_PHRASE_SOURCE.split(texte):
        phrase = phrase.strip()
        if not phrase:
            continue
        if introduction is None and _ELEMENT_ENUMERATION.match(phrase):
            introduction = derniere_introduction
        phrases.append((introduction, phrase))
        if phrase.endswith(":"):
            introduction = derniere_introduction = phrase
        elif phrase.endswith((".", "!", "?")):
            introduction = None
    return phrases


def _extraits(contextes: list[str]) -> list[str]:
    """Découpe les articles en extraits de quelques phrases consécutives, qui
    se chevauchent (fenêtre glissante d'une phrase) pour qu'aucune phrase ne
    soit séparée de ses voisines immédiates.

    Un extrait qui commence au milieu d'une énumération reprend en tête
    l'introduction de celle-ci, pour que le NLI sache de quoi parlent les
    éléments.

    Chaque énumération assez courte donne en plus un extrait complet
    (introduction et tous ses éléments) : une affirmation qui résume toute la
    liste ne peut être impliquée par une fenêtre de trois phrases."""
    extraits: list[str] = []
    for contexte in contextes:
        phrases = _phrases_source(contexte)
        n = _PHRASES_PAR_EXTRAIT
        debuts = range(max(len(phrases) - n + 1, 1)) if phrases else range(0)
        for i in debuts:
            fenetre = phrases[i : i + n]
            introduction = fenetre[0][0]
            textes = [texte for _, texte in fenetre]
            if introduction:
                textes.insert(0, introduction)
            extraits.append(" ".join(textes))
        elements: dict[str, list[str]] = {}
        for introduction, texte in phrases:
            if introduction:
                elements.setdefault(introduction, []).append(texte)
        for introduction, textes in elements.items():
            complet = " ".join([introduction, *textes])
            if len(textes) > n - 1 and len(complet) <= _LONGUEUR_MAX_ENUMERATION:
                extraits.append(complet)
    return [e for e in extraits if e]


def _preselectionner(extraits: list[str], affirmation: str) -> list[str]:
    """Extraits partageant le plus de mots avec l'affirmation (même
    tokenisation française que l'index BM25 : accents, racines, mots vides).

    Un tri rapide qui ne coûte aucun passage de modèle : sur un article de
    150 extraits, seuls les plus proches sont confiés au NLI."""
    mots = set(tokeniser_fr(affirmation))
    return sorted(extraits, key=lambda e: -len(mots & set(tokeniser_fr(e))))[
        :_EXTRAITS_PAR_AFFIRMATION
    ]


def _articles_cites(
    reponse: ReponseGeneree, resultats: list[_ResultatRecherche]
) -> list[_ResultatRecherche]:
    """Articles cités par la réponse, à confronter aux affirmations.

    Restreint aux articles réellement cités : c'est leur contenu, et non celui
    de tous les articles récupérés, que la réponse est censée refléter. Repli
    sur tous les articles récupérés si aucune citation ne correspond (ne
    devrait pas arriver après verifier_citations, mais garde la fonction
    utilisable seule).
    """
    cites = {(c.doc_id, str(c.article)) for c in reponse.citations}
    articles = [
        r for r in resultats if (r.doc_id, str(r.metadata.get("article"))) in cites
    ]
    return articles or list(resultats)


def _contextes_cites(
    reponse: ReponseGeneree, resultats: list[_ResultatRecherche]
) -> list[str]:
    """Textes des articles cités par la réponse (cf. _articles_cites)."""
    return [r.content for r in _articles_cites(reponse, resultats)]


def _juger_fidelite(
    affirmations: list[str],
    contexte: str,
    llm: LLM,
    reponse_complete: str = "",
    question: str = "",
) -> list[bool]:
    """Repli pour les affirmations que le NLI n'a pas validées : demande à un
    LLM si le texte source fonde chacune d'elles.

    Toutes les affirmations douteuses d'une réponse partent dans un seul
    appel : le quota gratuit de Groq ne permet pas un appel par phrase. Une
    réponse illisible, ou qui ne donne pas une décision par affirmation, est
    traitée comme non fondée, par prudence dans un domaine réglementé.

    La réponse complète accompagne les affirmations : une phrase découpée
    (« Ce délai est réduit à un mois… ») ne dit pas seule de quoi elle parle,
    et le juge la rejetait à tort (mesuré sur q02 le 2026-10-03).

    La question accompagne aussi les affirmations : une réponse qui reprend la
    situation de l'utilisateur (« logements de plus de 40 ans », v089 ; « si
    ma commune a voté », v102) était rejetée, ces faits ne figurant pas dans
    le texte source (2026-11-04)."""
    liste = "\n".join(f"{i}. {a}" for i, a in enumerate(affirmations, 1))
    message = ""
    if question:
        message += f"Question de l'utilisateur (sa situation) :\n{question}\n\n"
    message += f"Texte source :\n{contexte}\n\n"
    if reponse_complete:
        message += f"Réponse complète (pour comprendre les renvois) :\n{reponse_complete}\n\n"
    message += f"Affirmations à vérifier :\n{liste}"
    brut = llm.generer(CONSIGNE_JUGE_FIDELITE, message)
    try:
        fondees = json.loads(brut).get("fondees")
    except (json.JSONDecodeError, AttributeError, TypeError):
        return [False] * len(affirmations)
    if not isinstance(fondees, list) or len(fondees) != len(affirmations):
        return [False] * len(affirmations)
    return [f is True for f in fondees]


def _juger_exceptions(
    affirmations: list[str],
    contextes: list[str],
    texte_cite: str,
    llm: LLM,
    consigne: str = CONSIGNE_JUGE_EXCEPTION,
) -> list[bool]:
    """Seconde lecture des affirmations acceptées par le juge groupé :
    affirmations à exception (CONSIGNE_JUGE_EXCEPTION) ou réponse directe
    suivie de conditions (CONSIGNE_JUGE_REPONSE_DIRECTE).

    Le verdict compte seulement si la phrase recopiée se retrouve dans un
    article cité, comme une citation. Sans preuve, ou réponse illisible,
    l'affirmation garde le verdict du juge groupé : ce contrôle s'ajoute à
    lui et ne doit pas refuser sur un échec technique."""
    liste = "\n".join(f"{i}. {a}" for i, a in enumerate(affirmations, 1))
    message = f"Texte source :\n{texte_cite}\n\nAffirmations à vérifier :\n{liste}"
    try:
        verdicts = json.loads(llm.generer(consigne, message)).get("verdicts")
    except (json.JSONDecodeError, AttributeError, TypeError):
        return [True] * len(affirmations)
    if not isinstance(verdicts, list) or len(verdicts) != len(affirmations):
        return [True] * len(affirmations)
    fondees = []
    for v in verdicts:
        phrase = str(v.get("phrase") or "").strip() if isinstance(v, dict) else ""
        prouve = bool(phrase) and any(
            _passage_present(phrase, c, SEUIL_CITATION) for c in contextes
        )
        fondees.append(not (prouve and v.get("fondee") is False))
    return fondees


# Montant de la réponse : nombre (chiffres groupés par trois avec une espace,
# décimales après la virgule) suivi d'une unité monétaire ou de pourcentage.
_ESPACE_CHIFFRES = r"[   ]"
_MONTANT = re.compile(
    rf"(?<![\d,])(\d{{1,3}}(?:{_ESPACE_CHIFFRES}\d{{3}})+|\d+)(?:,(\d+))?{_ESPACE_CHIFFRES}*"
    r"(?:€|euros?\b|%|pour\s*cent)",
    re.IGNORECASE,
)
# Nombre d'un article : les groupes de chiffres peuvent y être séparés par un
# retour à la ligne de la mise en page PDF (« 1 300\n000 € »).
_NOMBRE_SOURCE = re.compile(r"(?<![\d,])(\d{1,3}(?:\s\d{3})+|\d+)(?:,(\d+))?")


def _valeur(entier: str, decimales: str | None) -> str:
    """Forme comparable d'un nombre : chiffres sans espaces, décimales sans
    zéros finaux (« 0,50 » et « 0,5 » se valent)."""
    decimales = (decimales or "").rstrip("0")
    return re.sub(r"\D", "", entier) + (f",{decimales}" if decimales else "")


# Comparaison d'un montant de la question à un seuil : « 480 000 €, donc
# inférieur à 500 000 € ». Sens : True si le premier montant doit être le plus
# petit.
_COMPARATEURS = (
    (re.compile(r"inf[ée]rieure?s?(?: ou [ée]gale?s?)? (?:à|au)|en dessous d|en-dessous d"
                r"|sous le seuil|ne d[ée]passe pas|n'exc[èe]de pas|moins de|au plus", re.IGNORECASE), True),
    (re.compile(r"sup[ée]rieure?s?(?: ou [ée]gale?s?)? (?:à|au)|au-dessus d|d[ée]passe|exc[èe]de"
                r"|plus de|au moins", re.IGNORECASE), False),
)
# Mots d'une conséquence juridique : la phrase dit plus qu'une comparaison.
_CONSEQUENCE = re.compile(
    r"exon[ée]r|imposab|impos[ée]|tax|d[ûu]e?s?\b|doit|doivent|peut|peuvent|droit|appliqu"
    r"|b[ée]n[ée]fici|soumis|redevable|payer|condition|sauf",
    re.IGNORECASE,
)
MOTS_MAX_COMPARAISON = 25


def _comparaison_exacte(affirmation: str, question: str, contextes: list[str]) -> bool:
    """L'affirmation ne fait que comparer un montant de la question à un
    montant d'un article cité, et la comparaison est juste.

    « Dans votre situation, le prix de cession est de 480 000 €, donc
    inférieur à 500 000 € » était retirée par le juge (test réel du
    2026-12-19), alors que l'arithmétique se vérifie sans LLM. Seule une
    phrase courte sans conséquence juridique (« exonéré », « doit »…) est
    admise ; la grandeur comparée est contrôlée à part (grandeur_confondue)."""
    if len(affirmation.split()) > MOTS_MAX_COMPARAISON or _CONSEQUENCE.search(affirmation):
        return False
    montants = _montants_euros(affirmation)
    if len(montants) != 2:
        return False
    donnes = set(_montants_euros(question))
    source = {v for c in contextes for v in _montants_euros(c)}
    premier, second = montants
    if not (premier in donnes and second in source):
        return False
    for motif, plus_petit in _COMPARATEURS:
        if motif.search(affirmation):
            return premier <= second if plus_petit else premier >= second
    return False


def _calculs_sur_la_question(reponse: str, question: str) -> set[str]:
    """Écarts et sommes exacts de deux montants en euros de la question.

    « La plus-value (480 000 € – 180 000 € = 300 000 €) », ou « une
    plus-value de 300 000 € » : 300 000 € n'est dans aucun article, mais
    c'est l'écart exact de deux montants donnés par l'utilisateur ; cette
    arithmétique se vérifie sans LLM, opération écrite ou non (test réel du
    2026-12-19 : la phrase qui appliquait la règle à la vente, retirée pour
    ce montant, ne laissait que la citation de l'article). Ce que la phrase
    en conclut reste jugé comme toute affirmation. Un calcul sur un montant
    d'article (« 6 % × 5 = 30 % », q42) n'est pas admis."""
    donnes = sorted(set(_montants_euros(question)))
    return {
        str(v)
        for i, a in enumerate(donnes)
        for b in donnes[i + 1:]
        for v in (b - a, a + b)
    }


def _montant_inconnu(
    reponse: str, contextes: list[str], question: str = ""
) -> str | None:
    """Premier montant (€, %) de la réponse qu'aucun article cité ne contient.

    Le NLI et le juge validaient des montants déformés : « supérieure à
    1 300 € » pour « 1 300 000 € » dans le barème de l'IFI (q48, réponse
    fausse acceptée le 2026-10-23). Une comparaison exacte des chiffres ne
    laisse pas passer ce genre d'erreur. Mesuré hors ligne sur 570 réponses
    acceptées des traces : 6 signalées, l'erreur de q48 et des montants
    calculés par le rédacteur (« 6 % × 5 = 30 % »), qu'aucun article ne fonde.
    Un montant égal à un nombre de l'article plus un est admis : « de
    800 001 € à… » reformule « supérieure à 800 000 € ».

    Ce contrôle tient lieu de consigne au rédacteur : la règle « recopie
    chaque montant, n'en calcule aucun » le faisait refuser des questions
    à taux (q42, 3 refus sur 3 avec la règle, 3 réponses sur 3 sans elle,
    2026-10-24)."""
    source: set[str] = set()
    for contexte in contextes:
        for m in _NOMBRE_SOURCE.finditer(contexte):
            valeur = _valeur(m.group(1), m.group(2))
            source.add(valeur)
            if "," not in valeur:
                source.add(str(int(valeur) + 1))
    # Zéro (« la taxe est de 0 € » après une exonération totale) : aucun
    # chiffre d'article ne peut être déformé en zéro ; la phrase reste jugée.
    source |= _calculs_sur_la_question(reponse, question) | {"0"}
    for m in _MONTANT.finditer(reponse):
        if _valeur(m.group(1), m.group(2)) not in source:
            return m.group(0).strip()
    return None


# Passage mis entre guillemets dans le texte de la réponse (« … », “ … ” ou
# " … "). En dessous de MOTS_MIN_GUILLEMETS mots, c'est un terme repris
# (« délégation de vote ») plutôt qu'une citation.
_GUILLEMETS = re.compile(r"«\s*([^«»]+?)\s*»|“([^“”]+?)”|\"([^\"]+?)\"")
MOTS_MIN_GUILLEMETS = 5


def _guillemets_inconnus(reponse: str, contextes: list[str]) -> str | None:
    """Premier passage entre guillemets du texte de la réponse qu'aucun article
    cité ne contient.

    Seules les citations de la liste `citations` étaient vérifiées : le texte
    rédigé pouvait présenter entre guillemets une phrase réécrite comme si
    elle venait de la loi. Sur t02 (2026-10-29), « si le bailleur manifeste sa
    volonté … est réputé avoir renoncé » inversait l'article 17-1 (« À défaut
    de manifester sa volonté … ») et la réponse était acceptée. Le passage est
    comparé aux articles mot à mot (_passage_mot_a_mot) : la comparaison des
    citations, qui tolère 15 % d'écart, acceptait l'inversion de t02.
    Rejoué sur 130 réponses acceptées des traces : t02 seule signalée."""
    for m in _GUILLEMETS.finditer(reponse):
        # Un ajout entre crochets (« jusqu'à [la fin du bail] ») est une
        # précision du rédacteur : traité comme une coupure.
        passage = re.sub(r"\[[^\]]*\]", " … ", next(g for g in m.groups() if g))
        if len(_normaliser(passage).split()) < MOTS_MIN_GUILLEMETS:
            continue
        if not any(_passage_mot_a_mot(passage, c) for c in contextes):
            return passage
    return None


# Marque d'énumération en tête de ligne d'un article, par famille : chiffre
# romain (« II. - »), numéro (« 3° »), lettre (« b) »), numéro à point (« 2. »).
_MARQUES_ENUMERATION = (
    ("romain", re.compile(r"^[IVX]+\s*\.")),
    ("degre", re.compile(r"^\d+\s*°")),
    ("lettre", re.compile(r"^[a-z]\s*\)")),
    ("point", re.compile(r"^\d+\s*\.")),
)


def _famille_enumeration(ligne: str) -> str | None:
    return next((nom for nom, motif in _MARQUES_ENUMERATION if motif.match(ligne)), None)


# Condition sautée par une coupure « … » à l'intérieur d'une phrase de
# l'article (forme normalisée : sans accents ni ponctuation).
# Le saut doit s'ouvrir sur la condition : « et, lorsqu'il s'agit de
# personnes morales, … » ajoute un autre cas (q27, q30), il ne borne pas la
# règle citée ; un élément d'énumération sauté non plus (q29).
_CONDITION_SAUTEE = re.compile(
    r"^\s*(?:si|lorsque|lorsqu|a condition|sous reserve|sauf|pour autant que"
    r"|dans la mesure ou|en cas de|uniquement|seulement)\b"
)
CARACTERES_MAX_SAUT = 400


def _condition_sautee_dans_la_phrase(morceaux: list[str], contenu: str) -> str | None:
    """Texte qu'une coupure « … » saute entre deux morceaux consécutifs de la
    même phrase de l'article, s'il pose une condition.

    Test réel du 2026-12-19 : « calculée… suivant les règles des articles
    150 U à 150 VH » (art. 151 sexies) sautait « si le bien cédé a figuré
    […] dans le patrimoine privé du contribuable » ; la réponse appliquait
    au fonds de commerce une règle réservée aux biens passés par le
    patrimoine privé. Chaque morceau figurait dans l'article, la citation
    était acceptée. Seul un saut court (une phrase) qui s'ouvre sur la
    condition est signalé : rejoué sur 1 397 réponses acceptées des traces,
    aucune signalée (4 avec un marqueur n'importe où dans le saut, toutes
    justes)."""
    texte = _normaliser(contenu)
    debut = 0
    for a, b in pairwise(morceaux):
        i = texte.find(a, debut)
        if i < 0:
            return None
        fin_a = i + len(a)
        j = texte.find(b, fin_a)
        if j < 0:
            return None
        saut = texte[fin_a:j]
        if 0 < len(saut) <= CARACTERES_MAX_SAUT and _CONDITION_SAUTEE.search(saut):
            return saut.strip()
        debut = fin_a
    return None


def _condition_coupee(passage: str, contenu: str) -> str | None:
    """En-tête de sous-liste que la coupure « … » d'une citation saute.

    v182 (2026-12-01) : « … d'une condamnation définitive … 11° Banqueroute »
    sautait « II. - A une peine d'au moins trois mois d'emprisonnement sans
    sursis pour : », la condition sous laquelle la banqueroute interdit
    d'exercer ; chaque morceau figurait bien dans l'article, la citation était
    acceptée, et la réponse « Non » aussi (simple amende : la réponse est
    « Oui »). Seul compte un en-tête numéroté qui finit par « : » et dont la
    sous-liste court jusqu'au morceau suivant : une introduction générale
    sautée (« les décisions concernant : … f) ») est déjà dans le premier
    morceau. Rejoué sur les traces : v182 seule signalée."""
    morceaux = [m for m in (_normaliser(x) for x in re.split(r"\[?(?:\.{3}|…)\]?", passage)) if m]
    if len(morceaux) < 2:
        return None
    sautee = _condition_sautee_dans_la_phrase(morceaux, contenu)
    if sautee:
        return sautee
    lignes = [ligne.strip() for ligne in contenu.splitlines()]
    normees = [_normaliser(ligne) for ligne in lignes]
    positions: list[int] = []
    debut = 0
    for morceau in morceaux:
        mots = morceau.split()
        tete, fin = " ".join(mots[:4]), " ".join(mots[-4:])
        i = next((k for k in range(debut, len(normees)) if tete in normees[k] or fin in normees[k]), None)
        if i is None:
            return None
        positions.append(i)
        debut = i
    for a, b in pairwise(positions):
        ouvert: tuple[str, str] | None = None
        # La ligne du morceau suivant compte aussi, pour fermer seulement.
        for k in range(a + 1, b + 1):
            ligne = lignes[k]
            famille = _famille_enumeration(ligne)
            if famille is None:
                continue
            if ligne.endswith(":") and k < b:
                ouvert = (famille, ligne)
            elif ouvert and famille == ouvert[0]:
                # Élément de même rang que l'en-tête (« III. - … ») : la
                # sous-liste ouverte est close avant le morceau suivant.
                ouvert = None
        if ouvert:
            return ouvert[1]
    return None


def _conditions_coupees(reponse: ReponseGeneree, contextes: list[str]) -> tuple[str, str] | None:
    """Première citation (liste `citations` ou passage entre guillemets du
    texte) dont la coupure saute une condition, avec l'en-tête sauté."""
    passages = [c.passage for c in reponse.citations]
    passages += [next(g for g in m.groups() if g) for m in _GUILLEMETS.finditer(reponse.reponse)]
    for passage in passages:
        for contenu in contextes:
            entete = _condition_coupee(passage, contenu)
            if entete:
                return passage, entete
    return None


# Passage cité qui s'ouvre sur une condition (« En l'absence de notification
# dans le délai de six mois …, ») : la condition, jusqu'à la première virgule.
_TETE_CONDITION = re.compile(
    r"^\s*«?\s*((?:en l['’]absence d|[àa] défaut d|lorsqu|si |s['’]il|en cas d"
    r"|dans le cas où|faute d)[^,;:]{5,250}),\s*",
    re.IGNORECASE,
)
_DUREE = re.compile(
    r"\b(?:\d+|une?|deux|trois|quatre|cinq|six|sept|huit|neuf|dix|douze|quinze|trente)"
    r"\s+(?:jours?|mois|ans?|années?|semaines?)\b",
    re.IGNORECASE,
)


def _conditions_de_delai_ecartees(
    reponse: ReponseGeneree, question: str
) -> list[tuple[Citation, str]]:
    """Citations dont la règle vaut pour un délai que la situation n'a pas.

    v054 (2026-12-04) : question sur des documents non remis « dans les quinze
    jours » ; la réponse ajoutait les suites prévues « En l'absence de
    notification dans le délai de six mois » (autre alinéa, autre délai),
    sans cette condition. NLI et juge l'acceptaient. Signalée quand la
    condition d'ouverture du passage pose un délai absent de la réponse et de
    la question, et que la question pose un autre délai. Un délai seulement
    reformulé (« dans le mois » pour « d'un mois », v163), ou une question
    sans délai (x031, t11 : délai de la condition omis, sans autre délai en
    face) ne sont pas signalés.
    Rejoué sur 1 097 réponses acceptées des traces : v054 seule."""
    situation = f"{reponse.reponse} {question}".lower()
    delais_question = {d.group(0).lower() for d in _DUREE.finditer(question)}
    ecartees: list[tuple[Citation, str]] = []
    for citation in reponse.citations:
        tete = _TETE_CONDITION.match(citation.passage)
        if tete is None:
            continue
        manquants = {
            d.group(0).lower() for d in _DUREE.finditer(tete.group(1)) if d.group(0).lower() not in situation
        }
        if manquants and delais_question - manquants:
            ecartees.append((citation, tete.group(1)))
    return ecartees


_NOMBRES = {
    "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7,
    "huit": 8, "neuf": 9, "dix": 10, "douze": 12, "quinze": 15, "trente": 30,
}
_JOURS_PAR_UNITE = {"jour": 1, "semaine": 7, "mois": 30, "an": 365, "année": 365}
# Durée écoulée dans la situation : « parti il y a 2 mois », « depuis trois semaines ».
_UNE_DUREE = (
    r"(?:\d+|une?|deux|trois|quatre|cinq|six|sept|huit|neuf|dix|douze|quinze|trente)"
    r"\s+(?:jours?|mois|ans?|années?|semaines?)\b"
)
_DUREE_ECOULEE = re.compile(
    r"\b(?:il y a|depuis|ça fait|cela fait)\s+(?:presque |environ |moins de )?(" + _UNE_DUREE + r")",
    re.IGNORECASE,
)
# Délai fixé par un passage : « au plus tard à l'expiration d'un délai de six mois ».
_DELAI_DU_TEXTE = re.compile(
    r"(?:délai d['’e]\s*|au plus tard\D{0,40}?|pendant\s+)(" + _UNE_DUREE + r")",
    re.IGNORECASE,
)


def _en_jours(duree: str) -> int:
    """« 2 mois » → 60 ; « six mois » → 180 (ordre de grandeur, mois = 30 jours)."""
    nombre, unite = duree.lower().split(None, 1)
    n = int(nombre) if nombre.isdigit() else _NOMBRES[nombre]
    unite = "mois" if unite.startswith("mois") else unite.rstrip("s")
    return n * _JOURS_PAR_UNITE.get(unite, 30)


def delai_non_ecoule(reponse: ReponseGeneree, question: str) -> tuple[str, str] | None:
    """(durée de la question, délai du texte) quand la réponse conclut par la
    négative alors que la durée écoulée reste sous le délai d'un passage cité.

    s02 (2026-12-09) : colocataire « parti il y a 2 mois » ; la réponse citait
    la règle exacte (solidarité éteinte « au plus tard à l'expiration d'un
    délai de six mois après la date d'effet du congé ») mais ouvrait sur
    « Non, le bailleur ne peut pas exiger… » ; NLI et juge (120b compris,
    4/4) l'acceptaient. Rejoué sur les traces (15 réponses à durée écoulée) :
    s02 seule signalée."""
    if reponse.refus:
        return None
    ecoulee = _DUREE_ECOULEE.search(question)
    if ecoulee is None:
        return None
    tete, negatif = _sens_premiere_phrase(reponse.reponse)
    if not ((tete == "non") if tete else negatif):
        return None
    for citation in reponse.citations:
        for delai in _DELAI_DU_TEXTE.finditer(citation.passage):
            if _en_jours(ecoulee.group(1)) < _en_jours(delai.group(1)):
                return ecoulee.group(1), delai.group(1)
    return None


def corriger_delai_non_ecoule(reponse: ReponseGeneree, question: str) -> ReponseGeneree:
    """Conclusion négative retirée quand le délai du texte n'est pas écoulé
    (delai_non_ecoule) ; la règle citée reste, suivie d'une note sans appel
    LLM. Rien d'autre que la conclusion : refus."""
    trouve = delai_non_ecoule(reponse, question)
    if trouve is None:
        return reponse
    duree, delai = trouve
    reste = re.split(r"(?<=[.!?])\s+", reponse.reponse.strip(), maxsplit=1)
    if len(reste) < 2 or not reste[1].strip():
        return ReponseGeneree(
            refus=True,
            motif=f"conclusion négative alors que le délai de {delai} du texte cité n'est pas écoulé",
        )
    note = (
        f"À noter : la situation décrite ({duree}) reste en deçà du délai de {delai} "
        "fixé par le texte cité."
    )
    return reponse.model_copy(update={"reponse": f"{reste[1].strip()}\n\n{note}"})


# « L'impôt est dû par la société » : la personne désignée comme débitrice.
_DU_PAR = re.compile(
    r"\b(?:dû|due|dus|dues|redevables?)\s+(?:\S+\s+){0,2}?par\s+"
    r"(?:la |le |les |l['’]|chaque |cette |ce )?([\w-]+)",
    re.IGNORECASE,
)


# Renvoi « ledit / desdites … » du passage cité (v046, 2026-12-13 : « par
# rapport à l'ensemble des valeurs desdites parties », c.-à-d. des parties
# privatives, rendu par « des parties communes » ; accepté par le NLI).
_LEDIT = re.compile(
    r"\b(?:ledit|ladite|lesdits|lesdites|dudit|desdits|desdites|audit|auxdits|auxdites)\s+(\w+)"
)
_PAS_ADJECTIF = {"de", "du", "des", "d", "et", "ou", "a", "par", "telle", "tel"}


def _singulier(mot: str) -> str:
    return mot.removesuffix("s")


def _renvoi_mal_rendu_dans(affirmation: str, passage: str) -> bool:
    """« desdites parties » du passage rendu dans l'affirmation par un autre
    nom qualifié que son antécédent (dernier « parties X » qui le précède).
    Le renvoi est situé par les trois mots du passage qui le précèdent."""
    texte = " " + _normaliser(affirmation) + " "
    normal = _normaliser(passage)
    for m in _LEDIT.finditer(normal):
        nom = _singulier(m.group(1))
        avant = normal[: m.start()].split()
        antecedent = next(
            (
                _singulier(avant[k + 1])
                for k in range(len(avant) - 2, -1, -1)
                if _singulier(avant[k]) == nom and avant[k + 1] not in _PAS_ADJECTIF
            ),
            None,
        )
        contexte = " ".join(avant[-3:])
        debut = texte.find(" " + contexte + " ")
        if antecedent is None or len(avant) < 3 or debut < 0:
            continue
        suite = texte[debut + len(contexte) + 2 :].split()[:4]
        if suite and _LEDIT.match(" ".join(suite)):
            continue  # renvoi recopié tel quel
        for j in range(len(suite) - 1):
            if _singulier(suite[j]) == nom:
                adjectif = _singulier(suite[j + 1])
                if adjectif != antecedent and adjectif not in _PAS_ADJECTIF:
                    return True
                break
    return False


def _renvoi_mal_rendu(affirmations: list[str], passages: list[str]) -> list[str]:
    """Affirmations qui rendent mal un renvoi « ledit / desdites » d'un
    passage cité. Rejoué sur 1 238 réponses des traces : v046 seule."""
    return [a for a in affirmations if any(_renvoi_mal_rendu_dans(a, p) for p in passages)]


def _payeur_pris_pour_debiteur(affirmations: list[str], contextes: list[str]) -> list[str]:
    """Affirmations qui disent dû par celui que l'article fait seulement payer.

    y048 (2026-12-04) : « l'impôt … est dû par la société » ; l'art. 150 VF
    dit l'impôt « versé par … la société » (I) et « dû au prorata des droits
    sociaux détenus par les associés » (II). Le NLI fondait l'affirmation
    (mêmes mots). Signalée quand les articles cités disent la personne
    « versé / acquitté / payé par » sans jamais la dire débitrice (« dû …
    par » dans les douze mots). Rejoué sur 1 097 réponses acceptées : y048
    seule (q25, « dues par le vendeur », non signalée)."""
    texte = " ".join(contextes)
    signalees: list[str] = []
    for affirmation in affirmations:
        for m in _DU_PAR.finditer(affirmation):
            personne = re.escape(m.group(1).lower()) + r"s?\b"
            dette = re.search(
                r"\b(?:dû|due|dus|dues|redevables?)\b(?:\W+\w+){0,12}?\W+" + personne, texte, re.IGNORECASE
            )
            paie = re.search(
                r"\b(?:versée?s?|acquittée?s?|payée?s?)\s+par\b(?:\W+\w+){0,8}?\W+" + personne,
                texte, re.IGNORECASE,
            )
            if paie and not dette:
                signalees.append(affirmation)
                break
    return signalees


# « le juge peut autoriser l'administrateur provisoire à céder » : pouvoir
# soumis à l'autorisation d'un tiers ; groupe 1 = verbe autorisé.
_PEUT_AUTORISER = re.compile(
    r"\b(?:peut|peuvent|pourra|pourront)\s+(?:\S+\s+){0,3}?autoriser\s+(?:\S+\s+){0,6}?à\s+(\w+)",
    re.IGNORECASE,
)


def _autorisation_omise(reponse_texte: str, affirmations: list[str], passages: list[str]) -> list[str]:
    """Affirmations qui donnent comme pouvoir direct ce que le passage cité
    soumet à une autorisation (« le juge peut autoriser X à céder » rendu par
    « X peut céder »), quand la réponse ne parle d'autorisation nulle part.

    z032 (2026-12-16) : acceptée par le NLI, le juge et, à un tirage, Kimi.
    Rejoué sur 941 réponses acceptées des traces : z032 seule."""
    if "autoris" in reponse_texte.lower():
        return []
    verbes = {m.group(1).lower()[:5] for m in _PEUT_AUTORISER.finditer(" ".join(passages))}
    return [a for a in affirmations if any(v in a.lower() for v in verbes)]


# Article donné comme source d'une affirmation : « (article 1739) »,
# « selon l'article 15 », « l'article 15 prévoit ». Pas « la présomption de
# l'article 1731 » (y012, juste : l'article y est l'objet de la phrase).
_NUMERO = r"((?:[LRD]\.?\s*)?\d+(?:[-‑]\d+)*(?:\s+(?:bis|ter|quater|[A-Z]))?)\b"
_ARTICLE_NOMME = re.compile(
    r"\(\s*(?:[^()]*,\s*)?art(?:icle|\.)\s*" + _NUMERO
    + r"|(?:selon|d['’]après|conformément à|en vertu de)\s+l['’]article\s+" + _NUMERO
    + r"|\bl['’]article\s+" + _NUMERO
    + r"(?=\s+(?:dispose|prévoit|précise|indique|énonce|pose))",
    re.IGNORECASE,
)
# Mêmes personnes sous deux noms : l'affirmation peut reprendre l'un ou l'autre.
_SYNONYMES_ACTEURS = {"preneur": "locataire", "acheteur": "acquéreur"}


_SUJET = re.compile(
    r"(?:^|[,;]\s*)(?:le|la|les|l['’])\s*" + _ACTEURS.pattern[2:], re.IGNORECASE
)


def _acteurs_normalises(texte: str) -> set[str]:
    return {_SYNONYMES_ACTEURS.get(a, a) for a in _acteurs(texte)}


def _numero_article(contenu: str) -> str:
    """Numéro de l'article d'un contexte (« Article 1739\\n… » → « 1739 »)."""
    m = re.match(r"\s*Article\s+([^\n]+)", contenu)
    return re.sub(r"\s+", " ", m.group(1)).strip().lower().replace("‑", "-") if m else ""


def _acteur_hors_article(phrases: list[str], contextes: list[str]) -> list[str]:
    """Affirmations qui prêtent la règle d'un article cité à une autre personne.

    s01 (2026-12-08) : « Le bailleur ne peut pas invoquer la tacite
    reconduction […] (article 1739) » ; l'art. 1739 dit « le preneur ». Le
    contrôle des acteurs compare l'affirmation à tous les articles cités
    réunis (« bailleur » figurait dans un autre) et le juge l'acceptait.
    Signalée quand la phrase donne pour source un article cité qui nomme des
    acteurs, et que son sujet n'en est pas un. Un article sans acteur nommé
    (« l'une des parties », art. 1736) ne signale rien.

    phrases : phrases de la réponse avec leurs références d'article
    (_phrases_de_reponse) ; renvoie les affirmations signalées sous leur
    forme vérifiée (_forme_affirmation)."""
    par_numero = {_numero_article(c): c for c in contextes}
    signalees: list[str] = []
    for affirmation in phrases:
        # Sujet de la phrase : premier acteur qui ouvre une proposition (« Le
        # bailleur ne peut… »). s01 nommait aussi « le locataire » plus loin,
        # qui recoupait « preneur » ; un acteur d'une circonstance (« si la
        # copropriété relève de la section … syndicats … », m15, t15) n'est
        # pas le sujet.
        premier = _SUJET.search(affirmation)
        if not premier:
            continue
        acteur = premier.group(1).lower()
        acteur = _SYNONYMES_ACTEURS.get(acteur, acteur)
        nommes = [
            par_numero[n]
            for m in _ARTICLE_NOMME.finditer(affirmation)
            if (n := re.sub(r"\s+", " ", next(g for g in m.groups() if g)).strip().lower()
                .replace("‑", "-")) in par_numero
        ]
        if not nommes:
            continue
        acteurs_articles = _acteurs_normalises(" ".join(nommes))
        if acteurs_articles and acteur not in acteurs_articles:
            signalees.append(_forme_affirmation(affirmation))
    return signalees


def _retirer_phrases(texte: str, phrases: list[str]) -> str:
    """Le texte sans les lignes qui contiennent ces phrases : une phrase qui
    n'est pas une affirmation (« soit 300 € ? ») coupe sa ligne en morceaux
    sans suite (« (300 000 €) selon le barème… »), la ligne entière part."""
    lignes = [
        ligne.rstrip() for ligne in texte.splitlines()
        if not any(phrase in ligne for phrase in phrases)
    ]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lignes)).strip()


def _retirer_affirmations(texte: str, rejetees: list[str]) -> str | None:
    """Texte de la réponse sans les phrases dont l'affirmation a été rejetée.

    Chaque phrase du texte est ramenée à la forme vérifiée
    (_forme_affirmation) ; un élément de liste a été vérifié précédé de son
    introduction (_rattacher), d'où la comparaison sur la fin. Une ligne vidée
    disparaît, de même qu'une introduction de liste (« … : ») dont tous les
    éléments ont été retirés. Renvoie None si une affirmation rejetée n'a pas
    été retrouvée dans le texte : la réponse est alors refusée, par prudence.
    """
    restantes = list(rejetees)
    lignes: list[str] = []
    for ligne in _PUCE_EN_LIGNE.sub("\n", texte).splitlines():
        puce = _PUCE.match(ligne)
        tete = puce.group(0) if puce else ""
        corps = ligne[len(tete):].strip()
        if not corps:
            lignes.append(ligne)
            continue
        gardees: list[str] = []
        for phrase in _SEPARATEUR_PHRASE.split(corps):
            forme = _forme_affirmation(_ITALIQUE.sub(r"\1", _GRAS.sub("", phrase)).strip())
            cible = next(
                (r for r in restantes if forme and (r == forme or r.endswith(f" : {forme}"))), None
            )
            if cible is None:
                gardees.append(phrase)
            else:
                restantes.remove(cible)
        if gardees:
            lignes.append(tete + " ".join(gardees))
        elif puce is None:
            # Une ligne de texte vidée laisse une ligne vide, pas un élément.
            lignes.append("")
    if restantes:
        return None
    # Introduction de liste restée sans élément : retirée.
    resultat: list[str] = []
    for i, ligne in enumerate(lignes):
        suivante = next((s for s in lignes[i + 1 :] if s.strip()), "")
        if ligne.rstrip().endswith(":") and not _PUCE.match(suivante):
            continue
        resultat.append(ligne)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(resultat)).strip()


def _tronquer(reponse: ReponseGeneree, affirmations: list[str], rejetees: list[str]) -> ReponseGeneree:
    """La réponse privée de ses affirmations rejetées, ou un refus.

    Refus si la première affirmation est rejetée : elle porte la réponse
    directe (« Oui, mais seulement à l'échéance du bail », q56), et la retirer
    laisserait un « Oui, » sans objet ou une réponse sans conclusion. Refus
    aussi s'il ne reste rien, ou si une phrase rejetée n'est pas retrouvée.
    """
    motif = f"affirmation non fondée sur les sources : « {rejetees[0]} »"
    if affirmations[0] in rejetees or len(rejetees) == len(affirmations):
        return ReponseGeneree(refus=True, motif=motif)
    texte = _retirer_affirmations(reponse.reponse, rejetees)
    if not texte:
        return ReponseGeneree(refus=True, motif=motif)
    return reponse.model_copy(update={"reponse": texte, "motif": f"réponse tronquée — {motif}"})


_FINIT_PAR_DEUX_POINTS = re.compile(r":\s*\**\s*$")
# Fin de phrase suivie d'une majuscule : « L. 321-8 » (chiffre après) n'en est pas une.
_FIN_DE_PHRASE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Ý«\"*])")


def retirer_annonce_finale(reponse: ReponseGeneree) -> ReponseGeneree:
    """Dernière phrase retirée quand elle annonce une suite absente (« … sont
    les suivants : » en fin de réponse) ; rien d'autre : refus.

    vh13 (hors corpus, 2026-12-10) : seule restait « Les plafonds […] sont les
    suivants, par zone et par composition du foyer locataire : », le tableau
    n'ayant pas suivi ; la phrase, vraie, était acceptée et la réponse ne
    disait rien. q26 : « Le texte l'oblige ainsi : » en dernier, réponse juste
    avant. Traces : 2 réponses acceptées sur 864."""
    if reponse.refus:
        return reponse
    texte = reponse.reponse.rstrip()
    if not _FINIT_PAR_DEUX_POINTS.search(texte):
        return reponse
    debut_ligne = texte.rfind("\n") + 1
    coupures = list(_FIN_DE_PHRASE.finditer(texte, debut_ligne))
    reste = texte[: coupures[-1].start() if coupures else debut_ligne].rstrip()
    if not reste:
        return ReponseGeneree(refus=True, motif="réponse réduite à l'annonce d'un contenu absent")
    return reponse.model_copy(update={"reponse": reste})


_TYPES_DE_CONGE = ("pour vente", "pour reprise", "pour motif légitime")


def retirer_autre_conge(reponse: ReponseGeneree, question: str) -> ReponseGeneree:
    """Paragraphe retiré quand il traite d'un autre congé que celui de la question.

    v007 (2026-12-17) : question sur un congé pour vente, la réponse ajoutait
    « Dans le cas d'un congé pour reprise, … » (art. 15, délai de deux ans
    après l'acquisition) : vrai, mais hors sujet et pris pour la règle du
    congé pour vente. Le premier paragraphe et la « Précision » finale ne sont
    jamais retirés. Traces : 1 réponse acceptée sur 983."""
    if reponse.refus:
        return reponse
    q = question.lower()
    de_la_question = [t for t in _TYPES_DE_CONGE if f"congé {t}" in q or f"conge {t}" in q]
    if not de_la_question:
        return reponse
    paragraphes = reponse.reponse.split("\n\n")
    gardes = paragraphes[:1]
    for p in paragraphes[1:]:
        pl = p.lower()
        autres = [t for t in _TYPES_DE_CONGE if f"congé {t}" in pl and t not in de_la_question]
        meme = any(f"congé {t}" in pl for t in de_la_question)
        if autres and not meme and not pl.lstrip().startswith("précision"):
            continue
        gardes.append(p)
    if len(gardes) == len(paragraphes):
        return reponse
    return reponse.model_copy(update={"reponse": "\n\n".join(gardes)})


def verifier_fidelite(
    reponse: ReponseGeneree,
    resultats: list[_ResultatRecherche],
    nli: _NLI,
    seuil_haut: float,
    seuil_contradiction: float,
    llm: LLM | None = None,
    question: str = "",
) -> ReponseGeneree:
    """Garde-fou étage 2 (suite) : fidélité aux articles cités
    (_verifier_fidelite), puis « Oui » / « Non » de tête confronté à la
    question (_corriger_oui_non)."""
    # Avant la fidélité : la conclusion négative fausse faisait refuser la
    # réponse entière avant d'être retirée (s02 refusée, 2026-12-12).
    reponse = corriger_delai_non_ecoule(reponse, question)
    reponse = retirer_autre_conge(reponse, question)
    reponse = _verifier_fidelite(
        reponse, resultats, nli, seuil_haut, seuil_contradiction, llm, question
    )
    reponse = retirer_annonce_finale(reponse)
    if reponse.refus or llm is None or not question:
        return reponse
    return _corriger_oui_non(reponse, question, llm)


def _verifier_fidelite(
    reponse: ReponseGeneree,
    resultats: list[_ResultatRecherche],
    nli: _NLI,
    seuil_haut: float,
    seuil_contradiction: float,
    llm: LLM | None = None,
    question: str = "",
) -> ReponseGeneree:
    """Garde-fou étage 2 (suite) : la réponse rédigée colle-t-elle aux articles
    qu'elle cite ?

    `question` sert au contrôle des montants (un montant repris de la question,
    « une hausse de 15 % », v008, n'est pas tiré des sources) et est montrée
    au juge comme situation de l'utilisateur (v089, v102).

    Une bonne citation (vérifiée par verifier_citations) ne garantit pas que le
    texte rédigé autour reste fidèle à ce qu'elle dit : le LLM peut broder à
    côté même avec la bonne source sous les yeux. La réponse est découpée en
    affirmations, chacune confrontée par un modèle NLI aux extraits les plus
    proches des articles cités.

    Pour chaque affirmation, on retient le meilleur score d'implication et le
    plus fort score de contradiction parmi ces extraits :
    - implication au-dessus de seuil_haut ET aucune contradiction au-dessus de
      seuil_contradiction, tirée d'un article de régime général : fondée ;
    - sinon : le NLI seul ne suffit pas, llm sert de juge de repli sur les
      articles entiers s'il est fourni ; sans llm, traité comme non fondé
      (prudence, domaine réglementé).

    Un score NLI bas n'entraîne pas de refus direct : mesuré le 2026-09-30, le
    NLI note bas des affirmations justes (régime déduit de l'intitulé,
    abréviations, phrases de renvoi). Le NLI sert donc de voie rapide
    d'acceptation, et le juge tranche le reste, en un seul appel par réponse.

    Le contrôle de contradiction protège d'un piège des extraits courts : un
    extrait qui partage les mots de l'affirmation (« dépôt de garantie »,
    « deux mois ») peut sembler l'impliquer alors qu'un autre extrait du même
    article la contredit (« un mois » et non « deux mois »).

    Un refus est transmis tel quel. Une réponse sans texte (cas dégénéré déjà
    exclu par ailleurs) n'a aucune affirmation à vérifier et passe telle quelle.
    """
    if reponse.refus:
        return reponse

    affirmations = _decouper_en_affirmations(reponse.reponse)
    if not affirmations:
        return reponse

    cites = _articles_cites(reponse, resultats)
    inconnu = _montant_inconnu(
        reponse.reponse, [r.content for r in cites] + [question], question
    )
    if inconnu:
        # L'affirmation qui porte le montant est retirée comme une affirmation
        # rejetée (cf. _tronquer) : « Ces taux, cumulés, représentent 100 % »
        # (calcul du rédacteur, q42) faisait refuser une réponse juste.
        # Comparaison sans espaces : espaces ordinaires ou insécables entre
        # les chiffres selon le rédacteur (« 300 000 € »).
        # Montant comparé par sa valeur, pas par le texte : « 0 € » se lit
        # dans « 500 000 € », et toutes les phrases devenaient porteuses
        # (refus de toute la réponse, test réel du 2026-12-19).
        valeur = _valeur(*_MONTANT.search(inconnu).groups())

        def _porte(texte: str) -> bool:
            return any(_valeur(m.group(1), m.group(2)) == valeur for m in _MONTANT.finditer(texte))

        porteuses = [a for a in affirmations if _porte(a)]
        if not porteuses:
            # Montant dans une phrase qui n'est pas une affirmation (« soit
            # 300 € ? », écartée comme question) : cette phrase est retirée du
            # texte, puis le reste est vérifié. Avant, le repli retirait la
            # 1re affirmation, d'où le refus d'une réponse juste (2026-12-19).
            phrases = [p for p in _phrases_de_reponse(reponse.reponse) if _porte(p)]
            texte = _retirer_phrases(reponse.reponse, phrases)
            if phrases and texte and not _porte(texte):
                return _verifier_fidelite(
                    reponse.model_copy(update={"reponse": texte}),
                    resultats, nli, seuil_haut, seuil_contradiction, llm, question,
                )
            porteuses = [affirmations[0]]
        tronquee = _tronquer(reponse, affirmations, porteuses)
        # Montant dans l'introduction d'une liste (« … = 300 000 €) serait
        # exonérée à condition que : 1. … ») : seul l'élément est retiré,
        # l'introduction reste affichée avec le montant → refus.
        if not tronquee.refus and _porte(tronquee.reponse):
            tronquee = ReponseGeneree(refus=True, motif="")
        if tronquee.refus:
            return ReponseGeneree(
                refus=True, motif=f"montant absent des articles cités : « {inconnu} »"
            )
        return _verifier_fidelite(
            tronquee, resultats, nli, seuil_haut, seuil_contradiction, llm, question
        )
    fausse = _guillemets_inconnus(reponse.reponse, [r.content for r in cites])
    if fausse:
        # Même traitement qu'un montant inconnu : l'affirmation qui porte la
        # fausse citation est retirée, refus si c'est la réponse directe.
        porteuses = [a for a in affirmations if _normaliser(fausse) in _normaliser(a)]
        tronquee = _tronquer(reponse, affirmations, porteuses or [affirmations[0]])
        if tronquee.refus:
            return ReponseGeneree(
                refus=True, motif=f"citation absente des articles cités : « {fausse} »"
            )
        return _verifier_fidelite(
            tronquee, resultats, nli, seuil_haut, seuil_contradiction, llm, question
        )
    coupee = _conditions_coupees(reponse, [r.content for r in cites])
    if coupee:
        # La citation tronquée porte la réponse : refus (la seconde rédaction,
        # si elle est active, repart des articles entiers).
        passage, entete = coupee
        porteuses = [
            a for a in affirmations
            if any(m and m in _normaliser(a) for m in (_normaliser(x) for x in re.split(r"\[?(?:\.{3}|…)\]?", passage)))
        ]
        tronquee = _tronquer(reponse, affirmations, porteuses or [affirmations[0]])
        if tronquee.refus or not porteuses:
            return ReponseGeneree(
                refus=True, motif=f"citation qui saute une condition de l'article : « {entete} »"
            )
        return _verifier_fidelite(
            tronquee, resultats, nli, seuil_haut, seuil_contradiction, llm, question
        )
    confondue = grandeur_confondue(reponse.reponse, question, [r.content for r in cites])
    if confondue:
        # La comparaison porte la conclusion (« par conséquent… ») : retirer la
        # seule phrase laisserait une conclusion sans fondement. Refus (c03).
        return ReponseGeneree(
            refus=True,
            motif=f"montant de la question comparé à un seuil d'une autre grandeur : « {confondue} »",
        )
    ecartees = _conditions_de_delai_ecartees(reponse, question)
    if ecartees:
        # La citation écartée est retirée des sources ; les affirmations qui
        # reprennent sa règle sont retirées comme rejetées. Plus aucune
        # citation : refus (la seconde rédaction, si active, repart des
        # articles entiers).
        motif = f"règle citée sous une condition de délai que la situation n'a pas : « {ecartees[0][1]} »"
        retirees = [c for c, _ in ecartees]
        restantes = [c for c in reponse.citations if c not in retirees]
        if not restantes:
            return ReponseGeneree(refus=True, motif=motif)
        corps = set()
        for c in retirees:
            corps |= set(tokeniser_fr(_TETE_CONDITION.sub("", c.passage, count=1)))
        porteuses = [
            a for a in affirmations
            if len(m := set(tokeniser_fr(a))) and len(m & corps) >= max(3, len(m) / 2)
        ]
        tronquee = _tronquer(reponse, affirmations, porteuses or [affirmations[0]])
        if tronquee.refus:
            return ReponseGeneree(refus=True, motif=motif)
        tronquee = tronquee.model_copy(update={"citations": restantes})
        return _verifier_fidelite(
            tronquee, resultats, nli, seuil_haut, seuil_contradiction, llm, question
        )
    payeur = _payeur_pris_pour_debiteur(affirmations, [r.content for r in cites])
    if payeur:
        tronquee = _tronquer(reponse, affirmations, payeur)
        if tronquee.refus:
            return ReponseGeneree(
                refus=True, motif=f"débiteur différent de celui des articles cités : « {payeur[0]} »"
            )
        return _verifier_fidelite(
            tronquee, resultats, nli, seuil_haut, seuil_contradiction, llm, question
        )
    autorisation = _autorisation_omise(
        reponse.reponse, affirmations, [c.passage for c in reponse.citations]
    )
    if autorisation:
        tronquee = _tronquer(reponse, affirmations, autorisation)
        if tronquee.refus:
            return ReponseGeneree(
                refus=True,
                motif=f"pouvoir soumis à autorisation dans l'article cité : « {autorisation[0]} »",
            )
        return _verifier_fidelite(
            tronquee, resultats, nli, seuil_haut, seuil_contradiction, llm, question
        )
    renvoi = _renvoi_mal_rendu(affirmations, [c.passage for c in reponse.citations])
    if renvoi:
        tronquee = _tronquer(reponse, affirmations, renvoi)
        if tronquee.refus:
            return ReponseGeneree(
                refus=True, motif=f"renvoi du passage cité rendu par un autre nom : « {renvoi[0]} »"
            )
        return _verifier_fidelite(
            tronquee, resultats, nli, seuil_haut, seuil_contradiction, llm, question
        )
    autre_acteur = [
        a
        for a in _acteur_hors_article(_phrases_de_reponse(reponse.reponse), [r.content for r in cites])
        if a in affirmations
    ]
    if autre_acteur:
        tronquee = _tronquer(reponse, affirmations, autre_acteur)
        if tronquee.refus:
            return ReponseGeneree(
                refus=True,
                motif=f"règle prêtée à une autre personne que dans l'article cité : « {autre_acteur[0]} »",
            )
        return _verifier_fidelite(
            tronquee, resultats, nli, seuil_haut, seuil_contradiction, llm, question
        )
    extraits = _extraits([r.content for r in cites])
    # Extraits d'articles d'un régime particulier : une affirmation que le NLI
    # fonde sur l'un d'eux part au juge, seul à voir l'intitulé « Situé dans ».
    particuliers = set(
        _extraits(
            [
                r.content
                for r in cites
                if _REGIME_PARTICULIER.search(r.metadata.get("section") or "")
                or champ_application(r.content)
            ]
        )
    )
    # Le juge reçoit tous les articles cités ensemble, avec leur intitulé :
    # une affirmation de synthèse (« trois mois en location vide, un mois en
    # meublé ») s'appuie sur plusieurs articles à la fois, et seul l'intitulé
    # dit qu'un article concerne les logements meublés.
    # Les passages cités viennent en tête : dans plus de 15 000 caractères
    # d'articles, le juge passait à côté de la phrase utile (mesuré sur q02
    # le 2026-10-02 : rejet à tort, accepté une fois les passages en tête).
    passages = "\n".join(f"- Article {c.article} : « {c.passage} »" for c in reponse.citations)
    texte_cite = f"Passages cités par la réponse :\n{passages}\n\nArticles complets :\n{_bloc_articles(cites, requete=reponse.reponse)}"

    acteurs_cites = _acteurs(" ".join(r.content for r in cites))
    douteuses: list[str] = []
    for affirmation in affirmations:
        # Une affirmation qui pose une exception part au juge : le NLI fondait
        # « sauf si le logement est loué à un étudiant » (art. 22-1) rattaché
        # à la cosignature des parents (art. 22-2), t05 le 2026-10-30.
        if _comparaison_exacte(affirmation, question, [r.content for r in cites]):
            continue
        exception = _EXCEPTION.search(affirmation) is not None
        acteur = not _acteurs(affirmation) <= acteurs_cites
        if exception or acteur or _negation_directe_a_relire(affirmations, affirmation):
            # Partie au juge quel que soit l'avis du NLI : il n'est pas
            # calculé (environ 0,25 s par extrait sur processeur, 2026-12-06).
            douteuses.append(affirmation)
            continue
        selection = _preselectionner(extraits, affirmation)
        scores = nli.evaluer(selection, affirmation)
        implication = max((s.implication for s in scores), default=0.0)
        contradiction = max((s.contradiction for s in scores), default=0.0)
        regime = any(
            (e in particuliers or _DEROGATION.search(e)) and s.implication == implication
            for e, s in zip(selection, scores)
        )
        if implication < seuil_haut or contradiction >= seuil_contradiction or regime:
            douteuses.append(affirmation)

    if not douteuses:
        inversees = _relations_inversees(affirmations, cites, question, llm)
        return _tronquer(reponse, affirmations, inversees) if inversees else reponse
    if llm is None:
        fondees = [False] * len(douteuses)
    else:
        fondees = _juger_fidelite(douteuses, texte_cite, llm, reponse.reponse, question)
        exceptions = [a for a, f in zip(douteuses, fondees) if f and _EXCEPTION.search(a)]
        if exceptions:
            relues = dict(
                zip(exceptions, _juger_exceptions(exceptions, [r.content for r in cites], texte_cite, llm))
            )
            fondees = [f and relues.get(a, True) for a, f in zip(douteuses, fondees)]
        # Réponse directe négative acceptée par le juge groupé alors que la
        # suite pose des conditions : relue seule (n05). Celles qui portent une exception
        # ont déjà eu leur seconde lecture.
        directe = affirmations[0]
        suite = " ".join(affirmations[1:])
        if (
            directe in douteuses
            and fondees[douteuses.index(directe)]
            and not _EXCEPTION.search(directe)
            and _NEGATION.search(directe)
            and _CONDITION.search(suite)
        ):
            relue = _juger_exceptions(
                [directe], [r.content for r in cites], texte_cite, llm,
                consigne=CONSIGNE_JUGE_REPONSE_DIRECTE,
            )[0]
            fondees[douteuses.index(directe)] = relue
    rejetees = [a for a, fondee in zip(douteuses, fondees) if not fondee]
    rejetees += [
        a for a in _relations_inversees(affirmations, cites, question, llm)
        if a not in rejetees
    ]

    if not rejetees:
        return reponse
    # Les affirmations rejetées sont retirées du texte, le reste est gardé tel
    # quel (cf. _tronquer) : jusqu'au 2026-10-28, une seule phrase rejetée
    # faisait refuser toute la réponse. Rejoué le 2026-10-28 sur les 13
    # réponses refusées des traces récentes (réponses figées, verdicts du juge
    # enregistrés) : 5 récupérées et justes (q42, q46, q54, n08 ; q25 juste
    # sur l'essentiel, avec un détail inexact que le juge acceptait déjà),
    # aucune nouvelle réponse fausse ; q32, q58 et q56 (deux fois) restent
    # refusées. 4 des 13 étaient acceptées au simple rejeu du juge, sans
    # troncature : le juge ne rend pas toujours le même verdict.
    # Pas de seconde rédaction sans l'affirmation rejetée : essayée le
    # 2026-10-23 sur q42, q54, q56, elle a rendu deux réponses fausses
    # acceptées (q54 : acompte permis après la vente ; q56 : délai du congé
    # pour reprise appliqué à la vente). Retirer ne réécrit rien.
    return _tronquer(reponse, affirmations, rejetees)


# --- Sens des relations entre personnes ------------------------------------

# Action d'une personne envers une autre (« donner congé au bailleur ») : un
# verbe parmi les quatre mots qui précèdent « au / aux / à la » + acteur.
_RELATION = re.compile(
    r"((?:\S+\s+){1,4})(?:au|aux|à la|à l['’])\s*" + _ACTEURS.pattern[2:],
    re.IGNORECASE,
)
_VERBE_RELATION = re.compile(
    r"\b(?:donn|délivr|notifi|adress|vers|pai|pay|rembours|restitu|remet|remis"
    r"|envoi|envoy|signifi|demand|réclam|transmet|transmis|communiqu|fourni|vend"
    r"|lou|céd|propos|régl)\w*",
    re.IGNORECASE,
)

CONSIGNE_ROLES = """Tu lis un texte juridique. Pour chaque action demandée, \
indique d'après le texte source qui fait cette action et envers qui, dans la \
situation de l'utilisateur.
Recopie mot pour mot la phrase du texte source qui le montre. Désigne chaque \
personne par un seul mot du texte (bailleur, locataire, syndic, commune, \
acquéreur...), ou "inconnu" si le texte ne le dit pas.
Réponds UNIQUEMENT par ce JSON, un objet par action dans l'ordre :
{"actions": [{"phrase": "<phrase recopiée>", "agit": "<mot>", "envers": "<mot>"}]}"""


def _relations_inversees(
    affirmations: list[str],
    cites: list[_ResultatRecherche],
    question: str,
    llm: LLM | None,
) -> list[str]:
    """Affirmations qui inversent qui agit et envers qui.

    v150 (2026-11-08) : « un motif légitime et sérieux pour donner congé au
    bailleur », alors que c'est le bailleur qui donne congé au locataire
    (art. 8-2 et 15). Le NLI fondait la phrase (mêmes mots que l'article) et
    le juge, à qui l'on demandait un verdict, l'acceptait aussi (2 passes sur
    2, même avec une consigne dédiée aux rôles).

    Le LLM ne juge donc pas : il extrait seulement de l'article qui fait
    l'action et envers qui, et la comparaison est faite ici. La relation est
    inversée quand le destinataire nommé par la réponse est, selon l'article,
    celui qui agit. L'extraction compte seulement si la phrase recopiée se
    retrouve dans un article cité, comme une citation.

    Visées : les relations « verbe d'action … au <acteur> » que les articles
    cités ne contiennent pas telles quelles. Mesuré le 2026-11-09 sur les
    réponses acceptées des traces : 3 réponses visées (q16, v112, v150), v150
    rejetée 3 fois sur 3, q16 et v112 (justes) gardées à chaque passe. Le
    filtre sur le verbe écarte « impose au bailleur » (n08) ou « applicables
    aux locataires » (vh13), où personne n'agit envers personne."""
    if llm is None or not cites:
        return []
    source = _normaliser(" ".join(r.content for r in cites))
    relations: list[tuple[str, str, str]] = []
    for affirmation in affirmations:
        for m in _RELATION.finditer(affirmation):
            destinataire = m.group(0)[len(m.group(1)):]
            if _VERBE_RELATION.search(m.group(1)) and _normaliser(destinataire) not in source:
                relations.append((affirmation, m.group(0).strip(), m.group(2).lower()))
    if not relations:
        return []
    liste = "\n".join(f"{i}. {r[1]}" for i, r in enumerate(relations, 1))
    message = (
        f"Situation de l'utilisateur (sa question) : {question}\n\n"
        f"Texte source :\n{_bloc_articles(cites, requete=' '.join(affirmations))}\n\n"
        f"Actions :\n{liste}"
    )
    try:
        actions = json.loads(llm.generer(CONSIGNE_ROLES, message)).get("actions")
    except (json.JSONDecodeError, AttributeError, TypeError):
        return []
    if not isinstance(actions, list) or len(actions) != len(relations):
        return []
    inversees: list[str] = []
    for (affirmation, _, destinataire), action in zip(relations, actions):
        if not isinstance(action, dict):
            continue
        phrase = str(action.get("phrase") or "").strip()
        agit = str(action.get("agit") or "").lower()
        envers = str(action.get("envers") or "").lower()
        prouve = bool(phrase) and any(
            _passage_present(phrase, r.content, SEUIL_CITATION) for r in cites
        )
        # Comparaison sur le radical (« bailleur » / « bailleurs »).
        if (
            prouve
            and agit[:6] == destinataire[:6]
            and envers[:6] != destinataire[:6]
            and affirmation not in inversees
        ):
            inversees.append(affirmation)
    return inversees


# --- Situation de la question et cas visé par l'article cité ----------------

# Question qui décrit la situation de l'utilisateur (« mon voisin a construit
# […] avec des matériaux qui m'appartenaient »).
_SITUATION_PERSONNELLE = re.compile(
    r"\b(?:mon|ma|mes|je|j['’]|m['’]|moi|notre|nos)(?=\s|\b)", re.IGNORECASE
)
# Désignations collectives d'un article (« les parties ») : elles ne disent pas
# si deux rôles sont tenus par la même personne.
_DESIGNATION_COLLECTIVE = re.compile(
    r"^(?:parties?|chacune? des parties|inconnu|personnes?)$"
)
_DETERMINANT = re.compile(r"^(?:le|la|les|l|un|une|des|du|de|son|sa|ses|votre|vos|mon|ma|mes)\s+")

CONSIGNE_ROLES_QUESTION = """Tu lis la question d'un utilisateur à un \
assistant juridique. Tu ne réponds pas à la question : tu décris seulement la situation.
Liste, en français, les rôles juridiques que la question attribue à des \
personnes : à qui appartient chaque bien (terrain, logement, matériaux, lot...), \
qui loue à qui, qui vend à qui. Liste toujours à part, comme un rôle distinct, \
l'auteur de chaque action décrite (« auteur de la construction », « auteur du \
congé », « auteur du paiement »...), même s'il tient aussi un autre rôle. Pour \
chaque rôle, écris qui le tient, avec les mots de la question (« l'utilisateur », \
« le voisin », « mon locataire »...). Une même personne est toujours désignée par \
les mêmes mots. N'invente rien : si la question ne dit pas qui tient un rôle, ne \
liste pas ce rôle. Un possessif ne prouve pas la propriété : « mon immeuble », \
« mon logement » désignent souvent le lieu où vit l'utilisateur ; attribue la \
propriété d'un bien seulement si la question la dit (« je suis propriétaire », \
« qui m'appartenaient », « son terrain »).
Réponds UNIQUEMENT par ce JSON :
{"roles": [{"role": "<rôle>", "personne": "<qui>"}]}"""

CONSIGNE_ROLES_ARTICLE = """Tu lis un article de loi. Pour chaque rôle de la \
liste, écris qui le tient dans le cas que vise l'article, avec les mots de \
l'article (« le propriétaire du fonds », « un tiers », « le bailleur »...). Une \
même personne est toujours désignée par les mêmes mots.
Le schéma donné indique quels rôles sont tenus par une même personne. Si \
des passages cités sont donnés, décris le cas qu'ils visent. Sinon, si \
l'article vise plusieurs cas, décris celui qui suit ce schéma, s'il en existe un ; \
sinon décris le cas que vise l'article, tel qu'il est écrit, sans l'adapter au schéma.
Si l'article ne dit pas qui tient un rôle, écris "inconnu". Recopie aussi mot \
pour mot la phrase de l'article qui décrit ce cas.
Réponds UNIQUEMENT par ce JSON, un seul objet, avec dans « roles » un élément \
par rôle dans l'ordre de la liste :
{"phrase": "<phrase recopiée>", "roles": [{"role": "<rôle>", "personne": "<qui>"}]}"""


def _personne(texte: object) -> str:
    """Désignation comparable d'une personne : minuscules, sans accents ni
    ponctuation, sans déterminant (« Le voisin » et « voisin » se valent)."""
    t = unicodedata.normalize("NFKD", str(texte or "").lower()).encode("ascii", "ignore").decode()
    t = re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", t)).strip()
    return _DETERMINANT.sub("", t)


def _liste_json(brut: str, cle: str) -> tuple[dict, list[dict]]:
    """Objet JSON et sa liste `cle` (le modèle renvoie parfois la liste seule)."""
    objet = json.loads(brut)
    # Liste d'objets portant chacun leur propre `cle` (v108, 2026-11-10 :
    # un objet {"phrase", "roles"} par rôle) : réunis en un seul objet.
    if isinstance(objet, list) and objet and all(
        isinstance(x, dict) and isinstance(x.get(cle), list) for x in objet
    ):
        objet = {**objet[0], cle: [r for x in objet for r in x[cle]]}
    if not isinstance(objet, dict):
        objet = {cle: objet}
    liste = objet.get(cle) if isinstance(objet.get(cle), list) else []
    return objet, [x if isinstance(x, dict) else {} for x in liste]


def roles_a_verifier(
    question: str, reponse: ReponseGeneree, resultats: list[_ResultatRecherche]
) -> bool:
    """La réponse peut-elle appliquer un article dont le cas ne correspond pas
    à la situation décrite ? Question à la première personne, et réponse qui
    s'appuie d'abord sur un autre article que le premier de la recherche.

    Mesuré le 2026-11-09 sur les traces : 17 réponses acceptées sur 503,
    dont toutes celles de v108 (art. 553 en tête de la recherche, 555 cité)."""
    if reponse.refus or not reponse.citations or not resultats:
        return False
    if not _SITUATION_PERSONNELLE.search(question):
        return False
    premiere = reponse.citations[0]
    tete = resultats[0]
    return (premiere.doc_id, str(premiere.article)) != (
        tete.doc_id,
        str(tete.metadata.get("article")),
    )


def verifier_roles(
    question: str,
    reponse: ReponseGeneree,
    resultats: list[_ResultatRecherche],
    llm: LLM,
) -> str | None:
    """Écart entre la situation de l'utilisateur et le cas que vise l'article
    cité en premier, ou None.

    v108 (2026-11-03) : « mon voisin a construit une extension sur son terrain
    avec des matériaux qui m'appartenaient » ; la réponse applique l'art. 555
    (un tiers construit avec ses matériaux sur le terrain d'autrui) au lieu du
    554 (le propriétaire du sol construit avec les matériaux d'autrui). Le
    NLI et le juge l'acceptaient : la phrase recopiée de l'article est exacte,
    seuls les rôles sont inversés. Cinq consignes au rédacteur (cas visé,
    lexique « fonds = terrain », situation écrite d'abord, glose dans
    l'article, 120b) n'y changeaient rien.

    Le LLM ne juge pas : il décrit, en deux appels séparés, la situation de
    la question (sans l'article, qui lui faisait prendre l'utilisateur pour
    le « propriétaire du fonds ») puis le cas de l'article pour les mêmes
    rôles. La comparaison est faite ici : deux rôles tenus par une même
    personne d'un côté et par deux personnes de l'autre sont un écart. Le
    schéma anonyme de la situation (« personne A : … ») est donné pour
    l'article : sans lui, l'art. 15 était lu comme le congé du bailleur pour
    un locataire qui part (v003).

    Mesuré hors ligne (2026-11-09, juge réel, 17 réponses déclenchées, deux
    passes) : v108 signalée 6 fois sur 8, v003 (juste) parfois signalée. Un
    écart ne refuse donc pas : il est signalé au rédacteur pour une seconde
    rédaction (pipeline), qui a donné 3 réponses justes sur 3 pour v003 et,
    pour v108, l'art. 554 une fois et deux refus, aucune réponse fausse."""
    cites = _articles_cites(reponse, resultats)
    article = next(
        (r for r in cites if str(r.metadata.get("article")) == str(reponse.citations[0].article)),
        cites[0] if cites else None,
    )
    if article is None:
        return None
    try:
        _, situation = _liste_json(
            llm.generer(CONSIGNE_ROLES_QUESTION, f"Question : {question}"), "roles"
        )
        if len(situation) < 2:
            return None
        groupes: dict[str, list[str]] = {}
        for r in situation:
            groupes.setdefault(_personne(r.get("personne")), []).append(str(r.get("role")))
        schema = "\n".join(
            f"- Personne {chr(65 + i)} : {', '.join(roles)}"
            for i, roles in enumerate(groupes.values())
        )
        liste = "\n".join(f"- {r.get('role')}" for r in situation)
        # Passages que la réponse cite dans cet article : le cas à décrire est
        # le leur. x024 (2026-11-12) : sans eux, le lecteur décrivait une autre
        # phrase de l'art. 29-1 (« le syndic en place ne peut être désigné
        # administrateur provisoire ») et signalait un écart sur une réponse
        # juste (« l'administrateur provisoire ne peut […] être désigné syndic »).
        cle = (article.doc_id, str(article.metadata.get("article")))
        passages = "\n".join(
            f"« {c.passage} »" for c in reponse.citations if (c.doc_id, str(c.article)) == cle
        )
        cites_bloc = f"\n\nPassages cités :\n{passages}" if passages else ""
        objet, cas = _liste_json(
            llm.generer(
                CONSIGNE_ROLES_ARTICLE,
                f"Article :\n{_bloc_articles([article], requete=question)}{cites_bloc}\n\n"
                f"Rôles :\n{liste}\n\nSchéma :\n{schema}",
            ),
            "roles",
        )
    except (json.JSONDecodeError, AttributeError, TypeError):
        return None
    if len(cas) != len(situation):
        return None
    phrase = str(objet.get("phrase") or "").strip()
    if not (phrase and _passage_present(phrase, article.content, SEUIL_CITATION)):
        return None
    paires = [
        (str(s.get("role")), str(s.get("personne")), str(c.get("personne")))
        for s, c in zip(situation, cas)
        if not _DESIGNATION_COLLECTIVE.match(_personne(c.get("personne")))
    ]
    numero = article.metadata.get("article")
    for i, (role_a, qui_a, art_a) in enumerate(paires):
        for role_b, qui_b, art_b in paires[i + 1 :]:
            meme_situation = _personne(qui_a) == _personne(qui_b)
            meme_article = _personne(art_a) == _personne(art_b)
            if meme_situation == meme_article:
                continue
            if meme_situation:
                ecart = (
                    f"la même personne ({qui_a}) est {role_a} et {role_b} ; dans le cas que "
                    f"vise l'article {numero}, ces deux rôles sont tenus par des personnes "
                    f"différentes ({art_a} ; {art_b})"
                )
            else:
                ecart = (
                    f"des personnes différentes ({qui_a} ; {qui_b}) sont {role_a} et {role_b} ; "
                    f"dans le cas que vise l'article {numero}, une même personne ({art_a}) "
                    f"tient ces deux rôles"
                )
            return (
                "Contrôle des rôles sur une première réponse : dans la situation de "
                f"l'utilisateur, {ecart}. Vérifie, d'après le texte des articles, lequel "
                "vise exactement la situation de l'utilisateur, et réponds d'après lui. "
                f"Si l'article {numero} la vise bien, tu peux le citer. Si aucun article "
                "ne la vise, refuse."
            )
    return None


# --- « Oui » / « Non » de tête ----------------------------------------------

# « Oui, » / « Non, » est retiré avant la vérification (_OUI_NON) : il ne se
# confronte à aucun texte, seulement à la question. v178 (2026-11-04) : « doit-il
# suivre la procédure d'agrément ? » → « Oui, il peut être reconnu […] sans
# suivre la procédure » ; phrase vraie, mais le « Oui » dit le contraire.
_OUI_NON_TETE = re.compile(r"^(\**)(oui|non)(\**)\s*[,.:]\s*", re.IGNORECASE)
# « ne … que » restreint sans nier (« ne peut être exercé que par … », q26) :
# retiré avant de chercher une négation. Ne franchit ni « pas » ni « jamais » :
# « ne peut pas être conclu […], car la loi prévoit que » est une négation (q31).
_RESTRICTION = re.compile(
    r"\b(?:ne|n['’])(?:(?!\b(?:pas|plus|jamais|point)\b)[^.;]){0,80}?\bqu(?:e\b|['’])",
    re.IGNORECASE,
)
_NEGATIF = re.compile(
    r"\bne\b|\bn['’]|\bnon\b|\bsans\b|\baucune?\b|\bpas\b|\bjamais\b|\bnullement\b"
    r"|\bdispens|\bexon[ée]r|\bexempt",
    re.IGNORECASE,
)

CONSIGNE_OUI_NON = """Tu relis la première phrase de la réponse d'un assistant \
juridique à une question fermée. Le contenu de cette phrase a déjà été vérifié \
contre les textes de loi ; seul le « Oui » ou le « Non » placé en tête est à contrôler.

Lis la question exactement comme elle est posée, puis la suite de la phrase. Le mot \
de tête est-il la bonne réponse à cette question ? Exemple : « Le locataire doit-il \
payer ces frais ? » → « Oui, il en est dispensé » : le mot de tête devrait être \
« Non », la phrase est incohérente.

Si le mot de tête répond correctement à la question posée, ou en cas de doute, la \
phrase est cohérente.

Réponds UNIQUEMENT par ce JSON, sans texte autour :
{"coherent": true}"""


def _negative(texte: str) -> bool:
    """Le texte nie-t-il ou dispense-t-il (hors simple restriction « ne … que ») ?"""
    return bool(_NEGATIF.search(_RESTRICTION.sub(" ", texte)))


def oui_non_a_relire(reponse: str, question: str) -> bool:
    """Le « Oui » / « Non » de tête semble-t-il contredire la suite de la phrase ?

    « Oui » suivi d'une négation ou d'une dispense, « Non » suivi d'une phrase
    affirmative : seulement pour une question sans négation (« ne doit-il
    pas… ? » inverse le sens attendu). Mesuré le 2026-11-08 sur les traces :
    7 réponses acceptées sur 550, dont v178."""
    tete = _OUI_NON_TETE.match(reponse)
    if tete is None or _negative(question):
        return False
    suite = re.split(r"(?<=[.!?])\s", reponse[tete.end():], maxsplit=1)[0]
    return (tete.group(2).lower() == "oui") == _negative(suite)


def _corriger_oui_non(reponse: ReponseGeneree, question: str, llm: LLM) -> ReponseGeneree:
    """Réponse dont le « Oui » / « Non » de tête, jugé contraire à la question,
    est retiré.

    Le mot n'est pas remplacé par son contraire : la phrase qui suit est déjà
    vérifiée et suffit, alors qu'un mot inversé sur un verdict erroné du juge
    rendrait la réponse fausse. Réponse illisible du juge : rien ne change."""
    if not oui_non_a_relire(reponse.reponse, question):
        return reponse
    phrase = re.split(r"(?<=[.!?])\s", reponse.reponse, maxsplit=1)[0]
    try:
        verdict = json.loads(
            llm.generer(CONSIGNE_OUI_NON, f"Question : {question}\n\nPhrase : {phrase}")
        ).get("coherent")
    except (json.JSONDecodeError, AttributeError, TypeError):
        return reponse
    if verdict is not False:
        return reponse
    reste = _OUI_NON_TETE.sub("", reponse.reponse, count=1)
    return reponse.model_copy(update={"reponse": reste[:1].upper() + reste[1:]})


# --- Complétude ---------------------------------------------------------------


_RESTRICTION_SUIVANTE = re.compile(r"^(?:toutefois|par derogation|cependant|neanmoins)\b")


def _restriction_suivante_non_citee(reponse: ReponseGeneree, resultats: list[_ResultatRecherche]) -> bool:
    """Un passage cité est-il suivi, dans son article, d'une phrase qui le
    restreint (« Toutefois », « Par dérogation »…) et que la réponse ne cite
    pas ?"""
    passages = [_normaliser(c.passage) for c in reponse.citations]
    articles = _articles_cites(reponse, resultats)
    for citation, passage in zip(reponse.citations, passages):
        if len(passage) < 60:
            continue
        for article in articles:
            if (article.doc_id, str(article.metadata.get("article"))) != (citation.doc_id, str(citation.article)):
                continue
            texte = _normaliser(article.content)
            debut = texte.find(passage[:80])
            fin = texte.find(passage[-60:], max(debut, 0))
            if debut < 0 or fin < 0:
                continue
            suite = texte[fin + 60 :].strip()
            if _RESTRICTION_SUIVANTE.match(suite) and not any(p[:40] in suite[:200] for p in passages):
                return True
    return False


def completude_a_verifier(reponse: ReponseGeneree, resultats: list[_ResultatRecherche]) -> bool:
    """La réponse s'appuie-t-elle sur un passage qui peut cacher une règle
    générale : un passage cité de dérogation (« est rehaussée », q58), un
    article de régime particulier (meublé, q02), un article cité trop long
    (t34), ou un premier article de la recherche laissé de côté (t37) ?

    Le contrôle de complétude appelé sur chaque réponse épuisait le quota
    gratuit du juge : le golden s'arrêtait à q17 au lieu de passer en entier
    (2026-10-22). Les omissions trouvées jusqu'ici relèvent toutes de ces
    cas ; les autres réponses ne paient plus l'appel."""
    if reponse.refus:
        return False
    if any(_DEROGATION.search(c.passage) or _CAS_PRECEDENT.search(c.passage) for c in reponse.citations):
        return True
    # Premier article de la recherche non cité : la règle qui répond le plus
    # directement peut y être. Couvre les omissions connues q02, q58 et t37
    # (taxe foncière : art. 1415, « faits existants au 1er janvier », tu au
    # profit de la mutation cadastrale) ; environ une réponse sur cinq
    # (traces du 2026-10-28 et du 2026-10-30).
    if _premier_non_cite(reponse, resultats) is not None:
        return True
    # Passage cité suivi, dans son article, d'une phrase « Toutefois… »
    # non citée : la réponse peut taire la restriction (v168, 2026-12-13 :
    # extension des hypothèques dite automatique, alors qu'elle « n'a lieu
    # que par la publication » ; environ 3 % de réponses en plus).
    if _restriction_suivante_non_citee(reponse, resultats):
        return True
    # Un article cité plus long que le budget mêle règle générale et régimes
    # optionnels : t34 (2026-10-30) donnait l'amortissement de l'agrandissement
    # « lorsque l'option est exercée » (art. 31 du CGI) pour la règle, qui
    # l'exclut (b). Cas rare : le quota du juge n'en souffre pas.
    return any(
        _REGIME_PARTICULIER.search(r.metadata.get("section") or "")
        or champ_application(r.content)
        or len(r.content) > LONGUEUR_MAX_CONTEXTE_CARACTERES
        for r in _articles_cites(reponse, resultats)
    )


def verifier_completude(
    question: str,
    reponse: ReponseGeneree,
    resultats: list[_ResultatRecherche],
    llm: LLM,
) -> str | None:
    """Élément des articles récupérés que la réponse tait alors qu'il change la
    réponse à la question ; None si elle est complète.

    verifier_fidelite contrôle que chaque phrase est vraie, pas que rien
    d'essentiel ne manque : « jusqu'à 21 400 € » est vrai mot à mot (plafond
    majoré pour travaux de rénovation énergétique), mais trompeur sans la
    règle générale de 10 700 € (q58, art. 156 du CGI, 2026-10-20). Un LLM
    relit donc la réponse en partant des articles cités.

    Le juge lit tous les articles récupérés, pas seulement les articles
    cités : la règle générale est souvent dans un article que la réponse n'a
    pas cité (q02 : seul l'article des meublés est cité, la règle des trois
    mois est à l'article 15). Il doit recopier la phrase qui pose la règle
    omise, retrouvée ensuite dans ces articles comme une citation : sans cette preuve, il
    signalait des omissions sans appui, articles inventés compris (mesuré sur
    le golden le 2026-10-21 : q16, q23, q56).

    Un refus n'a rien à compléter. Une réponse illisible du LLM vaut
    « complète » : ce contrôle s'ajoute à un garde-fou déjà passé, et un
    échec technique ne doit pas transformer une réponse vérifiée en refus.
    """
    if reponse.refus:
        return None
    message = f"Question : {question}\n\nRéponse :\n{reponse.reponse}\n\n"
    # Un passage cité qui énonce une dérogation est signalé au juge : sans ce
    # signal, il laissait passer « jusqu'à 21 400 € » seul une fois sur trois
    # (q58, 2026-10-22), alors que le passage dit « rehaussée ».
    derogations = [c.passage for c in reponse.citations if _DEROGATION.search(c.passage)]
    if derogations:
        liste = "\n".join(f"- « {p} »" for p in derogations)
        message += (
            "Attention : ces passages cités énoncent une dérogation ; vérifie que la "
            f"réponse donne aussi la règle qu'ils modifient.\n{liste}\n\n"
        )
    conditionnels = [c.passage for c in reponse.citations if _CAS_PRECEDENT.search(c.passage)]
    if conditionnels:
        liste = "\n".join(f"- « {p} »" for p in conditionnels)
        message += (
            "Attention : ces passages cités ne s'appliquent que dans le cas posé juste "
            "avant eux dans l'article ; vérifie que la réponse donne cette condition.\n"
            f"{liste}\n\n"
        )
    # Même signal pour un article cité de régime particulier, avec son
    # intitulé : t15 (2026-10-30) présentait l'art. 41-16 (syndicats à deux
    # copropriétaires) comme la règle de toute copropriété, et la règle
    # générale (art. 22) n'était pas parmi les articles récupérés.
    regimes = _intitules_particuliers(reponse, resultats)
    if regimes:
        liste = "\n".join(f"- « {s} »" for s in regimes)
        message += (
            "Attention : ces articles cités relèvent d'un régime particulier. Une "
            "réponse qui applique leur règle sans nommer ce régime (par exemple « en "
            "meublé », « dans un syndicat de deux copropriétaires ») est trompeuse, "
            f"sauf si la question le nomme elle-même.\n{liste}\n\n"
        )
    premier = _premier_non_cite(reponse, resultats)
    if premier is not None:
        message += (
            f"Attention : l'article {premier.metadata.get('article', '?')}, classé premier "
            "par la recherche, n'est pas cité par la réponse ; vérifie qu'il ne pose pas "
            "la règle qui répond directement à la question.\n\n"
        )
    message += f"Articles récupérés :\n{_bloc_articles(resultats, requete=question)}"
    try:
        verdict = json.loads(llm.generer(CONSIGNE_COMPLETUDE, message))
    except json.JSONDecodeError:
        return None
    if not isinstance(verdict, dict) or verdict.get("complete") is not False:
        return None
    regle = str(verdict.get("regle_generale") or "").strip()
    manque = str(verdict.get("manque") or "").strip()
    # Preuve : une phrase d'un article récupéré, ou l'intitulé qui borne le
    # régime particulier quand la règle générale n'a pas été récupérée.
    sources = [r for r in resultats if _passage_present(regle, r.content, SEUIL_CITATION)] if regle else []
    if regle and manque and (sources or any(_passage_present(regle, s, SEUIL_CITATION) for s in regimes)):
        exonerations = _exonerations_derogeant(reponse, resultats, sources)
        if exonerations and _situation_dans_exception(question, exonerations, llm):
            return None
        return f"{manque} (« {regle} »)"
    # Omission signalée sans preuve retrouvée : sur un article de régime
    # particulier, son intitulé suffit — t15 (2026-10-30), le juge voyait
    # l'omission mais recopiait une règle générale absente des articles
    # récupérés (art. 22 non retrouvé).
    return precision_regimes(reponse, resultats)


# Article d'exonération ou d'exclusion, reconnu à son intitulé (« B :
# Exonérations permanentes ») ou à sa première phrase (« Sont exonérés… »).
_EXONERATION = re.compile(
    r"exonér|exclu|ne sont pas (?:soumis|imposables|assujettis)|à l['’]exception", re.IGNORECASE
)


def _parent(section: str) -> str:
    """Intitulés de la section sans son dernier niveau (« … > I : Taxe foncière
    sur les propriétés bâties » pour « … > I : … > B : Exonérations »)."""
    return section.rsplit(" > ", 1)[0] if " > " in section else ""


def _exonerations_derogeant(
    reponse: ReponseGeneree,
    resultats: list[_ResultatRecherche],
    sources: list[_ResultatRecherche],
) -> list[str]:
    """Passages cités, tirés d'un article d'exonération, quand la règle signalée
    comme omise est la règle générale à laquelle cet article déroge : elle vient
    d'un autre article, non cité, de la même section (art. 1381 « Propriétés
    imposables » face à l'art. 1382 « Exonérations permanentes »).

    v090 (2026-11-10) : « l'écurie et la grange sont exonérées » (art. 1382,
    6°) était juste ; le juge réclamait la règle « sont soumis » de l'art.
    1381 (2/3 au rejeu), et la seconde rédaction donnait « soumises, sauf
    exonération », moins bonne. Une règle générale ne manque pas à une réponse
    qui applique l'exception qui y déroge — si la situation la remplit.
    Liste vide hors de ce cas : q58 (dérogation dans le même article), q02 et
    t15 (régimes particuliers, sans exonération) ne sont pas concernés."""
    cites = {(c.doc_id, str(c.article)) for c in reponse.citations}
    sources_non_citees = [
        r for r in sources if (r.doc_id, str(r.metadata.get("article"))) not in cites
    ]
    if not sources or len(sources_non_citees) != len(sources):
        return []
    parents = {_parent(r.metadata.get("section") or "") for r in sources_non_citees} - {""}
    passages = []
    for r in _articles_cites(reponse, resultats):
        section = r.metadata.get("section") or ""
        lignes = r.content.strip().split("\n")
        tete = lignes[1] if len(lignes) > 1 and lignes[0].startswith("Article") else lignes[0]
        if _parent(section) not in parents:
            continue
        if not (_EXONERATION.search(section.split(" > ")[-1]) or _EXONERATION.search(tete)):
            continue
        passages += [
            c.passage
            for c in reponse.citations
            if (c.doc_id, str(c.article)) == (r.doc_id, str(r.metadata.get("article")))
        ]
    return passages


CONSIGNE_SITUATION_EXCEPTION = """Tu vérifies une réponse d'un assistant juridique \
qui applique une exonération (ou une exclusion) à la situation décrite par \
l'utilisateur.

1. Recopie mot pour mot, depuis les passages de l'exonération, la phrase qui vise \
cette situation.
2. Réponds true seulement si la situation décrite dans la question remplit toutes \
les conditions de cette phrase (nature du bien, usage, personne, durée…) ; false \
si une condition n'est pas remplie, si la question ne permet pas de le savoir, \
ou si aucune phrase ne vise cette situation.

Réponds UNIQUEMENT par ce JSON, sans texte autour :
{"phrase": "<phrase recopiée>", "remplie": true}"""


def _situation_dans_exception(question: str, passages: list[str], llm: LLM) -> bool:
    """La situation de la question remplit-elle l'exonération citée ?

    Le verdict compte seulement avec une phrase recopiée retrouvée dans les
    passages cités ; sans preuve ou réponse illisible, l'omission signalée
    est gardée (seconde rédaction, comme avant)."""
    liste = "\n".join(f"- « {p} »" for p in passages)
    message = f"Question (situation de l'utilisateur) : {question}\n\nPassages de l'exonération :\n{liste}"
    try:
        verdict = json.loads(llm.generer(CONSIGNE_SITUATION_EXCEPTION, message))
    except json.JSONDecodeError:
        return False
    if not isinstance(verdict, dict) or verdict.get("remplie") is not True:
        return False
    phrase = str(verdict.get("phrase") or "").strip()
    return bool(phrase) and any(_passage_present(phrase, p, SEUIL_CITATION) for p in passages)


CONSIGNE_JUGE_CONCLUSION = """Tu es le second relecteur, indépendant, de la réponse \
d'un assistant juridique destiné à des professionnels de l'immobilier. Les passages \
cités par la réponse sont exacts. Tu vérifies seulement le raisonnement qui va des \
articles cités à la conclusion donnée à la question.

1. phrase : recopie mot pour mot, depuis les articles cités, la phrase qui tranche la \
question posée.
2. regle : écris ce que cette phrase prévoit pour la situation de la question : qui \
en profite ou qui en a la charge, à quelles conditions, après quelle formalité ou \
quel délai.
3. reponse_article : la réponse que cette règle donne à la question.
4. conclusion_juste : true si la réponse directe de l'assistant (sa première phrase) \
dit la même chose que la règle ; false si elle dit l'inverse, attribue le droit ou \
l'obligation à une autre personne que la règle, ou présente comme automatique ou sans \
condition ce que la règle soumet à une condition, une formalité ou un seuil que la \
question ne dit pas remplis.
5. deduction : recopie mot pour mot la phrase de la réponse qui tire des articles une \
conséquence (« donc », « ainsi », « par conséquent », « ce qui signifie ») qu'ils ne \
permettent pas de tirer ; chaîne vide s'il n'y en a pas.

Ne relève pas un détail secondaire omis, une tournure maladroite ni une précision \
absente qui ne change pas la réponse. Dans le doute, conclusion_juste vaut true et \
deduction reste vide.

Réponds UNIQUEMENT par ce JSON, sans texte autour :
{"phrase": "<phrase recopiée>", "regle": "<règle pour cette situation>", \
"reponse_article": "<réponse de la règle>", "conclusion_juste": true, "deduction": ""}"""


@dataclass
class DefautConclusion:
    """Défaut relevé par le second juge : `deduction` est la phrase de la
    réponse à retirer (vide si c'est la conclusion elle-même qui est fausse)."""

    motif: str
    deduction: str = ""
    # Conclusion contraire : règle de l'article pour la situation et phrase
    # qui la porte (recopiée, vérifiée), pour la rédaction corrigée.
    regle: str = ""
    phrase: str = ""


def verifier_conclusion(
    question: str,
    reponse: ReponseGeneree,
    resultats: list[_ResultatRecherche],
    llm: LLM,
) -> DefautConclusion | None:
    """Second juge, indépendant du premier : la conclusion donnée à la
    question est-elle celle des articles cités ?

    Les affirmations sont vérifiées une à une par le juge de fidélité ; il
    acceptait pourtant des conclusions fausses tirées de citations exactes
    (2026-12-01, gpt-oss-120b) : v103 (dégrèvement attribué au nouveau
    propriétaire, art. 1404 du CGI), v168 (extension des hypothèques dite
    automatique, alors qu'elle « n'a lieu que par la publication », art. 6-1
    de la loi de 1965), t05 (« les parents ne peuvent donc pas être
    cautions », déduit de l'interdiction d'imposer leur cosignature). Le
    second juge part de la phrase qui tranche, recopiée et vérifiée comme
    une citation : sans cette preuve, son avis est ignoré. Une réponse
    illisible vaut aussi accord (contrôle ajouté à un garde-fou déjà passé).
    """
    if reponse.refus:
        return None
    cites = _articles_cites(reponse, resultats)
    message = (
        f"Question : {question}\n\nRéponse :\n{reponse.reponse}\n\n"
        f"Articles cités :\n{_bloc_articles(cites, requete=question)}"
    )
    try:
        verdict = json.loads(llm.generer(CONSIGNE_JUGE_CONCLUSION, message))
    except (json.JSONDecodeError, ModeleIndisponible) as exc:
        # Visible dans le journal : une clé refusée (401) passait inaperçue
        # et la réponse sortait sans second juge (2026-12-13).
        logger.warning("second juge de la conclusion sans avis : %s", exc)
        return None
    if not isinstance(verdict, dict):
        return None
    phrase = str(verdict.get("phrase") or "").strip()
    if not phrase or not any(_passage_present(phrase, r.content, SEUIL_CITATION) for r in cites):
        return None
    regle = str(verdict.get("reponse_article") or verdict.get("regle") or "").strip()
    if verdict.get("conclusion_juste") is False:
        return DefautConclusion(
            f"conclusion contraire à l'article : {regle} (« {phrase} »)", regle=regle, phrase=phrase
        )
    deduction = str(verdict.get("deduction") or "").strip()
    if deduction and _normaliser(deduction) in _normaliser(reponse.reponse):
        return DefautConclusion(f"déduction que l'article ne permet pas : « {deduction} »", deduction)
    return None


# Réponse à risque pour le second juge : réponse directe « Oui » / « Non »
# assortie d'une condition, d'une exception ou d'une déduction.
_OUI_NON_DEBUT = re.compile(r"^\W*(?:oui|non)\b", re.IGNORECASE)
_CONCLUSION_A_RISQUE = re.compile(
    r"à condition|sous réserve|\bsauf\b|\bdonc\b|par conséquent", re.IGNORECASE
)


def conclusion_a_relire(reponse: ReponseGeneree) -> bool:
    """Le second juge relit-il cette réponse ?

    Les trois conclusions fausses acceptées (v103, v168, t05) tranchent par
    « Oui » / « Non » en s'appuyant sur une condition (« à condition que »),
    une exception (« sauf ») ou une déduction (« donc ») : 13 réponses
    acceptées sur 268 des traces (2026-12-04), dont les trois. Réserve :
    critère choisi en voyant ces trois cas. y031, refusée à tort par le
    second juge (Kimi), n'en fait pas partie."""
    texte = reponse.reponse or ""
    return (
        not reponse.refus
        and _OUI_NON_DEBUT.match(texte) is not None
        and _CONCLUSION_A_RISQUE.search(texte) is not None
    )


def verifier_conclusion_vote(
    question: str,
    reponse: ReponseGeneree,
    resultats: list[_ResultatRecherche],
    llm: LLM,
    tirages: int = 3,
) -> DefautConclusion | None:
    """verifier_conclusion à la majorité de plusieurs tirages.

    Les verdicts des juges Groq changent d'un tirage à l'autre même à
    température nulle (120b sur v103, v168, t05 : 2/3, 3/3 puis 0/3 le
    2026-12-03). Un défaut n'est retenu que s'il est relevé par la majorité ;
    on s'arrête dès qu'elle est atteinte dans un sens ou dans l'autre
    (deux tirages suffisent quand ils concordent)."""
    majorite = tirages // 2 + 1
    defauts: list[DefautConclusion] = []
    accords = 0
    for _ in range(tirages):
        defaut = verifier_conclusion(question, reponse, resultats, llm)
        if defaut is None:
            accords += 1
        else:
            defauts.append(defaut)
        if len(defauts) >= majorite:
            # Conclusion fausse plutôt que simple déduction, si un tirage l'a dit.
            return next((d for d in defauts if not d.deduction), defauts[0])
        if accords >= majorite:
            return None
    return None


CONSIGNE_CORRECTION_CONCLUSION = """Un relecteur indépendant a jugé que la conclusion \
d'une première rédaction était contraire à l'article. Selon lui, la règle prévoit, pour \
cette situation : {regle}
Phrase de l'article qui tranche : « {phrase} »
Rédige la réponse en partant de cette phrase : ta première phrase répond à la question \
avec les conditions, la formalité ou la personne que cette phrase prévoit, et tu cites \
cette phrase. Ta réponse sera lue seule, sans la première rédaction : ne la commence \
pas par « Mais », « Cependant » ou un autre mot de liaison. Si elle ne répond pas à la \
question posée, refuse."""


def consigne_correction(defaut: DefautConclusion) -> str | None:
    """Complément de rédaction tiré d'un avis « conclusion contraire » du
    second juge ; None pour une simple déduction (retirée, pas réécrite).

    Le juge donnait déjà la bonne conclusion et sa phrase, vérifiée mot pour
    mot, mais la réponse était refusée (examen 3 : z032, z047, z056, z060).
    Correction avec retour externe (CRITIC, ICLR 2024 ; RARR, ACL 2023), la
    seule qui améliore de façon fiable selon Huang et al. (ICLR 2024)."""
    if defaut.deduction or not defaut.phrase:
        return None
    return CONSIGNE_CORRECTION_CONCLUSION.format(regle=defaut.regle, phrase=defaut.phrase)


# Autorité, formalité ou acteur dont dépend une règle : s'ils figurent dans la
# règle du juge et dans la phrase de l'article, la réponse corrigée doit les
# nommer (z032 : « le juge peut autoriser l'administrateur provisoire »,
# rendu par « l'administrateur provisoire peut céder »).
_TERMES_DECISIFS = re.compile(
    r"\b(juge|tribunal|autoris\w*|accord|assemblée générale|délibération|unanimité"
    r"|majorité|notifi\w*|préfet|maire|commune|notaire|syndic)\b",
    re.IGNORECASE,
)


def _racine_terme(terme: str) -> str:
    """Forme comparable d'un terme décisif (« autoriser », « autorisation » →
    « autoris »)."""
    terme = terme.lower()
    for racine in ("autoris", "notifi"):
        if terme.startswith(racine):
            return racine
    return terme


# Mot de liaison en tête : la correction se lit comme la suite de la première
# rédaction (z032, 2026-12-16 : « Mais la cession à titre gracieux… »).
_LIAISON_INITIALE = re.compile(
    r"^\W*(mais|cependant|toutefois|en revanche|or|néanmoins|pourtant)\b", re.IGNORECASE
)


def termes_omis(defaut: DefautConclusion, reponse: ReponseGeneree) -> list[str]:
    """Défauts de la réponse corrigée, sans LLM : termes décisifs communs à la
    règle du juge et à la phrase de l'article qu'elle ne nomme pas, et mot de
    liaison en tête (« Mais… ») ; vide si la réponse est un refus."""
    if reponse.refus:
        return []
    texte = reponse.reponse.lower()
    if m := _LIAISON_INITIALE.match(texte):
        return [f"une première phrase autonome (pas de « {m.group(1)} » en tête)"]
    communs = {_racine_terme(m.group(1)) for m in _TERMES_DECISIFS.finditer(defaut.regle)} & {
        _racine_terme(m.group(1)) for m in _TERMES_DECISIFS.finditer(defaut.phrase)
    }
    return sorted(t for t in communs if t not in texte)


CONSIGNE_TERMES_OMIS = """
Une rédaction corrigée omettait : {termes}. Corrige-le dans ta première phrase, \
comme l'article le fait."""


def appliquer_defaut_conclusion(reponse: ReponseGeneree, defaut: DefautConclusion) -> ReponseGeneree:
    """Réponse après l'avis du second juge : refus si la conclusion est
    fausse ; sinon la déduction fautive est retirée comme une affirmation
    rejetée (cf. _tronquer : refus si c'est la réponse directe)."""
    motif = f"second juge : {defaut.motif}"
    if not defaut.deduction:
        return ReponseGeneree(refus=True, motif=motif)
    affirmations = _decouper_en_affirmations(reponse.reponse)
    cible = _normaliser(defaut.deduction)
    rejetees = [
        a for a in affirmations
        if (forme := _normaliser(a)) and (forme in cible or cible in forme)
    ]
    if not rejetees:
        return ReponseGeneree(refus=True, motif=motif)
    tronquee = _tronquer(reponse, affirmations, rejetees)
    return tronquee if tronquee.refus else tronquee.model_copy(update={"motif": motif})

def precision_regimes(
    reponse: ReponseGeneree, resultats: list[_ResultatRecherche]
) -> str | None:
    """Phrase qui rappelle le régime particulier des articles cités (« L'article
    41-16 relève des dispositions : « Section 2 : … deux copropriétaires ». »),
    tirée de leur intitulé ; None si aucun article cité n'en relève."""
    phrases = []
    for r in _articles_cites(reponse, resultats):
        section = r.metadata.get("section") or ""
        if _REGIME_PARTICULIER.search(section):
            dernier = section.split(" > ")[-1].strip()
            phrases.append(f"L'article {r.metadata.get('article', '?')} relève de : « {dernier} ».")
        champ = champ_application(r.content)
        if champ:
            phrases.append(f"L'article {r.metadata.get('article', '?')} vaut « {champ} ».")
    return " ".join(dict.fromkeys(phrases)) or None


def ajouter_precision(
    reponse: ReponseGeneree, resultats: list[_ResultatRecherche]
) -> ReponseGeneree:
    """Réponse complétée du rappel de régime particulier (precision_regimes).

    Quand une omission est signalée et que la seconde rédaction échoue aux
    garde-fous, la première est gardée : le rappel, tiré tel quel des
    intitulés, l'empêche de passer pour la règle commune (t15)."""
    precision = precision_regimes(reponse, resultats)
    if reponse.refus or precision is None:
        return reponse
    return reponse.model_copy(update={"reponse": f"{reponse.reponse}\n\nPrécision : {precision}"})


def _sens_premiere_phrase(reponse: str) -> tuple[str | None, bool]:
    """« oui » / « non » de tête (ou None) et caractère négatif de la
    première phrase, mot de tête retiré."""
    tete = _OUI_NON_TETE.match(reponse)
    reste = reponse[tete.end():] if tete else reponse
    phrase = re.split(r"(?<=[.!?])\s", reste.strip(), maxsplit=1)[0]
    return (tete.group(2).lower() if tete else None), _negative(phrase)


def conclusion_inversee(premiere: ReponseGeneree, seconde: ReponseGeneree) -> bool:
    """La seconde rédaction (complétude) renverse-t-elle la conclusion de la
    première au lieu de la compléter ?

    n08 (2026-12-10) : « un logement très énergivore ne peut pas être mis en
    location » ; l'omission signalée (art. 20-1 : le bail reste valable) a
    produit « Oui, il peut être mis en location, mais… » — chaque phrase est
    vraie, la conclusion est trompeuse. Seulement quand l'une des deux
    réponses ouvre par « Oui » / « Non » (question fermée) : deux mots de
    tête se comparent entre eux, sinon le sens de la première phrase.

    Et seulement sur le même article de tête : une seconde rédaction qui
    conclut autrement en s'appuyant d'abord sur un autre article (la règle
    générale omise : t15, art. 22 au lieu de l'art. 41-16) corrige la
    première, elle ne la renverse pas par erreur."""
    if premiere.refus or seconde.refus or not premiere.citations or not seconde.citations:
        return False
    tete_1, tete_2 = premiere.citations[0], seconde.citations[0]
    if (tete_1.doc_id, str(tete_1.article)) != (tete_2.doc_id, str(tete_2.article)):
        return False
    tete1, negatif1 = _sens_premiere_phrase(premiere.reponse)
    tete2, negatif2 = _sens_premiere_phrase(seconde.reponse)
    if tete1 and tete2:
        return tete1 != tete2
    if tete1 is None and tete2 is None:
        return False
    return negatif1 != negatif2


def joindre_omission(
    reponse: ReponseGeneree, omission: str, resultats: list[_ResultatRecherche]
) -> ReponseGeneree:
    """Première réponse complétée de la règle omise, recopiée telle quelle.

    Utilisé quand la seconde rédaction renverse la conclusion : la phrase
    omise, déjà retrouvée mot pour mot dans un article par
    verifier_completude, est jointe sans appel LLM, avec sa citation. Omission
    sans phrase recopiée (rappel de régime) : rappel des intitulés."""
    trouve = re.search(r"\(« (.+) »\)\s*$", omission, re.DOTALL)
    regle = trouve.group(1).strip() if trouve else ""
    source = next(
        (r for r in resultats if regle and _passage_present(regle, r.content, SEUIL_CITATION)), None
    )
    if source is None:
        return ajouter_precision(reponse, resultats)
    article = str(source.metadata.get("article", "?"))
    texte = f"{reponse.reponse}\n\nÀ noter (article {article}) : « {regle} »"
    citations = [*reponse.citations, Citation(doc_id=source.doc_id, article=article, passage=regle)]
    return reponse.model_copy(update={"reponse": texte, "citations": citations})



@dataclass(frozen=True)
class _RegimeConditionnel:
    """Régime particulier qui ne vaut que si un fait de la situation l'y
    place : la question doit le nommer pour que sa règle soit donnée seule."""

    doc_id: str
    intitule: re.Pattern | None  # niveau d'intitulé des articles du régime
    nomme: re.Pattern  # mots de la question qui le nomment
    sujet: str  # « Si <sujet> « intitulé » … »
    # Régime posé par le texte de l'article, hors de tout intitulé propre
    # (art. 11-1 de la loi de 1989, au Titre Ier commun) ; `libelle` tient
    # alors lieu d'intitulé dans l'hypothèse.
    contenu: re.Pattern | None = None
    libelle: str = ""


_REGIMES_CONDITIONNELS = (
    # Loi de 1989 : meublés (Titre Ier bis) et bail mobilité (Titre Ier ter) ;
    # la règle commune est au Titre Ier (location vide). « mobilier » nomme
    # un meublé (inventaire, v023), pas « immobilier ».
    _RegimeConditionnel(
        "loi_06_07_1989",
        re.compile(r"^Titre Ier (?:bis|ter)\b"),
        re.compile(r"meubl|\bmobili", re.IGNORECASE),
        "le bail relève du",
    ),
    # Loi de 1965 : syndicat à deux copropriétaires (art. 41-13 à 41-23).
    # t15 en réel (2026-12-01) : « 60 % des tantièmes, peut-il décider seul ? »
    # recevait « Oui » (art. 41-16), au lieu de la réduction des voix de
    # l'art. 22. Une décision prise seule par « l'autre » copropriétaire, ou
    # « mon copropriétaire » (v040), n'existe que dans ce régime : la question
    # le nomme (v041, 2026-12-01 : la rédaction sur le régime commun y
    # appliquait l'art. 42, travaux votés en assemblée).
    _RegimeConditionnel(
        "loi-n°65-557_du_10_juillet_1965",
        re.compile(r"deux copropriétaires", re.IGNORECASE),
        re.compile(
            r"\b(?:deux|2) (?:copropriétaires|propriétaires|lots)\b|\bque deux\b"
            r"|\bunilatéral|\bl'autre copropriétaire\b|\bmon copropriétaire\b",
            re.IGNORECASE,
        ),
        "la copropriété relève de la",
    ),
    # Petites copropriétés (art. 41-8 à 41-12 : au plus cinq lots ou budget
    # sous 15 000 €). q23 : majorité de désignation du syndic donnée par
    # l'art. 41-11 au lieu de l'art. 25.
    _RegimeConditionnel(
        "loi-n°65-557_du_10_juillet_1965",
        re.compile(r"petites copropriétés", re.IGNORECASE),
        re.compile(
            r"\bpetites? copropriétés?\b|\b(?:cinq|5|quatre|4|trois|3) lots\b|15 ?000", re.IGNORECASE
        ),
        "la copropriété relève de la",
    ),
    # CGI : plus-values professionnelles (art. 151 sexies à 151 septies B,
    # 238 quindecies). c01 (test réel, 2026-12-09) : « un commerce vendu
    # 480 000 €, comment se passe la plus-value ? » recevait l'abattement de
    # l'art. 151 septies B, puis la règle de l'art. 151 sexies, comme règle
    # de la vente d'un commerce ; or « commerce » désigne aussi les murs,
    # vendus par un particulier (art. 150 U). Seuls les mots qui placent la
    # vente dans une activité professionnelle nomment ce régime.
    _RegimeConditionnel(
        "code_impot",
        re.compile(
            r"Plus-values réalisées dans le cadre d'une activité"
            r"|Exonération des plus-values réalisées lors de la cession d'une entreprise",
            re.IGNORECASE,
        ),
        re.compile(
            r"fonds de commerce|\bentreprise|\bactivité (?:professionnelle|commerciale|artisanale"
            r"|industrielle|libérale|agricole)|\bexploitant|\bexploitation\b|\bartisan|\bagricult"
            r"|\bprofession libérale|\bbranche (?:complète )?d'activité|\bclientèle|\bBIC\b"
            r"|bénéfices industriels|\bsociété|\bprofessionnel",
            re.IGNORECASE,
        ),
        "la plus-value relève du",
    ),
    # Loi de 1989, art. 11-1 : reconduction plus courte après un congé pour
    # vente par lots, réservée aux bailleurs des secteurs locatifs de l'art.
    # 41 ter de la loi de 1986 (institutionnels). z014 (examen 3) : « mon
    # bailleur, qui vend plus de cinq logements » recevait « Oui », condition
    # du bailleur omise ; acceptée par le juge et par Kimi.
    _RegimeConditionnel(
        "loi_06_07_1989",
        None,
        re.compile(
            r"institutionnel|bailleur social|\bHLM\b|personne morale|\bsociété|\bSCI\b"
            r"|assureur|assurance|investisseur|\bbanque|\borganisme|41 ter",
            re.IGNORECASE,
        ),
        "le bailleur relève",
        contenu=re.compile(r"bailleur relevant de secteurs locatifs définis", re.IGNORECASE),
        libelle="des secteurs locatifs de l'article 41 ter de la loi n° 86-1290 du 23 décembre 1986",
    ),
)


def _regime_conditionnel(r: _ResultatRecherche) -> tuple[_RegimeConditionnel, str] | None:
    """Régime conditionnel de l'article et le niveau d'intitulé qui le
    désigne (« Titre Ier ter : … bail mobilité »), ou None."""
    for regime in _REGIMES_CONDITIONNELS:
        if r.doc_id != regime.doc_id:
            continue
        if regime.contenu is not None:
            if regime.contenu.search(r.content):
                return regime, regime.libelle
            continue
        for niveau in (r.metadata.get("section") or "").split(" > "):
            if regime.intitule is not None and regime.intitule.search(niveau.strip()):
                return regime, niveau.strip()
    return None


def _hypothese(r: _ResultatRecherche) -> str:
    """« le bail relève du « Titre Ier ter : … » » pour un article de régime
    conditionnel, "" sinon."""
    trouve = _regime_conditionnel(r)
    if trouve is None:
        return ""
    regime, intitule = trouve
    return f"{regime.sujet} « {intitule} »"


def regime_particulier_non_nomme(
    question: str, reponse: ReponseGeneree, resultats: list[_ResultatRecherche]
) -> bool:
    """La réponse ne s'appuie que sur des articles de régimes particuliers
    conditionnels (_REGIMES_CONDITIONNELS) que la question ne nomme pas.

    s02 (2026-11-29) : une colocation, sans autre précision sur le bail,
    recevait la règle du bail mobilité (art. 25-13, solidarité « réputée non
    écrite ») ; la règle commune (art. 8-1, solidarité éteinte six mois après
    le congé) était fournie. Mêmes cas dans les traces passées : n04 (congé
    d'un locataire âgé, art. 25-8 au lieu de 15), q02, v139 ; en copropriété,
    t15 (art. 41-16 au lieu de 22)."""
    if reponse.refus or not reponse.citations:
        return False
    cites = _articles_cites(reponse, resultats)
    regimes = [_regime_conditionnel(r) for r in cites]
    return (
        bool(cites)
        and all(regimes)
        and not any(trouve[0].nomme.search(question) for trouve in regimes if trouve)
    )


def articles_regime_commun(resultats: list[_ResultatRecherche]) -> list[_ResultatRecherche]:
    """Les articles récupérés, sans ceux des régimes particuliers conditionnels."""
    return [r for r in resultats if _regime_conditionnel(r) is None]


def rappeler_regime_particulier(
    reponse: ReponseGeneree, particuliere: ReponseGeneree, resultats: list[_ResultatRecherche]
) -> ReponseGeneree:
    """Réponse sur le régime commun, suivie de la règle du régime particulier
    que donnait la première rédaction : son passage, déjà vérifié mot pour mot,
    et l'intitulé de son titre, sans appel LLM."""
    if reponse.refus:
        return reponse
    # Passages regroupés par article : deux passages du même article
    # répétaient l'hypothèse entière (v041, 2026-12-01).
    passages: dict[tuple[str, str], list[str]] = {}
    for c in particuliere.citations:
        article = next(
            (r for r in resultats if (r.doc_id, str(r.metadata.get("article"))) == (c.doc_id, str(c.article))),
            None,
        )
        hypothese = _hypothese(article) if article else ""
        if hypothese and c.passage not in passages.setdefault((hypothese, str(c.article)), []):
            passages[(hypothese, str(c.article))].append(c.passage)
    phrases = [
        f"si {hypothese}, l'article {article} prévoit : " + " ; ".join(f"« {p} »" for p in liste)
        for (hypothese, article), liste in passages.items()
    ]
    if not phrases:
        return reponse
    texte = f"{reponse.reponse}\n\nPrécision : {' ; '.join(dict.fromkeys(phrases))}."
    return reponse.model_copy(
        update={"reponse": texte, "citations": [*reponse.citations, *particuliere.citations]}
    )


def reserver_regime_particulier(
    reponse: ReponseGeneree, resultats: list[_ResultatRecherche]
) -> ReponseGeneree:
    """Réponse sur un régime particulier conditionnel que la question ne nomme pas,
    présentée comme valant seulement pour ce régime, quand la rédaction sur le
    régime commun a échoué : elle n'est plus donnée pour la règle générale
    (s02 : « Non, le bailleur ne peut pas exiger… » tiré du bail mobilité).
    Sans appel LLM : l'intitulé vient de l'article cité."""
    if reponse.refus:
        return reponse
    hypotheses = []
    for r in _articles_cites(reponse, resultats):
        hypothese = _hypothese(r)
        if hypothese and hypothese not in hypotheses:
            hypotheses.append(hypothese)
    if not hypotheses:
        return reponse
    texte = (
        f"Si {' ou si '.join(hypotheses)} (la question ne le précise pas) : {reponse.reponse}\n\n"
        "Dans un autre cas, les articles trouvés ne permettent pas de répondre."
    )
    return reponse.model_copy(update={"reponse": texte})

CONSIGNE_HORS_REGIME = """Tu lis la question d'un utilisateur à un assistant juridique et les intitulés des textes sur lesquels la réponse s'appuie. Ces textes ne valent que pour un régime particulier.

1. « cadre_textes » : le type de logement, de bail ou de contrat que visent ces textes, d'après leurs intitulés.
2. « mots » : recopie mot pour mot, en six mots au plus, les mots de la question qui nomment le type de logement, de bail ou de contrat de l'utilisateur ; "" si la question n'en nomme pas.
3. « incompatible » : true seulement si ce type ne peut en aucun cas relever du cadre des textes (un logement de fonction lié à un contrat de travail n'est pas un bail meublé) ; false s'il peut en relever (un « appartement » peut être loué meublé), si la question n'en nomme pas, ou en cas de doute.

Réponds UNIQUEMENT par ce JSON, sans texte autour :
{"cadre_textes": "<...>", "mots": "<...>", "incompatible": false}"""


def situation_hors_regime(
    question: str,
    reponse: ReponseGeneree,
    resultats: list[_ResultatRecherche],
    llm: LLM,
) -> str | None:
    """Mots de la question qui la placent hors du régime particulier des
    articles cités, ou None.

    yh06 (hors corpus, 2026-11-15) : « préavis d'un salarié qui quitte son
    logement de fonction » ; la réponse appliquait le préavis d'un mois des
    meublés et du bail mobilité (art. 25-8, 25-15), le juge l'acceptait et le
    rappel du régime (ajouter_precision) ne la rendait pas juste. Appelé
    seulement là où ce rappel serait ajouté. Le verdict compte seulement si
    les mots recopiés se retrouvent dans la question."""
    intitules = _intitules_particuliers(reponse, resultats)
    if reponse.refus or not intitules:
        return None
    liste = "\n".join(f"- « {i} »" for i in intitules)
    message = f"Question : {question}\n\nIntitulés des textes cités :\n{liste}"
    try:
        verdict = json.loads(llm.generer(CONSIGNE_HORS_REGIME, message))
    except json.JSONDecodeError:
        return None
    if not isinstance(verdict, dict) or verdict.get("incompatible") is not True:
        return None
    mots = str(verdict.get("mots") or "").strip()
    # Mots retrouvés dans la question, courts : la question recopiée en
    # entier n'est pas la désignation d'un autre cadre (v041, 2026-11-15).
    if not mots or len(mots.split()) > 6 or _normaliser(mots) not in _normaliser(question):
        return None
    return mots


# Article qui borne le champ (« … de l'article 31 du code … » → « 31 »).
_ARTICLE_VISE = re.compile(r"\barticle\s+(\d[\w-]*)")


# Règle suivie de la condition qui la borne, énumérée : « … sont imposées
# après un abattement de 10 % … lorsque ces plus-values portent sur :
# 1° Des biens immobiliers … ; 2° … » (art. 151 septies B du CGI).
_REGLE_CONDITION_ENUMEREE = re.compile(
    r"(?P<regle>[^.;\n]{20,600}?)\s*\b(?P<condition>(?:lorsque|lorsqu'|à condition que|"
    r"à la condition que|sous réserve que)[^.;:\n]{0,250}:\s*\n"
    r"(?:[ \t]*(?:\d+°|[a-z]\)|-|–)[^\n]*(?:\n|$)){1,12})",
    re.IGNORECASE,
)
# Mots trop courants pour dire si la réponse reprend une phrase.
_MOTS_VIDES_CONDITION = frozenset(
    ["les", "des", "une", "dans", "pour", "par", "sur", "aux", "est", "sont", "qui", "que", "dont", "avec", "cette", "ces", "leur", "leurs", "ont", "été", "être", "plus", "sous", "entre", "ainsi", "elle", "elles", "son", "ses", "même", "tout", "tous", "toute"]
)
# Au-delà, la condition recopiée est coupée (une liste de huit systèmes de
# chauffage, d'éclairage… pour le dégrèvement de l'art. 1391 E).
LONGUEUR_MAX_CONDITION = 600


def _mots_condition(texte: str) -> set[str]:
    """Mots significatifs d'un texte, sans accents, réduits à leurs 7 premières
    lettres (« immobiliers » et « immobilier » se confondent)."""
    texte = unicodedata.normalize("NFKD", texte.lower())
    texte = "".join(c for c in texte if not unicodedata.combining(c))
    return {m[:7] for m in re.findall(r"[a-z]{4,}", texte) if m not in _MOTS_VIDES_CONDITION}


def condition_omise(reponse: str, article: str) -> str | None:
    """Condition énumérée de l'article (« lorsque … : 1° … ; 2° … ») dont la
    réponse reprend la règle sans aucun des cas énumérés ; None sinon.

    c01 (test réel de l'utilisateur, 2026-12-09) : « un commerce vendu
    480 000 €, comment se passe la plus-value ? » recevait l'abattement de
    10 % par année au-delà de la cinquième (art. 151 septies B) comme règle de
    la vente d'un commerce ; l'article ne l'applique qu'aux biens immobiliers
    affectés à l'exploitation. Phrase vraie, donc acceptée par la fidélité.
    Règle reprise : 60 % au moins de ses mots dans la réponse ; condition
    omise : au plus un mot propre à la liste. Rejeu sur 764 réponses
    acceptées des traces : c01 et v086 (dégrèvement de l'art. 1391 E sans les
    travaux qu'il vise), aucune autre."""
    mots_reponse = _mots_condition(reponse)
    for m in _REGLE_CONDITION_ENUMEREE.finditer(article):
        regle = _mots_condition(m["regle"])
        propres = _mots_condition(m["condition"]) - regle
        if len(regle) < 6 or not propres:
            continue
        if len(regle & mots_reponse) / len(regle) >= 0.6 and len(propres & mots_reponse) <= 1:
            condition = " ".join(m["condition"].split())
            if len(condition) > LONGUEUR_MAX_CONDITION:
                condition = condition[:LONGUEUR_MAX_CONDITION].rsplit(" ", 1)[0] + " …"
            return condition
    return None


def rappeler_champ(
    reponse: ReponseGeneree, resultats: list[_ResultatRecherche]
) -> ReponseGeneree:
    """Réponse complétée du champ d'application d'un article cité, quand elle
    ne nomme pas l'article qui borne ce champ, et de la condition énumérée
    d'un article cité qu'elle omet (condition_omise).

    vh13 (2026-11-05) : les plafonds de l'art. 2 terdecies G (annexe III du
    CGI), qui ne valent que pour la déduction de l'article 31, étaient donnés
    comme ceux du logement social ; le juge acceptait, malgré la ligne
    « Champ d'application » et sa consigne. Le rappel est tiré tel quel de
    l'article : il ne coûte aucun appel et ne peut rien inventer."""
    if reponse.refus:
        return reponse
    texte = _normaliser(reponse.reponse)
    phrases = []
    for r in _articles_cites(reponse, resultats):
        champ = champ_application(r.content)
        vise = _ARTICLE_VISE.search(champ or "")
        if champ is None or (vise and _normaliser(f"article {vise.group(1)}") in texte):
            continue
        phrases.append(f"L'article {r.metadata.get('article', '?')} vaut seulement « {champ} ».")
    for r in _articles_cites(reponse, resultats):
        condition = condition_omise(reponse.reponse, r.content)
        if condition is not None:
            phrases.append(f"L'article {r.metadata.get('article', '?')} vaut seulement « {condition} ».")
    if not phrases:
        return reponse
    precision = " ".join(dict.fromkeys(phrases))
    return reponse.model_copy(update={"reponse": f"{reponse.reponse}\n\nPrécision : {precision}"})


def _premier_non_cite(
    reponse: ReponseGeneree, resultats: list[_ResultatRecherche]
) -> _ResultatRecherche | None:
    """Premier article récupéré, s'il n'est pas cité par la réponse."""
    if not resultats or not reponse.citations:
        return None
    premier = resultats[0]
    cites = {(c.doc_id, str(c.article)) for c in reponse.citations}
    if (premier.doc_id, str(premier.metadata.get("article"))) in cites:
        return None
    return premier


def _intitules_particuliers(
    reponse: ReponseGeneree, resultats: list[_ResultatRecherche]
) -> list[str]:
    """Dernier niveau d'intitulé des articles cités qui relèvent d'un régime
    particulier (« Section 2 : Dispositions particulières aux syndicats dont
    le nombre de voix est réparti entre deux copropriétaires »), sans doublon."""
    intitules: list[str] = []
    for r in _articles_cites(reponse, resultats):
        section = r.metadata.get("section") or ""
        if not _REGIME_PARTICULIER.search(section):
            continue
        dernier = section.split(" > ")[-1].strip()
        if dernier not in intitules:
            intitules.append(dernier)
    return intitules



# Une même personne glosée sous deux rôles de l'article (v108, 2026-12-13 :
# « un tiers (ici votre voisin) » puis « le propriétaire du fonds (le
# voisin) ») : l'article est appliqué à une situation qui n'est pas la sienne.
# Rejeu sur 1 238 réponses des traces : v108 seule signalée.
_GLOSE_DE_ROLE = re.compile(
    r"(?P<avant>[^().;:,«»\n]{0,80}?)\s*\((?:ici\s+|c['’]est-à-dire\s+|soit\s+|à savoir\s+)?"
    r"(?P<personne>(?:votre|vos|le|la|les|l['’]|vous|lui)\s*[\wéèêàç-]+|vous)\s*\)",
    re.IGNORECASE,
)
_DETERMINANT_DE_ROLE = re.compile(r"\b(?:le|la|les|un|une|l['’])\s*", re.IGNORECASE)


def role_double(texte: str) -> str | None:
    """Écart des rôles (au format de verifier_roles) quand une même personne
    reçoit deux rôles de l'article dans la réponse ; None sinon."""
    roles: dict[str, list[str]] = {}
    for glose in _GLOSE_DE_ROLE.finditer(texte):
        avant = glose.group("avant")
        determinants = list(_DETERMINANT_DE_ROLE.finditer(avant))
        if not determinants:
            continue
        role = avant[determinants[-1].end():].strip().lower()
        if not role or len(role.split()) > 4:
            continue
        personne = re.sub(
            r"^(?:votre|vos|le|la|les|l['’])\s*", "", glose.group("personne").strip().lower()
        )
        if role not in roles.setdefault(personne, []):
            roles[personne].append(role)
    for personne, liste in roles.items():
        if len(liste) >= 2:
            return (
                f"la réponse fait du {personne} à la fois « {liste[0]} » et « {liste[1]} » : "
                "un même acteur ne peut tenir deux rôles distincts de l'article ; l'article "
                "cité vise donc une autre situation que celle de la question"
            )
    return None
