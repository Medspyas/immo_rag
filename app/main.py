"""Point d'entrée de l'API web (FastAPI).

Routes : /health (le serveur répond, la base est-elle joignable ?), /ingest
(indexer un texte de loi), /query (poser une question), et /documents (lister
les textes indexés, en retirer un). /ingest et la suppression exigent la clé
d'administration (exiger_admin). La logique
de recherche et de génération réside dans app/rag/ et se teste indépendamment
de l'API ; ce module ne fait qu'assembler les composants à partir de .env et
les brancher sur les routes.

Les composants qui chargent un modèle ou ouvrent une connexion (embeddings,
reclasseur, base vectorielle, index BM25...) sont construits paresseusement,
au premier appel, et réutilisés ensuite (_cache) : la construction échoue si
la base ou un modèle est indisponible, et il ne faut pas empêcher /health de
répondre pour autant. Un échec de construction devient une réponse 503 plutôt
qu'un plantage du serveur.

FastAPI exécute les routes synchrones dans plusieurs threads : un verrou
garantit que deux premières requêtes simultanées ne chargent pas chacune les
modèles (plusieurs Go de mémoire en double).

Avec PRECHAUFFER=true, ces composants sont construits dès le démarrage, en
arrière-plan (cf. prechauffer) : sans cela, la première question attend le
chargement des modèles (jusqu'à 165 s mesurées dans Docker le 2026-11-05).
"""
from __future__ import annotations

import logging
import math
import secrets
import threading
from contextlib import asynccontextmanager

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings
from app.limite import FenetreGlissante
from app.models import HealthResponse, IngestRequest, QueryRequest
from app.rag.contextualizer import ContextGenerator, get_context_generator
from app.rag.embeddings import get_embedding_provider
from app.rag.generator import (
    LLM,
    ModeleIndisponible,
    ReponseGeneree,
    get_llm,
    get_llm_champ,
    get_llm_juge,
    get_llm_langage_courant,
    get_llm_roles,
)
from app.rag.kimi import get_second_juge
from app.rag.nli import NLIProvider, get_nli_provider
from app.rag.pipeline import (
    RapportIngestion,
    construire_index_bm25,
    construire_retriever,
    ingerer_document,
    repondre,
)
from app.rag.reranker import get_rerank_provider
from app.rag.vector_store import DocumentIndexe, VectorStore

settings = Settings()
# Journal d'uvicorn : le seul affiché par défaut dans `docker compose logs`.
journal = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def _cycle_de_vie(_app: FastAPI):
    if settings.prechauffer:
        _prechauffage_fini.clear()
        threading.Thread(target=prechauffer, daemon=True).start()
    yield


app = FastAPI(title="immo-rag", lifespan=_cycle_de_vie)

# Le front (phase 3) est servi depuis une autre origine que l'API : le
# navigateur bloque ses appels sauf origine autorisée ici. Liste vide par
# défaut : aucune origine extérieure acceptée.
if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

# Composants construits paresseusement, une seule fois (cf. docstring). Une
# ingestion réussie invalide "bm25" et "retriever" : le corpus a changé, l'un
# et l'autre doivent être reconstruits à la prochaine question.
_cache: dict[str, object] = {}
# Réentrant : _retriever appelle _get pendant qu'il tient déjà le verrou.
_verrou = threading.RLock()


def _get(nom: str, construire):
    with _verrou:
        if nom not in _cache:
            _cache[nom] = construire()
        return _cache[nom]


def _invalider_recherche() -> None:
    """Le corpus a changé : l'index BM25 en cache et le retriever qui l'utilise
    sont périmés, reconstruits à la prochaine question."""
    with _verrou:
        _cache.pop("bm25", None)
        _cache.pop("retriever", None)


def _vector_store() -> VectorStore:
    return _get(
        "vector_store",
        lambda: VectorStore(settings.database_url, settings.embeddings_dimension),
    )


def _retriever():
    with _verrou:
        if "retriever" not in _cache:
            embeddings = _get("embeddings", lambda: get_embedding_provider(settings))
            reranker = _get("reranker", lambda: get_rerank_provider(settings))
            bm25 = _get("bm25", lambda: construire_index_bm25(_vector_store()))
            _cache["retriever"] = construire_retriever(
                settings, embeddings, _vector_store(), bm25, reranker
            )
        return _cache["retriever"]


def _llm() -> LLM:
    return _get("llm", lambda: get_llm(settings))


def _juge() -> LLM:
    return _get("juge", lambda: get_llm_juge(settings))


def _redacteur_roles() -> LLM | None:
    return _get("redacteur_roles", lambda: get_llm_roles(settings))


def _second_juge() -> LLM | None:
    return _get("second_juge", lambda: get_second_juge(settings))


def _reformulateur() -> LLM | None:
    return _get("reformulateur", lambda: get_llm_langage_courant(settings))


def _redacteur_champ() -> LLM | None:
    return _get("redacteur_champ", lambda: get_llm_champ(settings))


def _nli() -> NLIProvider:
    return _get("nli", lambda: get_nli_provider(settings))


def _contextualizer() -> ContextGenerator:
    return get_context_generator(settings)


# Ouvert tant qu'aucun préchauffage n'est en cours : /query n'attend alors rien.
_prechauffage_fini = threading.Event()
_prechauffage_fini.set()


def prechauffer() -> None:
    """Charge les modèles locaux avant la première question.

    Une recherche factice charge les embeddings, l'index BM25 et le
    reclasseur ; une évaluation factice charge le NLI. Les questions reçues
    pendant ce temps attendent la fin du préchauffage (cf. query) au lieu de
    charger les mêmes modèles une seconde fois.

    Un échec ne bloque rien : il est journalisé, et la première question
    retente la construction et répond 503 si le composant manque toujours.
    """
    try:
        _retriever().search("préchauffage", k=1)
        _nli().evaluer(["Préchauffage."], "Préchauffage.")
        journal.info("préchauffage terminé")
    except Exception:  # noqa: BLE001 — journalisé, la question suivante retente
        journal.exception("préchauffage échoué")
    finally:
        _prechauffage_fini.set()


# Erreurs attendues lorsqu'un composant est indisponible : base injoignable,
# réglage invalide (ex. clé API manquante). Toute autre erreur remonte telle
# quelle, comme une erreur 500 non anticipée.
_ERREURS_COMPOSANT_INDISPONIBLE = (psycopg.OperationalError, ValueError)


def exiger_admin(x_admin_key: str | None = Header(default=None)) -> None:
    """Refuse une requête sans la clé d'administration (ADMIN_API_KEY).

    Sans clé configurée, la route est fermée (403) plutôt qu'ouverte : un
    oubli de configuration ne doit pas exposer la base. La comparaison à
    temps constant (secrets.compare_digest) ne laisse pas deviner la clé
    caractère par caractère d'après la durée de la réponse."""
    attendue = settings.admin_api_key
    if not attendue:
        raise HTTPException(status_code=403, detail="administration désactivée (ADMIN_API_KEY absente)")
    if x_admin_key is None or not secrets.compare_digest(x_admin_key.encode(), attendue.encode()):
        raise HTTPException(status_code=401, detail="clé d'administration invalide")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        psycopg.connect(settings.database_url, connect_timeout=2).close()
        db_status = "ok"
    except psycopg.OperationalError:
        db_status = "unreachable"
    return HealthResponse(status="ok", db=db_status)


@app.post("/ingest", response_model=RapportIngestion, dependencies=[Depends(exiger_admin)])
def ingest(payload: IngestRequest) -> RapportIngestion:
    try:
        embeddings = _get("embeddings", lambda: get_embedding_provider(settings))
        contextualizer = _contextualizer() if payload.contextualiser else None
        rapport = ingerer_document(
            payload.texte,
            payload.doc_id,
            embeddings=embeddings,
            vector_store=_vector_store(),
            contextualizer=contextualizer,
        )
    except _ERREURS_COMPOSANT_INDISPONIBLE as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    _invalider_recherche()
    return rapport


@app.get("/documents", response_model=list[DocumentIndexe])
def documents() -> list[DocumentIndexe]:
    try:
        return _vector_store().documents()
    except _ERREURS_COMPOSANT_INDISPONIBLE as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.delete("/documents/{doc_id}", status_code=204, dependencies=[Depends(exiger_admin)])
def supprimer_document(doc_id: str) -> None:
    try:
        supprimes = _vector_store().delete_by_doc(doc_id)
    except _ERREURS_COMPOSANT_INDISPONIBLE as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not supprimes:
        raise HTTPException(status_code=404, detail=f"document inconnu : {doc_id}")
    _invalider_recherche()


# Compteurs de /query : par visiteur sur une minute, pour tout le site sur un jour.
_par_minute = FenetreGlissante(60)
_par_jour = FenetreGlissante(24 * 3600)


def limiter_questions(request: Request) -> None:
    """Refuse (429) une question au-delà des limites (app/limite.py).

    L'adresse du visiteur est celle que voit uvicorn ; derrière le relais
    nginx, uvicorn la lit dans X-Forwarded-For si FORWARDED_ALLOW_IPS
    l'autorise (docker-compose.yml). L'en-tête Retry-After dit au client
    combien de secondes attendre."""
    visiteur = request.client.host if request.client else "inconnu"
    attente = _par_minute.attente(visiteur, settings.limite_questions_minute)
    if attente:
        raise HTTPException(
            status_code=429,
            detail="Trop de questions en peu de temps. Réessayez dans une minute.",
            headers={"Retry-After": str(math.ceil(attente))},
        )
    attente = _par_jour.attente("site", settings.limite_questions_jour)
    if attente:
        raise HTTPException(
            status_code=429,
            detail="Le nombre de questions du jour est atteint. Réessayez demain.",
            headers={"Retry-After": str(math.ceil(attente))},
        )


@app.post("/query", response_model=ReponseGeneree, dependencies=[Depends(limiter_questions)])
def query(payload: QueryRequest) -> ReponseGeneree:
    _prechauffage_fini.wait()
    try:
        retriever = _retriever()
        llm = _llm()
        juge = _juge()
        redacteur_roles = _redacteur_roles()
        reformulateur = _reformulateur()
        redacteur_champ = _redacteur_champ()
        second_juge = _second_juge()
        nli = _nli()
    except _ERREURS_COMPOSANT_INDISPONIBLE as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        return repondre(
            payload.question, retriever, llm, nli, settings, juge=juge,
            historique=payload.historique, redacteur_roles=redacteur_roles,
            reformulateur=reformulateur, redacteur_champ=redacteur_champ,
            second_juge=second_juge, precision_en_attente=payload.precision_en_attente,
        )
    except ModeleIndisponible as exc:
        # Tous les modèles saturés, même après attente : service momentanément
        # indisponible, pas une erreur du serveur.
        raise HTTPException(
            status_code=503, detail="modèle de langage saturé, réessayer plus tard"
        ) from exc
