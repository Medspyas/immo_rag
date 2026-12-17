"""Point d'entrée de la démo en ligne : l'API et l'interface sur un seul port.

En local, deux conteneurs se partagent le travail : nginx sert l'interface
et relaie /api vers l'API (docker-compose.yml). Un hébergeur comme Hugging
Face Spaces ne fait tourner qu'un conteneur qui écoute sur un seul port :
ce module joue alors le rôle de nginx.

- /api/...  → l'API (app.main), inchangée ;
- /assets/  → les fichiers compilés du front ;
- le reste  → index.html (application monopage : le routeur React affiche
  la bonne page, par exemple /documents).
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.main import _cycle_de_vie
from app.main import app as api


def creer_site(dossier_front: Path) -> FastAPI:
    racine = dossier_front.resolve()
    # Le cycle de vie de l'API (préchauffage des modèles) n'est pas lancé
    # pour une application montée : le site le reprend à son compte.
    site = FastAPI(lifespan=_cycle_de_vie, docs_url=None, redoc_url=None, openapi_url=None)
    site.mount("/api", api)
    site.mount("/assets", StaticFiles(directory=racine / "assets"), name="assets")

    @site.get("/{chemin:path}", include_in_schema=False)
    def page(chemin: str) -> FileResponse:
        fichier = (racine / chemin).resolve()
        # Fichier à la racine du front (favicon…) ; jamais hors du dossier.
        if chemin and fichier.is_file() and fichier.is_relative_to(racine):
            return FileResponse(fichier)
        return FileResponse(racine / "index.html")

    return site


def site_du_conteneur() -> FastAPI:
    """Fabrique lancée par uvicorn (`--factory`) : le dossier du front n'est
    lu qu'au démarrage du serveur, pas à l'import du module (tests)."""
    return creer_site(Path(os.environ.get("FRONT_DIR", "/app/front")))
