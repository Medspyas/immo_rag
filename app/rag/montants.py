"""Montants abrégés de la question écrits en entier (« 180k » → « 180 000 € »).

Les questions tapées vite abrègent les montants : « j'achète un commerce à 180k
et le revends à 480k ». Le rédacteur refusait alors faute de données (test réel
du 2026-12-18), alors que la même question aux montants écrits en entier
recevait une réponse juste (art. 238 quindecies, seuil de 500 000 €). Les
textes et les contrôles des montants (generator._montant_inconnu) écrivent les
sommes en entier : la question est mise dans la même forme, sans appel LLM.

Seuls « k » / « k€ » (milliers) et « M » / « M€ » (millions) collés ou séparés
d'une espace d'un nombre sont convertis ; « 10 kWh » ou « 5 km » ne le sont pas
(la lettre suivante empêche la conversion).
"""
from __future__ import annotations

import re

_ABREGE = re.compile(
    r"(?<![\w,.])(\d+(?:[.,]\d+)?)\s?(k|K|M)(?:\s?€|\s?euros?)?(?![\wÀ-ÿ])"
)
_MULTIPLICATEUR = {"k": 1_000, "K": 1_000, "M": 1_000_000}


def _ecrire(valeur: float) -> str:
    # Séparateur de milliers français (espace), comme dans les textes.
    return f"{round(valeur):,}".replace(",", " ") + " €"


def normaliser_montants(question: str) -> str:
    """La question, ses montants abrégés écrits en entier ; inchangée sinon."""

    def remplacer(m: re.Match) -> str:
        nombre = float(m.group(1).replace(",", "."))
        return _ecrire(nombre * _MULTIPLICATEUR[m.group(2)])

    return _ABREGE.sub(remplacer, question)
