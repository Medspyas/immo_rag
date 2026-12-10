"""Questions en langage courant : réécriture en termes juridiques, en dernier recours.

Un utilisateur écrit comme il parle : « mon proprio peut me virer ? », avec des
fautes de frappe. Le reclasseur, entraîné à rapprocher une question d'un texte
de loi, note alors très bas les bons articles (0,03 pour « virer un locataire
qui héberge son fils », 2026-11-16) et le garde-fou étage 1 refuse, alors que
la même question posée avec les mots de la loi (« le bailleur peut-il résilier
le bail… ») retrouve les articles à 0,97.

La question est donc réécrite en termes juridiques par un modèle de langage,
quand l'étage 1 refuse OU quand le meilleur score du reclasseur reste faible
(seuil_reformulation_langage_courant, 0,7) : une question familière passe
souvent l'étage 1 avec un mauvais article (« jai trop payé de charges… » :
0,28, article 7-1 absent ; réécrite : 0,87, 7-1 en tête). La recherche dont le
premier score est le plus haut est gardée (pipeline.rechercher). Une question
déjà bien posée est rarement sous le seuil, et qwen la recopie alors sans
changement (golden et jeu figé inchangés, 2026-11-17).

La question réécrite repasse le même seuil : la réécriture rend la question
lisible pour la recherche, elle ne baisse pas l'exigence. Elle est affichée à
l'utilisateur (« Question comprise : … ») pour qu'il vérifie ce qui a été
compris. En cas d'échec (réponse illisible, quota épuisé), la question
d'origine est gardée et le refus aussi.

Contenu du fichier :
- CONSIGNE_LANGAGE_COURANT : la consigne de réécriture.
- reformuler_en_termes_juridiques : la question réécrite, ou None.
"""
from __future__ import annotations

import json
import logging
from typing import Protocol

from app.rag.appels import generer_court

logger = logging.getLogger(__name__)

# Même plafond que la question posée (main.py) : au-delà, ce n'est plus une question.
QUESTION_MAX_CARACTERES = 1000

CONSIGNE_LANGAGE_COURANT = """Tu prépares une recherche dans des textes de loi \
français (immobilier, baux d'habitation, copropriété, fiscalité immobilière, \
agents immobiliers).

La question d'un utilisateur est écrite en langage courant, parfois avec des \
fautes. Réécris-la en une seule question claire, avec les termes juridiques \
qu'emploieraient les textes de loi :
- corrige l'orthographe et la grammaire, et rétablis les apostrophes \
manquantes (« lIFI » → « l'IFI », « lAG » → « l'AG ») ;
- à l'oral, le « ne » de la négation tombe : « il paye plus son loyer » \
veut dire « il ne paie plus son loyer », « jai pas payé » veut dire « je n'ai \
pas payé » ; garde le sens négatif ;
- « je » devient le rôle de l'utilisateur, déduit de la question : « je loue \
un appart » désigne le bailleur s'il parle de revenus fonciers, de loyers \
perçus ou de son locataire, le locataire s'il parle de son propriétaire ; \
si le rôle reste incertain, tourne la question avec « peut-on » ; n'écris \
jamais « l'utilisateur » ;
- remplace les mots familiers par le terme juridique : « proprio » ou \
« propriétaire » qui loue → « bailleur » ; « virer », « mettre dehors » → \
« donner congé » ou « résilier le bail » ; « appart » → « logement » ; \
« proprio de l'appart en copro » → « copropriétaire » ; « maison de \
vacances » → « résidence secondaire » ; la « caution » versée par le \
locataire à l'entrée et rendue à son départ → « dépôt de garantie » (la \
personne qui se porte garante reste « la caution ») ;
- garde TOUS les faits de l'utilisateur (personnes, liens de parenté, qui \
habite où, qui paie, montants, durées), avec ses propres mots quand il n'y a \
pas de terme juridique certain ; n'en ajoute aucun, n'en retire aucun qui \
compte pour la réponse ;
- ne requalifie pas une situation : si tu ne sais pas si c'est une \
sous-location, un hébergement ou une cession, décris les faits au lieu de \
choisir ;
- ne requalifie pas non plus un bien ni un montant : un prix de vente reste \
un prix de vente (ce n'est pas une plus-value) ; un « commerce » peut être le \
fonds de commerce ou les murs du local, garde « commerce » si la question ne \
dit pas lequel ;
- supprime les détails sans portée juridique (sentiments, politesse) ;
- n'ajoute jamais de numéro d'article ni de nom de loi ou de code.

Avant d'écrire la question, relève les faits un par un : pour chaque \
personne, son rôle (bailleur, locataire, occupant…) et ce qu'elle fait ou ne \
fait pas. Une précision entre parenthèses dit de qui parle la phrase. Puis \
écris la question en reprenant chacun de ces faits, sans en inverser aucun.

Ne réponds pas à la question. Écris en français.

Exemple : « mon proprio peut me virer si jai pas payer 2 mois » donne les faits \
« le bailleur veut faire partir le locataire », « le locataire n'a pas payé \
deux mois de loyer » et la question « Le bailleur peut-il résilier le bail \
lorsque le locataire n'a pas payé deux mois de loyer ? »

Réponds UNIQUEMENT par ce JSON : {"faits": ["<fait 1>", "<fait 2>"], \
"question": "<la question réécrite>"}"""


class _LLM(Protocol):
    def generer(self, consigne: str, question: str) -> str: ...


def reformuler_en_termes_juridiques(question: str, llm: _LLM) -> str | None:
    """La question réécrite en termes juridiques ; None si la réécriture échoue
    ou ne change rien (la recherche n'a alors pas à être refaite)."""
    try:
        # Réponse courte (faits + question, 677 caractères au plus en cache).
        brut = generer_court(llm, CONSIGNE_LANGAGE_COURANT, question)
        reecrite = json.loads(brut).get("question", "")
    except Exception:  # repli : le refus de l'étage 1 est gardé
        logger.warning("Réécriture en termes juridiques impossible", exc_info=True)
        return None
    if not isinstance(reecrite, str):
        return None
    reecrite = reecrite.strip()
    if not reecrite or len(reecrite) > QUESTION_MAX_CARACTERES or reecrite == question.strip():
        return None
    return reecrite
