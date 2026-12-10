"""Demande de précision à choix fermés, à la place d'un refus.

Certaines questions ne donnent pas le fait qui décide du régime applicable :
« un commerce vendu 480 000 €, comment se passe la plus-value ? » ne dit pas
si c'est le fonds de commerce (plus-values professionnelles) ou les murs,
vendus par un particulier (plus-value immobilière). Le rédacteur refusait
alors (« information insuffisante ») ou choisissait un régime au hasard (c01,
test réel du 2026-12-09). Un professionnel poserait la question.

Ici, un refus devient une demande de précision quand deux conditions sont
réunies : les articles retrouvés couvrent les deux régimes de l'aiguillage
(la réponse dépend donc du fait manquant), et aucun mot
de la question ne tranche déjà. La question et ses choix sont écrits à
l'avance, par aiguillage : aucun appel LLM, rien d'inventé. Les travaux
publiés le recommandent : une question de précision tirée des documents
retrouvés (RAC, ECIR 2026), à choix fermés que des non-juristes savent
remplir (FactFiller, ACL 2026), posée seulement si la réponse en dépend.

Seul un refus est remplacé : une réponse vérifiée reste donnée, avec le
régime particulier présenté en hypothèse (generator.rappeler_regime_particulier).

Chaque choix porte la question complète à renvoyer : la question d'origine
suivie du fait retenu (« Précision : il s'agit du fonds de commerce… »), qui
nomme le régime et suit ensuite le chemin habituel, garde-fous compris.

Contenu du fichier :
- Aiguillage : deux régimes, les mots qui tranchent et les choix.
- AIGUILLAGES : la table.
- aiguillage_ouvert : l'aiguillage que la question laisse ouvert, ou None.
- demander_precision : le refus remplacé par la demande de précision.
- reserver_ou_demander : précision plutôt qu'une réponse sur un seul régime.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from app.rag.generator import (
    OptionPrecision,
    Precision,
    ReponseGeneree,
    reserver_regime_particulier,
)

# Même plafond que la question posée (main.py) : un choix dont la question
# complète le dépasserait serait rejeté par l'API.
QUESTION_MAX_CARACTERES = 1000
MOTIF_PRECISION = "précision nécessaire"


class _ResultatRecherche(Protocol):
    doc_id: str
    content: str
    metadata: dict


@dataclass(frozen=True)
class Aiguillage:
    """Un régime particulier dont l'application dépend d'un fait de la
    situation, et la question qui demande ce fait."""

    doc_id: str
    intitule: re.Pattern  # niveau d'intitulé des articles du régime particulier
    commun: re.Pattern  # niveau d'intitulé des articles de l'autre régime
    tranche: re.Pattern  # mots de la question qui donnent déjà le fait
    question: str
    options: tuple[tuple[str, str], ...]  # (libellé du bouton, fait ajouté)


# Pas d'aiguillage « vide ou meublé » : les articles des meublés remontent
# avec presque toute question de bail. Rejoué sur les 103 refus des traces
# (2026-12-09), il demandait la précision 26 fois sans objet, dont 4 questions
# hors corpus (bail commercial, assurance habitation, logement de fonction) ;
# la réponse sur le régime commun, meublé en hypothèse, couvre ce cas.
AIGUILLAGES = (
    # Plus-values : fonds de commerce (art. 151 sexies à 151 septies B,
    # 238 quindecies) ou murs vendus par un particulier (art. 150 U à 150 VH).
    Aiguillage(
        "code_impot",
        re.compile(
            r"Plus-values réalisées dans le cadre d'une activité"
            r"|Exonération des plus-values réalisées lors de la cession d'une entreprise",
            re.IGNORECASE,
        ),
        re.compile(r"Plus-values de cession à titre onéreux de biens ou de droits", re.IGNORECASE),
        re.compile(
            r"fonds de commerce|\bentreprise|\bactivité (?:professionnelle|commerciale|artisanale"
            r"|industrielle|libérale|agricole)|\bexploitant|\bexploitation\b|\bartisan|\bagricult"
            r"|\bprofession libérale|\bbranche (?:complète )?d'activité|\bclientèle|\bBIC\b"
            r"|bénéfices industriels|\bsociété|\bSCI\b|\bprofessionnel|\bmurs\b|local commercial"
            r"|\bparticulier|\bimmeuble|\bappartement|\bmaison\b|\blogement|\bterrain",
            re.IGNORECASE,
        ),
        "La réponse dépend de ce qui est vendu. S'agit-il du fonds de commerce ou des murs ?",
        (
            ("Le fonds de commerce",
             "il s'agit de la vente du fonds de commerce, dans le cadre d'une activité professionnelle"),
            ("Les murs du local",
             "il s'agit de la vente des murs du local, détenus par un particulier"),
        ),
    ),
)


def _dans_regime(r: _ResultatRecherche, aiguillage: Aiguillage, intitule: re.Pattern) -> bool:
    return r.doc_id == aiguillage.doc_id and any(
        intitule.search(niveau.strip()) for niveau in (r.metadata.get("section") or "").split(" > ")
    )


def aiguillage_ouvert(questions: list[str], resultats: list[_ResultatRecherche]) -> Aiguillage | None:
    """Premier aiguillage dont les articles retrouvés couvrent ses deux
    régimes, sans qu'aucune des formulations de la question (posée,
    réécrite) ne tranche ; None sinon."""
    for aiguillage in AIGUILLAGES:
        if any(aiguillage.tranche.search(q) for q in questions if q):
            continue
        if any(_dans_regime(r, aiguillage, aiguillage.intitule) for r in resultats) and any(
            _dans_regime(r, aiguillage, aiguillage.commun) for r in resultats
        ):
            return aiguillage
    return None


def demander_precision(
    question: str,
    reponse: ReponseGeneree,
    resultats: list[_ResultatRecherche],
    question_cherchee: str | None = None,
) -> ReponseGeneree:
    """Le refus remplacé par une demande de précision si un aiguillage reste
    ouvert ; la réponse inchangée sinon (réponse donnée, refus sans article,
    aiguillage tranché par la question).

    question : la question autonome (après suivi.py), reprise dans chaque
    choix ; question_cherchee : sa réécriture en termes juridiques, dont les
    mots peuvent aussi trancher."""
    if not reponse.refus or reponse.precision is not None or not resultats:
        return reponse
    aiguillage = aiguillage_ouvert([question, question_cherchee or ""], resultats)
    if aiguillage is None:
        return reponse
    options = [
        OptionPrecision(libelle=libelle, question=f"{question.rstrip()} Précision : {fait}.")
        for libelle, fait in aiguillage.options
    ]
    if any(len(o.question) > QUESTION_MAX_CARACTERES for o in options):
        return reponse
    return reponse.model_copy(
        update={
            "motif": MOTIF_PRECISION,
            "precision": Precision(question=aiguillage.question, options=options),
        }
    )


def reserver_ou_demander(
    question: str, reponse: ReponseGeneree, resultats: list[_ResultatRecherche]
) -> ReponseGeneree:
    """Réponse sur un régime particulier non nommé dont la rédaction sur
    l'autre régime a échoué : précision demandée si un aiguillage est ouvert,
    sinon réponse présentée comme valant pour ce seul régime
    (generator.reserver_regime_particulier).

    c01 en réel (2026-12-09) : « Si la plus-value relève du 1 quater… : [règle
    de l'art. 151 sexies]. Dans un autre cas, les articles trouvés ne
    permettent pas de répondre. » Une moitié de réponse, sur un régime que
    l'utilisateur n'a peut-être pas : la question fermée vaut mieux."""
    if not reponse.refus and aiguillage_ouvert([question], resultats) is not None:
        refus = ReponseGeneree(refus=True, motif="régime à préciser")
        return demander_precision(question, refus, resultats)
    return reserver_regime_particulier(reponse, resultats)
