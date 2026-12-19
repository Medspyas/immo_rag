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
    _EUROS,
    OptionPrecision,
    Precision,
    ReponseGeneree,
    reserver_regime_particulier,
)

# Même plafond que la question posée (main.py) : un choix dont la question
# complète le dépasserait serait rejeté par l'API.
QUESTION_MAX_CARACTERES = 1000
MOTIF_PRECISION = "précision nécessaire"
MOTS_MAX_REPONSE_PRECISION = 12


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
    # Mots qui désignent chaque choix dans une réponse tapée au lieu d'un clic
    # (« une boulangerie », « fond de cmmerce ») ; même ordre que options.
    reconnait: tuple[re.Pattern, ...] = ()
    # Sujet de l'aiguillage : une question de suivi qui en parle encore garde
    # la précision du tour précédent (reporter_precision).
    sujet: re.Pattern | None = None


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
        # Murs : plus-values des particuliers (150 U…) et taxe sur les
        # plus-values immobilières élevées qui les frappe (1609 nonies G,
        # seul article des murs retrouvé pour « 180 000 € … 480 000 € »).
        re.compile(
            r"Plus-values de cession à titre onéreux de biens ou de droits"
            r"|Taxe sur les plus-values de cession d'immeubles",
            re.IGNORECASE,
        ),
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
        (
            # Le fonds : le mot lui-même (fautes courantes comprises) ou un
            # commerce, une activité exploitée. « local commercial » désigne
            # les murs : « commerc » n'y compte pas.
            re.compile(
                r"\bfonds?\b|(?<!local )(?<!locaux )\bco?m+er?c|\bclient[eè]le|\bactivit[ée]"
                r"|\bentreprise|\bexploit|\bboulang|\bboucher|\bboutique|\bmagasin|\b[ée]picerie"
                r"|\brestaurant|\bbar\b|\bcaf[ée]\b|\bpharmac|\bsalon\b|\bh[oô]tel|\bgarage",
                re.IGNORECASE,
            ),
            re.compile(
                r"\bmurs?\b|\blocal\b|\blocaux\b|\bb[aâ]timent|\bimmeuble|\bbien immobilier"
                r"|\bimmobilier\b|\bpropri[ée]taire des",
                re.IGNORECASE,
            ),
        ),
        re.compile(r"plus[- ]?values?|\bplu[- ]?values?", re.IGNORECASE),
    ),
)

# Réponse tapée qui ne dit rien du choix (« oui », « je ne sais pas ») : la
# précision est redemandée plutôt que la mémoire abandonnée.
_SANS_CHOIX = re.compile(
    r"^(?:\W|oui|non|ouais|ok|okay|d'accord|euh+|bah|ben|pardon|je|j'|ne|n'|sais|pas"
    r"|aucune|id[ée]e|peut|[êe]tre|les|deux|l'un|l'autre|ou|et|c'est|voil[aà])*$",
    re.IGNORECASE,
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


def articles_du_regime_choisi(
    question: str, resultats: list[_ResultatRecherche]
) -> list[_ResultatRecherche] | None:
    """Les articles retrouvés du régime que la question a choisi par une
    précision (« Précision : il s'agit de la vente du fonds de commerce… ») ;
    None si elle n'en porte pas, ou si aucun article de ce régime n'est là.

    Le régime choisi, les autres articles sont du bruit pour le rédacteur :
    test réel du 2026-12-18, 12 articles dont 248 E (privatisations), 41
    duovicies F, l'art. 7 de la loi Hoguet → 2 refus et 1 confusion
    plus-value / recettes sur 3 ; sur les 4 articles du régime, la règle de
    l'art. 238 quindecies est donnée."""
    for aiguillage in AIGUILLAGES:
        for rang, (_, fait) in enumerate(aiguillage.options):
            if f"Précision : {fait}." not in question:
                continue
            # 1er choix : le régime particulier (intitule) ; 2e : l'autre (commun).
            intitule = aiguillage.intitule if rang == 0 else aiguillage.commun
            regime = [r for r in resultats if _dans_regime(r, aiguillage, intitule)]
            return regime or None
    return None


def repondre_a_precision(texte: str, attente: Precision) -> str | Precision | None:
    """Ce que devient un message tapé alors qu'une précision est en attente
    (la « mémoire » de la conversation, renvoyée par le front) :
    - la question complète du choix qu'il désigne (comme un clic) ;
    - la précision elle-même, à redemander, s'il désigne les deux choix ou
      aucun sans rien dire d'autre (« oui », « je ne sais pas ») ;
    - None s'il ne désigne aucun choix : nouvelle question, mémoire fermée.

    Aucun appel LLM : la question réécrite par suivi.py perdait le sujet
    (« fond de cmmerce » devenu « régime fiscal de la cession », sans la
    plus-value ; test réel du 2026-12-18). Seuls les choix d'un aiguillage
    connu sont retenus : la mémoire vient du navigateur."""
    aiguillage = next((a for a in AIGUILLAGES if a.question == attente.question), None)
    if aiguillage is None:
        return None
    libelles = [libelle for libelle, _ in aiguillage.options]
    options = [
        o for o in attente.options
        if o.libelle in libelles and len(o.question) <= QUESTION_MAX_CARACTERES
    ]
    if len(options) != len(libelles):
        return None
    # Clic sur un bouton : la question du choix arrive telle quelle.
    for option in options:
        if texte.strip() == option.question.strip():
            return option.question
    # Une réponse à « fonds ou murs ? » tient en quelques mots ; un message
    # plus long est une autre question, même s'il dit « local » ou « activité ».
    if len(texte.split()) > MOTS_MAX_REPONSE_PRECISION:
        return None
    designes = [
        option for option in options
        if aiguillage.reconnait[libelles.index(option.libelle)].search(texte)
    ]
    if len(designes) == 1:
        return designes[0].question
    if designes or _SANS_CHOIX.match(texte.strip()):
        return attente
    return None


def garder_precision(question: str, reecrite: str) -> str:
    """La question réécrite en termes juridiques (langage_courant.py), suivie
    de la précision que portait la question (« Précision : il s'agit de la
    vente du fonds de commerce… ») si la réécriture l'a effacée.

    Test réel du 2026-12-19 : la réécriture du suivi « fais le calcul » perdait
    la précision ; le rédacteur repartait sur les deux régimes (taxe sur les
    plus-values immobilières, 1609 nonies G, appliquée à un fonds de commerce)
    et le secours sur le régime choisi (articles_du_regime_choisi), qui lit la
    précision dans la question, ne se déclenchait plus."""
    for aiguillage in AIGUILLAGES:
        for _, fait in aiguillage.options:
            marque = f"Précision : {fait}."
            if marque in question and marque not in reecrite:
                complete = f"{reecrite.rstrip()} {marque}"
                return complete if len(complete) <= QUESTION_MAX_CARACTERES else reecrite
    return reecrite


def reporter_precision(question: str, posee: str, precedentes: list[str]) -> str:
    """La question de suivi, réécrite, suivie de la précision choisie au tour
    précédent (« Précision : il s'agit de la vente du fonds de commerce… »).

    Test réel du 2026-12-19 : après la réponse sur le fonds de commerce,
    « donc concernant ce fond de commerce la fait le calcul ? » était réécrite
    en « plus-value immobilière », sans la précision : recherche et rédaction
    repartaient sur les deux régimes. La précision est reportée si la question
    réécrite ou le message parle encore du sujet de l'aiguillage (la
    plus-value) ou du choix fait (« ce fond de commerce »), et si le
    message tapé ne désigne pas l'autre choix (« et pour les murs ? ») ni un
    autre bien (« et pour un appartement ? ») ; elle
    est lue dans la dernière question précédente qui en porte une, avec les
    montants de cette question que la réécriture a omis. Aucun appel LLM."""
    for precedente in reversed(precedentes):
        for aiguillage in AIGUILLAGES:
            for rang, (_, fait) in enumerate(aiguillage.options):
                marque = f"Précision : {fait}."
                if marque not in precedente:
                    continue
                if marque in question:
                    return question
                # Même sujet : la plus-value, ou le choix fait (« ce fond de
                # commerce »), dans la réécriture ou dans le message tapé.
                choix = aiguillage.reconnait[rang] if aiguillage.reconnait else None
                textes = (question, posee)
                meme_sujet = aiguillage.sujet is None or any(
                    motif.search(texte)
                    for motif in (aiguillage.sujet, choix) if motif is not None
                    for texte in textes
                )
                if not meme_sujet:
                    return question
                # Autre choix désigné (« et pour les murs ? »), ou un autre
                # bien nommé (« et pour un appartement ? ») : nouvelle situation.
                autres = [
                    motif for i, motif in enumerate(aiguillage.reconnait) if i != rang
                ]
                meme_choix = aiguillage.reconnait[rang].search(posee)
                if any(motif.search(posee) for motif in autres) or (
                    aiguillage.tranche.search(posee) and not meme_choix
                ):
                    return question
                # Même situation : les montants donnés au tour précédent, que la
                # réécriture omet (« fais le calcul » sans 180 000 € ni 480 000 €).
                montants = [
                    m.group(0).strip() for m in _EUROS.finditer(precedente.split(marque)[0])
                    if re.sub(r"\s", "", m.group(0)) not in re.sub(r"\s", "", question)
                ]
                rappel = f" Montants de la situation : {', '.join(montants)}." if montants else ""
                complete = f"{question.rstrip()}{rappel} {marque}"
                return complete if len(complete) <= QUESTION_MAX_CARACTERES else question
    return question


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
