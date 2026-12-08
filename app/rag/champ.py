"""Champ d'application des textes, joint aux articles quand la question le met en jeu.

Une réponse peut être fidèle à l'article cité et pourtant fausse pour la
situation : l'article ne s'applique pas à ce logement. L'étude de Stanford
(2024) classe ce défaut parmi les hallucinations (« misgrounded » : du droit
exact qui ne vaut pas pour le cas) ; les garde-fous de fidélité ne le voient
pas, puisque le texte soutient bien la phrase.

Cas réel (2026-11-17) : un locataire loue pour y loger son fils, ce n'est pas
sa résidence principale ; la réponse appliquait l'article 14-1 (logement
abandonné). Or le titre Ier de la loi de 1989 ne vaut que pour la résidence
principale du preneur (article 2), et cet article n'était jamais retrouvé : il
ne ressemble pas à la question.

Le lien entre un article et son champ d'application est donc STRUCTUREL, pas
cherché : chaque titre est rattaché à l'article qui fixe son champ (CHAMPS).
Quand la question parle d'un critère de ce champ (résidence secondaire,
logement occupé par un proche, logement de fonction…), l'article de champ est
placé en tête des articles envoyés, avec une consigne : vérifier d'abord que la
situation y entre. Aucun appel LLM ni recherche en plus.

Contenu du fichier :
- CHAMPS : titre d'un texte → article de son champ d'application.
- CRITERES : mots de la question qui touchent un critère de champ.
- ajouter_champs : les résultats, l'article de champ en tête si besoin.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Protocol

from pydantic import BaseModel

from app.rag.appels import generer_court, generer_court_sans_relais
from app.rag.renvois import famille_document

logger = logging.getLogger(__name__)

# (doc_id, début de l'intitulé de section, mots de la question, article
# fixant le champ), dans l'ordre d'essai. Les intitulés viennent de Légifrance
# (metadata « section »). Loi de 1989 : un seul article joint, choisi d'après
# le régime que nomme la question (joindre 2, 25-3 et 25-12 ensemble ajoutait
# jusqu'à trois articles hors sujet, s01). L'article 2 seul ne suffit pas pour
# un meublé : il dit que les meublés sont « régis par le titre Ier bis », et
# le rédacteur en concluait que les règles des meublés valaient pour un
# travailleur saisonnier (v144, refusée 3 fois sur 3 avec l'art. 2, fondée
# 2 fois sur 2 sans) ; l'article 25-3 l'exclut expressément.
CHAMPS: list[tuple[str, str, re.Pattern | None, str]] = [
    ("loi_06_07_1989", "Titre Ier", re.compile(r"bail\s+mobilit", re.IGNORECASE), "25-12"),
    ("loi_06_07_1989", "Titre Ier", re.compile(r"meubl", re.IGNORECASE), "25-3"),
    ("loi_06_07_1989", "Titre Ier", None, "2"),
]

# Critères de l'article 2 (résidence principale, occupant, exclusions) dans les
# mots d'un utilisateur, fautes et apostrophes absentes comprises.
CRITERES = re.compile(
    r"r[ée]sidence\s+(?:secondaire|principale)"
    r"|(?:maison|appart\w*|logement|studio)\s+de\s+vacances"
    r"|\bn[’']?\s?y\s+(?:vit|vis|habite|loge|dort)\b"
    r"|\bne\s+(?:vit|vis|habite|loge)\s+pas\b|\bn[’']?\s?habite\s+pas\b|\b(?:vit|vis)\s+pas\b"
    r"|\b(?:lou\w*|pris|prend\w*)\b[^.?!]{0,40}\bpour\s+(?:"
    r"(?:mon|ma|mes|son|sa|ses|leur|leurs|notre|nos)\s+(?:fils|fille|enfants?|parents?"
    r"|m[èe]re|p[èe]re|fr[èe]re|s[œo]eur|proches?|copain|copine|famille)"
    r"|elle|lui|eux|un\s+proche)\b"
    r"|logement\s+de\s+fonction|saisonnier|logements?[- ]foyers?"
    r"|\b(?:huit|8)\s+mois\s+par\s+an",
    re.IGNORECASE,
)

# Ligne ajoutée à l'en-tête de l'article de champ pour le rédacteur
# (generator._contexte, metadata « champ_du_texte »).
CONSIGNE_CHAMP = (
    "Rôle : cet article fixe le champ d'application du titre. Vérifie d'abord "
    "si la situation de la question y entre. Si elle n'y entre pas, ou si les "
    "faits ne permettent pas de le savoir, réponds sur ce seul point (la "
    "condition de cet article, citée, et ce que les faits en disent), sans "
    "appliquer à la situation d'autres articles, de ce titre ou d'un autre texte."
)


# Glose ajoutée à la consigne d'un article de champ : qui est désigné par ses
# termes. s11 (2026-11-23) : « le studio que je loue pour ma fille » ; 2
# rédactions sur 3 appliquaient la « résidence principale du preneur » à la
# fille, alors que le preneur est le parent qui a signé le bail.
GLOSES_CHAMP: dict[str, str] = {
    "2": (
        "Le preneur est la personne qui a signé le bail (le locataire). Un proche "
        "qui occupe le logement sans le preneur ne remplit la condition que s'il "
        "est son conjoint ou une personne à sa charge ; si la question ne dit pas "
        "s'il est à charge, dis que tout en dépend."
    ),
}


def consigne_champ(numero: str) -> str:
    """Consigne de l'en-tête d'un article de champ, avec sa glose éventuelle."""
    glose = GLOSES_CHAMP.get(str(numero))
    return f"{CONSIGNE_CHAMP} {glose}" if glose else CONSIGNE_CHAMP


class _Index(Protocol):
    def article(self, famille: str, numero: str): ...


def _article_de_champ(doc_id: str, section: str | None, question: str) -> str | None:
    if not section:
        return None
    for doc, debut, mots, numero in CHAMPS:
        if doc_id == doc and section.startswith(debut) and (mots is None or mots.search(question)):
            return numero
    return None


def ajouter_champs(question: str, resultats: list, index: _Index | None) -> list:
    """Les résultats, précédés des articles de champ des titres qu'ils
    touchent, si la question parle d'un critère de champ. Un article de champ
    déjà présent est déplacé en tête et marqué."""
    if not resultats or index is None or not CRITERES.search(question):
        return resultats
    a_ajouter: list[tuple[str, str]] = []
    for r in resultats:
        numero = _article_de_champ(r.doc_id, r.metadata.get("section"), question)
        if numero and (r.doc_id, numero) not in a_ajouter:
            a_ajouter.append((r.doc_id, numero))
    if not a_ajouter:
        return resultats
    from app.rag.retriever import RetrievalResult

    tete, reste = [], list(resultats)
    # Article ajouté sans note propre : il reçoit la meilleure note des
    # résultats, pour ne changer ni l'étage 1 ni l'ordre des autres.
    meilleure = max((getattr(r, "score_rerank", None) or 0.0) for r in resultats)
    for doc_id, numero in a_ajouter:
        present = next(
            (r for r in reste if r.doc_id == doc_id and str(r.metadata.get("article")) == numero),
            None,
        )
        if present is not None:
            reste.remove(present)
            source, score = present, getattr(present, "score_rerank", None)
        else:
            source = index.article(famille_document(doc_id), numero)
            if source is None:
                continue
            score = meilleure
        tete.append(
            RetrievalResult(
                id=source.id,
                doc_id=source.doc_id,
                content=source.content,
                metadata={**source.metadata, "champ_du_texte": True},
                score_rrf=0.0,
                score_rerank=score,
            )
        )
    return tete + reste


# Note de champ jointe à la réponse, sans appel LLM (2026-11-23). La consigne
# seule ne suffisait pas : sur s01, le rédacteur (gpt-oss-20b) refusait 2 fois
# sur 3 (« aucun article applicable ») ; poussé à ne pas refuser, il concluait
# trop large (« les dispositions relatives à la résiliation ne sont pas
# applicables ») ou tranchait sans la personne à charge (s11), et nommait le
# « code de la construction » que l'article 2 mentionne. Les phrases de
# l'article sont recopiées telles quelles : elles ne peuvent rien inventer.
#
# Article de champ → (critère de la question, débuts des phrases à citer),
# dans l'ordre d'essai ; le dernier critère (CRITERES) couvre tous les autres
# cas : résidence principale du preneur.
_FONCTION = re.compile(r"logement\s+de\s+fonction|saisonnier", re.IGNORECASE)
_FOYER = re.compile(r"logements?[- ]foyers?", re.IGNORECASE)
_PHRASES_PAR_CRITERE: dict[str, list[tuple[re.Pattern, tuple[str, ...]]]] = {
    "2": [
        (_FONCTION, ("Toutefois, ce titre ne s'applique pas", "3° Aux logements attribués")),
        (_FOYER, ("Toutefois, ce titre ne s'applique pas", "1° Aux logements-foyers")),
        (CRITERES, ("Le présent titre s'applique", "La résidence principale est entendue")),
    ],
    "25-3": [
        (_FONCTION, ("Le présent titre ne s'applique ni aux logements attribués",)),
        (_FOYER, ("Le présent titre ne s'applique ni aux logements-foyers",)),
        (CRITERES, ("Les dispositions du présent titre sont d'ordre public",)),
    ],
    "25-12": [
        (_FOYER, ("Le présent titre ne s'applique ni aux logements-foyers",)),
        (CRITERES, ("Le bail mobilité est un contrat",)),
    ],
}

# Nom court d'une loi (« Loi n° 89-462 du 6 juillet 1989 tendant à… »).
_NOM_LOI = re.compile(r"^(Loi n°\s*[\d-]+ du \d+\w* \w+ \d{4})")


def _phrases(contenu: str) -> list[str]:
    """Phrases et éléments de liste d'un article, dans l'ordre."""
    phrases: list[str] = []
    for ligne in contenu.split("\n"):
        phrases += [p.strip() for p in re.split(r"(?<=\.)\s+(?=[A-Z])", ligne) if p.strip()]
    return phrases


def _phrases_de_champ(question: str, article) -> list[str]:
    """Phrases de l'article de champ qui répondent au critère de la question."""
    for critere, debuts in _PHRASES_PAR_CRITERE.get(str(article.metadata.get("article")), []):
        if critere.search(question):
            phrases = _phrases(article.content)
            return [next(p for p in phrases if p.startswith(d)) for d in debuts
                    if any(p.startswith(d) for p in phrases)]
    return []


def _simple(texte: str) -> str:
    return re.sub(r"\W+", "", texte.lower())


def note_de_champ(question: str, reponse, resultats: list):
    """Réponse complétée de la condition de champ, quand la question la met en
    jeu (article de champ envoyé, cf. ajouter_champs).

    - Refus : il reste un refus (une question précise hors corpus, vh02, ne
      doit pas recevoir une condition de champ pour réponse), avec la
      condition dans le texte de la réponse, affichée comme note.
    - Réponse qui cite un autre article du même texte sans l'article de
      champ : la condition est placée en tête (la règle citée n'est peut-être
      pas applicable à la situation).
    - Réponse qui cite déjà l'article de champ : les phrases de condition
      qu'elle ne reprend pas sont ajoutées en précision (s11 : la personne à
      charge, qui peut changer la conclusion).
    - Réponse sans article de ce texte (y035, Hoguet) : inchangée.
    """
    from app.rag.generator import Citation

    article = next((r for r in resultats if r.metadata.get("champ_du_texte")), None)
    if article is None:
        return reponse
    numero = str(article.metadata.get("article"))
    cites = {(c.doc_id, str(c.article)) for c in reponse.citations}
    champ_cite = (article.doc_id, numero) in cites
    if not reponse.refus and not champ_cite and not any(d == article.doc_id for d, _ in cites):
        return reponse
    deja = _simple(reponse.reponse) + "".join(_simple(c.passage) for c in reponse.citations)
    phrases = [p for p in _phrases_de_champ(question, article) if _simple(p) not in deja]
    if not phrases:
        return reponse
    titre = article.metadata.get("titre") or article.doc_id
    nom = (m.group(1) if (m := _NOM_LOI.match(titre)) else titre)
    cite = " ".join(f"« {p} »" for p in phrases)
    note = f"Champ d'application ({nom}, article {numero}) : {cite}"
    citations = list(reponse.citations) + [
        Citation(doc_id=article.doc_id, article=numero, passage=p) for p in phrases
    ]
    if reponse.refus:
        texte = note
    elif champ_cite:
        texte = f"{reponse.reponse}\n\nPrécision — {note}"
    else:
        texte = (
            f"{note}\n\nLes règles ci-dessous ne valent que si la situation entre dans "
            f"ce champ.\n\n{reponse.reponse}"
        )
    return reponse.model_copy(update={"reponse": texte, "citations": citations})


# --- Qualification de la situation et réponse par branches (2026-11-24) ----
#
# La consigne d'en-tête (CONSIGNE_CHAMP) demandait au rédacteur de qualifier la
# situation ET de répondre dans le même appel. Il tranchait mal dans les deux
# sens : s01 « Oui, résiliation (art. 1729 C. civ.) » (trompeuse), s12 refusée
# alors que l'article 1736 du Code civil, retrouvé, donne la réponse (la
# consigne interdisait « un autre texte »).
#
# Les étapes sont donc séparées :
# 1. qualifier_situation : un appel court relève, pour la condition de
#    résidence principale, si le locataire y vit et qui d'autre l'occupe ;
#    chaque fait doit être appuyé par des mots recopiés de la question
#    (vérifiés), sinon il vaut « inconnu » ;
# 2. decision_de_champ : la règle de l'article 2, appliquée sans LLM ;
# 3. la réponse est rédigée sur les seuls textes applicables (hors champ :
#    sans les titres Ier et Ier bis de la loi de 1989), ou en deux branches
#    « si / sinon » quand les faits ne permettent pas de trancher. Chaque
#    branche passe les garde-fous habituels ; le texte qui les relie est fixe.

# Articles de champ dont la condition est la résidence principale du preneur.
CHAMPS_RESIDENCE_PRINCIPALE = {("loi_06_07_1989", "2"), ("loi_06_07_1989", "25-3")}

CONSIGNE_QUALIFICATION = """Tu lis la question d'un utilisateur sur la \
location d'un logement. Ne réponds pas à la question : relève seulement les \
faits suivants.

- role_utilisateur : « locataire » si l'utilisateur a pris le logement en location (« je loue un studio », « mon proprio »), « bailleur » s'il le donne en location (« je loue ma maison à des étudiants », « mon locataire »), sinon « autre ».
- locataire : la personne qui a signé le bail comme locataire, avec les mots \
de la question (« je » / « moi » si c'est l'utilisateur : « le studio que je \
loue pour ma fille » → l'utilisateur est le locataire, sa fille est \
l'occupant). Lis le sujet de chaque phrase : « ma fille vit seule » parle de \
la fille, pas du locataire.
- preneur_y_vit : ce locataire habite-t-il lui-même ce logement à titre \
principal ? « non » si la question dit qu'elle n'y vit \
pas, que c'est sa résidence secondaire, une maison de vacances ; « oui » si \
elle dit y vivre ou que c'est sa résidence principale ; sinon « inconnu ».
- occupant : la personne, autre que le locataire, qui vit dans le logement \
(« son fils », « ma fille »…) ; vide s'il n'y en a pas.
- occupant_conjoint_ou_a_charge : cet occupant est-il le conjoint du \
locataire ou une personne à sa charge ? « oui » ou « non » seulement si la \
question le dit expressément ; sinon « inconnu ».

Pour chaque réponse autre que « inconnu » ou vide, recopie MOT POUR MOT les \
mots de la question qui l'établissent (preuve_preneur, preuve_occupant, \
preuve_charge) : pour preuve_preneur, les mots qui disent où vit le locataire \
(« je n'y vis pas », « ma résidence secondaire »), pas ceux qui le nomment.

Réponds UNIQUEMENT par ce JSON : {"role_utilisateur": "locataire|bailleur|autre", "locataire": "", "preneur_y_vit": "oui|non|inconnu", \
"preuve_preneur": "", "occupant": "", "preuve_occupant": "", \
"occupant_conjoint_ou_a_charge": "oui|non|inconnu", "preuve_charge": ""}"""


class Qualification(BaseModel):
    """Faits de la question pour la condition de résidence principale ; une
    valeur dont la preuve ne se retrouve pas dans la question vaut inconnu."""

    role_utilisateur: str = "autre"
    locataire: str = ""
    preneur_y_vit: str = "inconnu"
    preuve_preneur: str = ""
    occupant: str = ""
    preuve_occupant: str = ""
    occupant_conjoint_ou_a_charge: str = "inconnu"
    preuve_charge: str = ""


# Seuls « à charge » et le conjoint comptent pour l'article 2 : « son fils
# paye le loyer » n'établit ni l'un ni l'autre (s01, compté « à charge » une
# fois sur deux par qwen, 2026-11-24).
_LIEN_DE_CHAMP = re.compile(
    r"charge|conjoint|[ée]pou[xs]e?|mari\b|ma femme|sa femme|pacs|concubin", re.IGNORECASE
)
_JE = re.compile(r"^\s*(?:je|moi|l'utilisateur|utilisateur)\b", re.IGNORECASE)
# « n'y vit pas » écarte la loi de 1989 : la preuve doit le dire (négation,
# résidence secondaire). v009 (« Mon locataire occupe son appartement
# seulement six mois par an pour des raisons professionnelles », preuve
# « Mon locataire ») était classée hors champ, alors que l'article 2 excepte
# justement l'obligation professionnelle.
_NE_Y_VIT_PAS = re.compile(
    r"\bn[e'’]|\bpas\b|\bplus\b|\bjamais\b|secondaire|vacances", re.IGNORECASE
)


def _dans_question(preuve: str, question: str) -> bool:
    preuve = _simple(preuve)
    return len(preuve) >= 3 and preuve in _simple(question)


def qualifier_situation(question: str, llm) -> Qualification | None:
    """Faits de la question pour la condition de résidence principale ; None
    si la réponse du modèle est illisible (le chemin habituel est alors suivi)."""
    try:
        brut = json.loads(generer_court_sans_relais(llm, CONSIGNE_QUALIFICATION, question))
        q = Qualification(**{k: str(v or "") for k, v in brut.items() if k in Qualification.model_fields})
    except Exception:  # repli : la note de champ seule, comme avant
        logger.warning("Qualification de la situation impossible", exc_info=True)
        return None
    # Un fait sans preuve recopiée de la question n'est pas retenu.
    if q.preneur_y_vit != "inconnu" and not _dans_question(q.preuve_preneur, question):
        q.preneur_y_vit = "inconnu"
    if q.preneur_y_vit == "non" and not _NE_Y_VIT_PAS.search(q.preuve_preneur):
        q.preneur_y_vit = "inconnu"
    if q.occupant and not _dans_question(q.preuve_occupant, question):
        q.occupant = ""
    if q.occupant_conjoint_ou_a_charge != "inconnu" and not (
        _dans_question(q.preuve_charge, question) and _LIEN_DE_CHAMP.search(q.preuve_charge)
    ):
        q.occupant_conjoint_ou_a_charge = "inconnu"
    # Rôles contradictoires (« je loue ma résidence secondaire à des
    # étudiants » : l'utilisateur est le bailleur, mais était pris pour le
    # locataire) : rien n'est retenu.
    if q.role_utilisateur == "bailleur" and _JE.search(q.locataire):
        q.preneur_y_vit = "inconnu"
    return q


def decision_de_champ(q: Qualification) -> str | None:
    """« hors » (la condition n'est pas remplie), « incertain » (elle dépend
    d'un fait que la question ne donne pas), ou None (remplie ou inconnue :
    chemin habituel). Article 2 : résidence principale = logement occupé par
    le preneur, son conjoint ou une personne à sa charge."""
    if q.preneur_y_vit != "non":
        return None
    if not q.occupant:
        return "hors"
    return {"oui": None, "non": "hors"}.get(q.occupant_conjoint_ou_a_charge, "incertain")


def article_de_champ(resultats: list):
    """L'article de champ joint par ajouter_champs, s'il porte sur la
    résidence principale du preneur ; sinon None."""
    article = next((r for r in resultats if r.metadata.get("champ_du_texte")), None)
    if article is None:
        return None
    if (article.doc_id, str(article.metadata.get("article"))) not in CHAMPS_RESIDENCE_PRINCIPALE:
        return None
    return article


# Occupant et lieu de vie du locataire : déjà pris en compte pour fixer le
# cadre. Sans cette phrase, qwen refusait s11 dans les deux branches faute
# d'article « sur la présence de la fille » (2026-11-24).
_FAITS_PRIS_EN_COMPTE = (
    " Qui occupe le logement a servi à fixer ce cadre : ne cherche pas de "
    "disposition sur la présence de cette personne, réponds à la question "
    "posée avec les règles du bail que donnent les articles. Si une règle ne "
    "tranche pas un détail de la situation, donne-la telle qu'elle est écrite "
    "(avec ses conditions) au lieu de refuser, et n'écris aucune phrase sur "
    "les articles eux-mêmes (« les articles ne précisent pas… »)."
    # Branche rédigée par qwen, plafonné à 1 000 jetons de sortie : sur s01
    # (2026-12-08), la branche « si » recopiait tout l'article 15 (6 sections,
    # 1 000 jetons pile, au bord de la troncature) et omettait que le congé
    # ne vaut qu'à l'échéance du bail.
    " Cette réponse n'est qu'une partie d'une réponse plus large : sois bref "
    "(dix phrases au plus). Donne la réponse directe, puis seulement les "
    "conditions essentielles (à quel moment, pour quel motif, sous quelle "
    "forme), sans recopier le reste des articles. Chaque citation recopie "
    "seulement la portion de phrase qui fonde l'affirmation, pas la phrase "
    "entière quand elle est longue."
)
CADRE_DANS = (
    "Cadre de la réponse : le logement est supposé être la résidence principale "
    "du locataire au sens de la loi du 6 juillet 1989 (occupé par lui, son "
    "conjoint ou une personne à sa charge). Ce point est traité à part : ne le "
    "discute pas, réponds en appliquant les articles fournis. L'occupant est "
    "donc traité comme une personne à la charge du locataire, ce qui correspond "
    "à la définition de la résidence principale : dis ce que les articles "
    "permettent au bailleur (congé, résiliation) et à quelles conditions."
    + _FAITS_PRIS_EN_COMPTE
)
CADRE_HORS = (
    "Cadre de la réponse : ce logement n'est pas la résidence principale du "
    "locataire au sens de la loi du 6 juillet 1989, dont les titres Ier et Ier "
    "bis ne s'appliquent donc pas. Ce point est traité à part : ne le discute "
    "pas, réponds avec les articles fournis, qui sont ceux des autres textes."
    + _FAITS_PRIS_EN_COMPTE
)

# Sections de la loi de 1989 dont le champ est la résidence principale :
# titre Ier (location nue) et titre Ier bis (meublés), pas le titre Ier ter.
_TITRES_RESIDENCE_PRINCIPALE = re.compile(r"^Titre Ier(?: bis)?(?! ter)\b")


def hors_du_champ(doc_id: str, metadata: dict) -> bool:
    """L'article relève-t-il d'un titre de la loi de 1989 réservé à la
    résidence principale du preneur ? (écarté de la branche « hors »)"""
    return doc_id == "loi_06_07_1989" and bool(
        _TITRES_RESIDENCE_PRINCIPALE.match(metadata.get("section") or "")
    )


# Fin du bail hors de la loi de 1989 : règles du Code civil, connues d'avance
# (s01, s11, s12 : départ demandé par le bailleur). La recherche ne les
# retrouvait qu'une fois sur deux (1737 « cesse de plein droit à l'expiration
# du terme ») ; l'article 1761 (pas de résolution en cours de bail pour
# occuper soi-même), toujours retrouvé, était alors appliqué à la fin du bail.
_FIN_DU_BAIL = re.compile(
    r"virer|mettre\s+dehors|expuls|partir|parte\b|quitter|cong[ée]|r[ée]cup[ée]rer|reprendre"
    r"|fin\s+d[ue]\s+(?:bail|contrat)|expiration|r[ée]sili",
    re.IGNORECASE,
)
DROIT_COMMUN_FIN_DU_BAIL = ("1736", "1737", "1738", "1739")
# Ajouté au cadre de la branche « hors » quand ces articles sont joints : sans
# lui, le rédacteur refusait faute de délai chiffré (s01, s12, 2026-11-24),
# alors que « les délais fixés par l'usage des lieux » est la règle.
CADRE_FIN_DU_BAIL = (
    "Les articles 1736 à 1739 du Code civil règlent la fin de ce bail : dis ce "
    "qu'ils prévoient pour la situation (bail écrit ou non, congé, délai). Un délai "
    "« fixé par l'usage des lieux » est la réponse sur le délai : ne refuse pas faute "
    "de chiffre, dis que le délai demandé n'est valable que s'il respecte cet usage. "
    "Reprends chaque article dans ses propres termes et n'ajoute aucun fait absent "
    "de la question."
)


def droit_commun_fin_du_bail(question: str, index: _Index | None) -> list:
    """Articles du Code civil sur la fin du bail, si la question porte sur le
    départ du locataire ; à joindre à la branche « hors »."""
    if index is None or not _FIN_DU_BAIL.search(question):
        return []
    from app.rag.retriever import RetrievalResult

    articles = []
    for numero in DROIT_COMMUN_FIN_DU_BAIL:
        source = index.article(famille_document("code_civil"), numero)
        if source is not None:
            articles.append(RetrievalResult(
                id=source.id, doc_id=source.doc_id, content=source.content,
                metadata=source.metadata, score_rrf=0.0, score_rerank=None,
            ))
    return articles


# Portée d'un article que son texte ne dit pas assez : ligne ajoutée à son
# en-tête pour le rédacteur (generator._bloc_articles).
GLOSES_ARTICLES: dict[tuple[str, str], str] = {
    ("code_civil", "1761"): (
        "Portée : cet article vise la résolution de la location en cours de bail, "
        "pas sa fin à l'expiration du terme (articles 1736 à 1739)."
    ),
}


def glose_article(doc_id: str, numero: str) -> str | None:
    return GLOSES_ARTICLES.get((famille_document(doc_id), str(numero)))


def articles_de_branche(resultats: list, branche: str) -> list:
    """Articles envoyés au rédacteur d'une branche, sans l'article de champ
    (traité à part). Hors champ : sans les articles de la loi de 1989 dont le
    champ est la résidence principale."""
    article = article_de_champ(resultats)
    gardes = [r for r in resultats if r is not article]
    if branche == "hors":
        gardes = [r for r in gardes if not hors_du_champ(r.doc_id, r.metadata)]
    return gardes


# Sous-question cherchée pour chaque branche (décomposition par point de
# droit, cf. DaR, arXiv 2605.24454 ; Chain of Condition, arXiv 2408.05442).
# La question d'une situation mêle les faits qui fixent le cadre (où vit le
# locataire, qui occupe) et ce que l'utilisateur veut savoir (congé, délai) :
# cherchée telle quelle, elle ressemblait mal à un article. s01, branche
# « si » : meilleur article noté 0,14 (art. 7, 25-15, 14, sans rapport) et
# rédaction refusée 3 fois sur 3 ; la sous-question « Dans quels cas le
# bailleur peut-il donner congé au locataire ou obtenir la résiliation du
# bail… » retrouve l'article 15 noté 0,99 (2026-11-28, mesuré en local).
# Une seule sous-question, sans hypothèse, pour les deux branches : posée
# « dans la loi de 1989 », l'hypothèse contredisait les faits (« il n'y vit
# pas ») et qwen les gardait dans la question (s01, 2 essais sur 2).
CONSIGNE_SOUS_QUESTION = """Tu prépares une recherche dans des textes de loi \
français. On te donne la question d'un utilisateur sur sa situation.

Écris UNE question juridique autonome : ce que l'utilisateur veut savoir \
(par exemple congé, résiliation, délai, reprise du logement), avec les \
termes des textes de loi (« bailleur », « locataire », « donner congé », \
« résilier le bail »).
- Retire les faits sur l'occupation du logement, traités à part : la \
question ne doit plus dire où vit le locataire, ni qui d'autre occupe ou \
habite le logement, ni qui paie le loyer à sa place, ni aucun lien de famille.
- La question ne nomme que le bailleur et le locataire, aucune autre \
personne (ni enfant, ni parent, ni tiers).
- Garde les autres faits qui comptent pour la réponse (bail écrit ou non, \
fin du bail ou bail en cours, loyer impayé, délai demandé).
- N'ajoute aucun fait, aucun numéro d'article, aucun nom de loi ou de code.
- Ne réponds pas à la question.

Exemple : « ma mère vit seule dans l'appart que je loue pour elle, le proprio \
veut augmenter le loyer en cours de bail, il a le droit ? » donne « Le \
bailleur peut-il augmenter le loyer en cours de bail ? »

Réponds UNIQUEMENT par ce JSON : {"question": "<la question>"}"""

# Faits du cadre restés dans la sous-question : elle cherchait alors une règle
# sur l'occupation au lieu de la règle demandée, et le rédacteur refusait faute
# d'en trouver une (s01, 2026-11-28 : « … si ce dernier ne vit pas dans les
# lieux et y héberge un tiers qui s'acquitte du loyer ? »).
_FAITS_DU_CADRE = re.compile(
    r"\bn[e'’]\s*(?:y\s+)?(?:vit|vis|habite|r[ée]side|loge|occupe)\b|h[ée]berg\w*|\btiers\b"
    r"|r[ée]sidence\s+secondaire|logement\s+secondaire"
    r"|\b(?:fils|fille|enfants?|m[èe]re|p[èe]re|parents?|proches?|famille)\b",
    re.IGNORECASE,
)


# Repli quand le modèle ne donne pas de sous-question propre et que la question
# porte sur le départ du locataire (_FIN_DU_BAIL, comme les articles 1736 à
# 1739 joints à la branche « hors ») : mesurée en local, elle retrouve
# l'article 15 de la loi de 1989 noté 0,99. s01 (2026-11-28) : qwen gardait
# « son fils paie le loyer » dans 3 essais sur 3, deux fois de suite.
SOUS_QUESTION_FIN_DU_BAIL = (
    "Dans quels cas le bailleur peut-il donner congé au locataire ou obtenir la "
    "résiliation du bail ?"
)


def sous_question(question: str, llm) -> str | None:
    """La question juridique des branches, sans les faits d'occupation, à
    chercher en plus de la question posée. Si le modèle échoue : la question
    fixe du départ du locataire quand la question en parle, sinon None."""
    texte = _sous_question_du_modele(question, llm)
    if texte is None and _FIN_DU_BAIL.search(question):
        return SOUS_QUESTION_FIN_DU_BAIL
    return texte


def _sous_question_du_modele(question: str, llm) -> str | None:
    from app.rag.langage_courant import QUESTION_MAX_CARACTERES

    message = question
    # Deux autres essais si la sous-question garde un fait d'occupation, ce
    # fait signalé : s01 (2026-11-28) le gardait parfois malgré la consigne.
    for _ in range(3):
        try:
            texte = json.loads(generer_court(llm, CONSIGNE_SOUS_QUESTION, message)).get("question", "")
        except Exception:  # repli : la branche garde les articles de la question posée
            logger.warning("Sous-question de la branche impossible", exc_info=True)
            return None
        if not isinstance(texte, str) or not texte.strip():
            return None
        texte = texte.strip()
        if len(texte) > QUESTION_MAX_CARACTERES:
            return None
        fait = _FAITS_DU_CADRE.search(texte)
        if fait is None:
            return texte
        message += (
            f"\n\nTa question « {texte} » garde un fait sur l'occupation du logement "
            f"(« {fait.group(0)} ») : récris-la sans ce fait ni aucun autre de ce genre."
        )
    logger.warning("Sous-question rejetée (fait du cadre gardé) : %s", texte)
    return None


def _note(question: str, article) -> tuple[str, list]:
    """Condition de champ citée (texte, citations), sans appel LLM."""
    from app.rag.generator import Citation

    numero = str(article.metadata.get("article"))
    phrases = _phrases_de_champ(question, article)
    titre = article.metadata.get("titre") or article.doc_id
    nom = (m.group(1) if (m := _NOM_LOI.match(titre)) else titre)
    cite = " ".join(f"« {p} »" for p in phrases)
    texte = f"Champ d'application ({nom}, article {numero}) : {cite}"
    return texte, [Citation(doc_id=article.doc_id, article=numero, passage=p) for p in phrases]


def assembler_branches(question: str, resultats: list, q: Qualification, decision: str,
                       dans=None, hors=None):
    """Réponse finale à partir des branches rédigées et vérifiées. Le texte
    qui relie les branches est fixe ; seules les preuves recopiées de la
    question (vérifiées) y sont reprises. Aucune branche acceptée : refus,
    avec la condition de champ en note (comme note_de_champ)."""
    from app.rag.generator import ReponseGeneree

    note, citations = _note(question, resultats and article_de_champ(resultats))
    if decision == "hors":
        constat = (
            f"D'après la question (« {q.preuve_preneur} »), le logement n'est pas la "
            "résidence principale du locataire : cette loi ne s'applique pas à ce bail."
        )
        if hors is None or hors.refus:
            return ReponseGeneree(refus=True, motif=hors.motif if hors else None,
                                  reponse=f"{note}\n\n{constat}", citations=citations)
        return ReponseGeneree(refus=False, reponse=f"{note}\n\n{constat}\n\n{hors.reponse}",
                              citations=citations + list(hors.citations))
    branches = [
        (dans, ("Si l'occupant est le conjoint du locataire ou une personne à sa charge, le "
               "logement est sa résidence principale et la loi de 1989 s'applique")),
        (hors, "Sinon, la loi de 1989 ne s'applique pas à ce bail"),
    ]
    if all(b is None or b.refus for b, _ in branches):
        return ReponseGeneree(refus=True, motif="aucune des deux hypothèses n'a de réponse vérifiée",
                              reponse=note, citations=citations)
    # Occupant nommé tel que la question l'écrit (« son fils »), sinon la preuve.
    occupant = q.occupant if _dans_question(q.occupant, question) else q.preuve_occupant
    parties = [note, (f"Tout dépend de l'occupant (« {occupant} ») : la question ne dit pas "
                      "s'il est le conjoint du locataire ou une personne à sa charge.")]
    for b, intro in branches:
        if b is None or b.refus:
            parties.append(f"{intro} : pas de réponse vérifiée dans les textes trouvés.")
        else:
            parties.append(f"{intro} :\n{b.reponse}")
            citations += list(b.citations)
    return ReponseGeneree(refus=False, reponse="\n\n".join(parties), citations=citations)
