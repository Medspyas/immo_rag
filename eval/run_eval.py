"""Phase 1 de l'évaluation faithfulness : produit les traces à scorer.

Objectif (cf. CLAUDE.md, section "Garde-fou anti-hallucination") : comparer
notre garde-fou étage 2 en ligne (`verifier_fidelite`, NLI léger + repli LLM,
rapide) à la métrique `faithfulness` d'un outil d'évaluation indépendant
(décomposition en affirmations + vérification par un juge LLM, plus lente
mais faisant référence). Si les deux s'accordent, le garde-fou léger est
validé pour la production ; s'ils divergent souvent, il faut le revoir.

Ce script fait tourner la moitié "produit" (recherche + génération + les deux
étages du garde-fou), avec les MÊMES dépendances que l'app (embeddings locaux,
reclasseur, NLI, Groq) : il s'exécute dans le venv habituel du projet
(`.venv`), sans base de données (corpus en mémoire, comme ablation.py).

La moitié "mesure indépendante" (deepeval + Groq comme juge) est un module à
part, `score_faithfulness.py`, qui s'exécute dans un venv séparé
(`.venv-eval`) : deepeval entraîne des dépendances (client OpenAI, etc.) sans
rapport avec le produit, et pas de conflit de version à faire porter à
`generator.py`. Ce script-ci écrit donc un fichier intermédiaire (JSONL) que
l'autre relit — aucun des deux ne dépend du package de l'autre.

Lancement :
    python -m eval.run_eval                # tout le golden dataset (dans corpus)
    python -m eval.run_eval --limit 10      # se limiter aux 10 premiers cas
    python -m eval.run_eval --reprendre     # compléter une trace interrompue
    python -m eval.run_eval --k 5 --sortie .cache/traces_k5.jsonl
                                            # 5 articles envoyés au LLM au lieu de 10
    python -m eval.run_eval --relais-kimi   # Kimi relaie Groq si son quota du jour est épuisé
    python -m eval.run_eval --fichier eval/questions_neuves.jsonl --avec-hors-corpus

Rédaction par le seul llm_model, sans relais (--cascade pour les rétablir) :
quand un modèle prenait le relais d'un autre selon le quota restant, la même
question était rédigée par 20b, 120b ou Mistral d'une passe à l'autre, et le
golden mesurait la chance du quota plutôt que le système (2026-10-23).

Chaque trace est écrite dès qu'elle est prête : une interruption (quota
Groq, coupure) ne perd que le cas en cours. `--reprendre` saute alors les cas
déjà présents dans le fichier au lieu de les refaire, ce qui épargne le quota
Groq déjà consommé.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from app.config import Settings
from app.rag.champ import note_de_champ
from app.rag.embeddings import get_embedding_provider
from app.rag.generator import (
    ModeleIndisponible,
    QuotaJournalierEpuise,
    ReponseGeneree,
    _contextes_cites,
    ajouter_precision,
    corriger_citations,
    generer_reponse,
    get_llm,
    get_llm_champ,
    get_llm_juge,
    get_llm_langage_courant,
    get_llm_roles,
    rappeler_champ,
    roles_a_verifier,
    situation_hors_regime,
    verifier_citations,
    verifier_completude,
    verifier_fidelite,
    verifier_roles,
)
from app.rag.nli import get_nli_provider
from app.rag.pipeline import (
    _completude_a_controler,
    _premier_article,
    rechercher,
    repondre_selon_champ,
)
from app.rag.retriever import HybridRetriever
from app.rag.suivi import reformuler_question
from eval.corpus_memoire import construire_corpus
from eval.golden import charger_golden

RACINE = Path(__file__).resolve().parent.parent
FICHIER_TRACES = RACINE / ".cache" / "eval_traces.jsonl"


def _trace(
    cas, resultats, reponse, verdict_local: str, brute=None, juges=None, generateurs=None,
    motif_fidelite=None, question=None,
) -> dict:
    """Un cas du golden dataset, prêt à être écrit en JSONL : les champs dont
    score_faithfulness.py a besoin pour rejouer la mesure indépendante.

    `generation` (réponse brute du LLM, citations comprises) et `articles`
    (articles récupérés) permettent de rejouer les garde-fous hors-ligne sur
    exactement la même réponse, sans nouvel appel Groq (rejouer.py)."""
    return {
        "id": cas.id,
        "question": cas.question,
        # Question de suivi : la question réécrite, celle qui a été cherchée.
        "question_comprise": question if question and question != cas.question else None,
        "reponse": reponse.reponse if reponse else "",
        "motif": reponse.motif if reponse else None,
        "contexts": _contextes_cites(reponse, resultats) if reponse and not reponse.refus else [],
        "verdict_local": verdict_local,
        # Motif du refus de l'étage 2 (affirmation rejetée) : `motif` est celui
        # de la réponse avant ce contrôle, vide pour une réponse rédigée.
        "motif_fidelite": motif_fidelite,
        "articles_attendus": [f"{cas.doc_id}:{a}" for a in cas.articles],
        "generation": brute.model_dump() if brute else None,
        # Modèle(s) qui ont jugé la fidélité (juge en cascade seulement).
        "modeles_juge": juges or [],
        # Modèle(s) qui ont rédigé la réponse : un relais n'écrit pas comme
        # le modèle principal, le verdict en dépend.
        "modeles_generation": generateurs or [],
        "articles": [
            {"doc_id": r.doc_id, "content": r.content, "metadata": r.metadata}
            for r in resultats
        ],
    }


def evaluer(
    cas_golden, retriever, llm, nli, settings: Settings, k: int = 10, juge=None,
    juge_completude=None, redacteur_roles=None, reformulateur=None, redacteur_champ=None,
) -> Iterator[dict]:
    """Fait tourner recherche + génération + garde-fou étage 2 sur chaque cas,
    et produit une trace par cas (voir `_trace`) au fur et à mesure, pour
    qu'elle puisse être écrite avant de passer au cas suivant.

    `k` est le nombre d'articles récupérés, donc envoyés au LLM : moins
    d'articles consomme moins du quota Groq par réponse, au risque d'écarter
    l'article utile.

    Comme pipeline.repondre, une réponse fondée passe ensuite le contrôle de
    complétude (selon settings.controle_completude) ; une omission déclenche une
    seconde rédaction, dont la trace garde l'élément omis (`omission`).
    `juge_completude` remplace le juge pour ce seul contrôle (Kimi en
    analyse, cf. eval/kimi.py)."""
    for cas in cas_golden:
        # Comme pipeline.repondre : une question de suivi est d'abord rendue
        # autonome, puis suit le chemin habituel.
        question = reformuler_question(cas.question, cas.historique, llm)
        # Question refusée par l'étage 1 : réécrite en termes juridiques et
        # cherchée une seconde fois (langage_courant.py).
        question_posee = question
        question, resultats = rechercher(question, retriever, reformulateur or llm, settings, k)
        if not resultats:
            yield _trace(cas, resultats, None, "refus_retrieval", question=question)
            continue
        # Comme pipeline : situation hors du champ de la loi de 1989, ou
        # incertaine, rédigée par branches (champ.py).
        try:
            par_champ = repondre_selon_champ(
                question_posee, question, resultats, retriever, llm, nli, settings, k, juge,
                redacteur_roles, redacteur_champ or reformulateur or llm,
            )
        except ModeleIndisponible as exc:
            trace = _trace(cas, resultats, None, "erreur_modele", question=question)
            trace["erreur"] = str(exc)[:300]
            yield trace
            continue
        if par_champ is not None:
            verdict = "refus_champ" if par_champ.refus else "fondee"
            trace = _trace(cas, resultats, question=question, reponse=par_champ, verdict_local=verdict)
            trace["omission"], trace["seconde_refusee"] = None, False
            yield trace
            continue

        try:
            etat = _rediger(question, resultats, llm, nli, settings, juge)
        except QuotaJournalierEpuise:
            # Plus de réponse possible aujourd'hui : arrêt, --reprendre demain.
            raise
        except ModeleIndisponible as exc:
            # Sans relais (rédaction fixe), une erreur du modèle sur ce cas
            # (réponse coupée par max_tokens, q22 le 2026-10-23) compte comme
            # un échec du cas au lieu d'arrêter tout le golden.
            trace = _trace(cas, resultats, None, "erreur_modele", question=question)
            trace["erreur"] = str(exc)[:300]
            yield trace
            continue
        omission = None
        seconde_refusee = False
        try:
            # Comme pipeline._repondre_question : contrôle des rôles (v108).
            ecart = None
            if roles_a_verifier(question, etat["reponse"], resultats):
                ecart = verifier_roles(question, etat["reponse"], resultats, juge or llm)
                if ecart is not None:
                    article_signale = _premier_article(etat["reponse"])
                    etat = _rediger(
                        question, resultats, redacteur_roles or llm, nli, settings, juge, ecart_roles=ecart
                    )
                    if _premier_article(etat["reponse"]) == article_signale and verifier_roles(
                        question, etat["reponse"], resultats, juge or llm
                    ):
                        motif = f"l'article {article_signale} ne vise pas la situation décrite"
                        etat = {**etat, "reponse": ReponseGeneree(refus=True, motif=motif),
                                "verdict_local": "refus_roles", "motif_fidelite": motif}
            if etat["verdict_local"] == "fondee" and _completude_a_controler(
                etat["reponse"], resultats, settings
            ):
                omission = verifier_completude(
                    question, etat["reponse"], resultats, juge_completude or juge or llm
                )
                if omission:
                    seconde = _rediger(
                        question, resultats, llm, nli, settings, juge, omission, ecart_roles=ecart
                    )
                    # Comme pipeline : nouvel article de tête sans contrôle des
                    # rôles, écart → première gardée.
                    if (
                        seconde["verdict_local"] == "fondee"
                        and _premier_article(seconde["reponse"])
                        not in (None, _premier_article(etat["reponse"]))
                        and roles_a_verifier(question, seconde["reponse"], resultats)
                        and verifier_roles(question, seconde["reponse"], resultats, juge or llm)
                    ):
                        seconde = {**seconde, "verdict_local": "refus_roles"}
                    # Comme pipeline.repondre : une seconde rédaction refusée
                    # laisse la place à la première, déjà vérifiée.
                    seconde_refusee = seconde["verdict_local"] != "fondee"
                    finale = etat if seconde_refusee else seconde
                    # Comme pipeline : question d'un autre cadre que le
                    # régime des articles cités → refus (yh06).
                    mots = situation_hors_regime(
                        question, finale["reponse"], resultats, juge_completude or juge or llm
                    )
                    if mots is not None:
                        refus = ReponseGeneree(
                            refus=True,
                            motif=f"les articles trouvés relèvent d'un régime particulier qui ne vise pas « {mots} »",
                        )
                        etat = {**finale, "reponse": refus, "verdict_local": "refus_hors_regime"}
                    elif not seconde_refusee:
                        etat = seconde
                    else:
                        etat = {**etat, "reponse": ajouter_precision(etat["reponse"], resultats)}
            if etat["verdict_local"] == "fondee":
                etat = {**etat, "reponse": rappeler_champ(etat["reponse"], resultats)}
        except QuotaJournalierEpuise:
            raise
        except ModeleIndisponible as exc:
            # Erreur d'un modèle après la première rédaction (rôles,
            # complétude) : le cas compte en échec, la passe continue
            # (examen du 2026-11-11 arrêté à x024 par un JSON invalide de qwen).
            trace = _trace(cas, resultats, None, "erreur_modele", question=question)
            trace["erreur"] = str(exc)[:300]
            yield trace
            continue
        # Comme pipeline : condition de champ jointe, même à un refus.
        etat = {**etat, "reponse": note_de_champ(question_posee, etat["reponse"], resultats)}
        trace = _trace(cas, resultats, question=question, **etat)
        trace["omission"] = omission
        trace["seconde_refusee"] = bool(omission) and seconde_refusee
        yield trace


def _rediger(
    question, resultats, llm, nli, settings: Settings, juge, omission=None, ecart_roles=None
) -> dict:
    """Rédaction puis garde-fous (citations, fidélité) : arguments de `_trace`
    décrivant le résultat, verdict compris."""
    historique_gen = getattr(llm, "historique", None)
    debut_gen = len(historique_gen) if historique_gen is not None else 0
    reponse_brute = generer_reponse(question, resultats, llm, omission, ecart_roles)
    reponse_brute = corriger_citations(question, resultats, llm, reponse_brute)
    generateurs = historique_gen[debut_gen:] if historique_gen is not None else []
    etat = {"brute": reponse_brute, "generateurs": generateurs}
    if reponse_brute.refus:
        return {**etat, "reponse": reponse_brute, "verdict_local": "refus_generation"}

    reponse_citations = verifier_citations(reponse_brute, resultats)
    if reponse_citations.refus:
        return {**etat, "reponse": reponse_citations, "verdict_local": "refus_citation"}

    historique = getattr(juge or llm, "historique", None)
    debut = len(historique) if historique is not None else 0
    # reponse_citations est ce qu'on confronte à la mesure indépendante :
    # le texte tel que rédigé, avant que notre propre garde-fou étage 2 ne
    # le transforme éventuellement en refus. Une réponse tronquée par ce
    # garde-fou (motif « réponse tronquée — … ») est gardée tronquée : c'est
    # elle que l'utilisateur lit.
    reponse_apres = verifier_fidelite(
        reponse_citations,
        resultats,
        nli,
        settings.seuil_nli_haut,
        settings.seuil_nli_contradiction,
        juge or llm,
        question,
    )
    return {
        **etat,
        "reponse": reponse_citations if reponse_apres.refus else reponse_apres,
        "verdict_local": "refus_fidelite" if reponse_apres.refus else "fondee",
        "juges": historique[debut:] if historique is not None else [],
        "motif_fidelite": reponse_apres.motif if reponse_apres.refus else None,
    }


def traces_existantes(fichier: Path) -> list[dict]:
    """Traces valides d'un fichier existant, pour `--reprendre`. Une ligne
    illisible (écriture coupée net au milieu d'une ligne) est écartée : le
    cas correspondant sera simplement refait."""
    if not fichier.exists():
        return []
    traces = []
    for ligne in fichier.read_text(encoding="utf-8").splitlines():
        try:
            trace = json.loads(ligne)
        except json.JSONDecodeError:
            continue
        if isinstance(trace, dict) and "id" in trace:
            traces.append(trace)
    return traces


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="limiter aux N premiers cas")
    parser.add_argument(
        "--reprendre", action="store_true", help="compléter la trace existante au lieu de l'écraser"
    )
    # Défaut : le réglage de production (k_articles_generation). Jusqu'au
    # 2026-10-13, le défaut était 10, contre 5 en production : le golden
    # mesurait un autre système que celui qui répond aux utilisateurs.
    parser.add_argument(
        "--k", type=int, default=None,
        help="articles envoyés au LLM (défaut : k_articles_generation de la configuration)",
    )
    parser.add_argument(
        "--sortie", type=Path, default=FICHIER_TRACES, help="fichier de traces JSONL"
    )
    parser.add_argument(
        "--fichier", type=Path, default=None,
        help="autre jeu de questions, même format (défaut : le golden dataset)",
    )
    parser.add_argument("--ids", nargs="+", help="ne traiter que ces cas (ex. q22 q35)")
    parser.add_argument(
        "--relais-kimi", action="store_true",
        help="Kimi relaie Groq (rédaction et juge) quand son quota du jour est épuisé",
    )
    parser.add_argument(
        "--cascade", action="store_true",
        help="rédaction en cascade sur les modèles de relais, comme en production",
    )
    parser.add_argument(
        "--sans-cache", action="store_true",
        help="recalcule tout (reclasseur et LLM) au lieu de relire eval/caches.py",
    )
    parser.add_argument(
        "--avec-hors-corpus",
        action="store_true",
        help="inclure les cas hors corpus (l'assistant doit refuser)",
    )
    args = parser.parse_args()
    fichier = args.sortie

    settings = Settings()
    if not args.cascade:
        settings = settings.model_copy(update={"llm_modeles_relais": []})
    embeddings = get_embedding_provider(settings)
    from eval.caches import envelopper_llm, reclasseur_eval

    reranker = reclasseur_eval(settings, cache=not args.sans_cache)
    llm = get_llm(settings)
    nli = get_nli_provider(settings)
    juge = get_llm_juge(settings)
    redacteur_roles = get_llm_roles(settings)
    reformulateur = get_llm_langage_courant(settings)
    redacteur_champ = get_llm_champ(settings)
    if not args.sans_cache:
        llm, juge, redacteur_roles, reformulateur, redacteur_champ = (
            envelopper_llm(m) for m in (llm, juge, redacteur_roles, reformulateur, redacteur_champ)
        )
    if args.relais_kimi:
        from eval.kimi import KimiLLM, RelaisKimi, lire_cle

        # Kimi (payant) rédige et juge seulement quand le quota du jour de
        # Groq est épuisé. Un seul client : ses jetons sont comptés ensemble.
        kimi = KimiLLM(lire_cle())
        llm = RelaisKimi(llm, kimi)
        juge = RelaisKimi(juge, kimi)

    print("Préparation du corpus en mémoire…")
    corpus = construire_corpus(embeddings)
    retriever = HybridRetriever(
        embeddings, corpus.dense, corpus.bm25, reranker=reranker,
        k_par_source=settings.k_par_source,
        k_avant_rerank=settings.k_avant_rerank,
        seuil_rerank=settings.seuil_garde_fou_retrieval,
        index_articles=corpus.bm25,
        rerank_meilleure_fenetre=settings.rerank_meilleure_fenetre,
        garder_consensus=settings.garder_consensus,
    )

    cas_golden = [c for c in charger_golden(args.fichier) if args.avec_hors_corpus or not c.hors_corpus]
    if args.ids:
        cas_golden = [c for c in cas_golden if c.id in args.ids]
    if args.limit:
        cas_golden = cas_golden[: args.limit]

    traces = traces_existantes(fichier) if args.reprendre else []
    deja_faits = {t["id"] for t in traces}
    a_faire = [c for c in cas_golden if c.id not in deja_faits]
    if deja_faits:
        print(f"Reprise : {len(deja_faits)} cas déjà tracés, conservés.")

    print(f"Génération de {len(a_faire)} traces (appels Groq + NLI réels)…")
    fichier.parent.mkdir(exist_ok=True)
    # Le fichier est réécrit avec les seules traces valides conservées, puis
    # chaque nouvelle trace y est ajoutée et vidée sur disque aussitôt.
    with fichier.open("w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
        for i, t in enumerate(evaluer(a_faire, retriever, llm, nli, settings, k=args.k or settings.k_articles_generation, juge=juge, redacteur_roles=redacteur_roles, reformulateur=reformulateur, redacteur_champ=redacteur_champ), start=1):
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
            f.flush()
            traces.append(t)
            print(f"  [{i}/{len(a_faire)}] {t['id']} : {t['verdict_local']}")

    comptes: dict[str, int] = {}
    for t in traces:
        comptes[t["verdict_local"]] = comptes.get(t["verdict_local"], 0) + 1
    print(f"\nTraces écrites dans {fichier}")
    if hasattr(juge, "jetons"):
        print(f"Jetons Kimi consommés : {juge.jetons}")
    for verdict, n in sorted(comptes.items()):
        print(f"  {verdict:<18} {n}")
    print(
        "\nSuite : score_faithfulness.py (venv .venv-eval) pour la mesure "
        "indépendante et la comparaison."
    )


if __name__ == "__main__":
    main()
