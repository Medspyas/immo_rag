"""Configuration du projet.

Tous les réglages sont lus depuis le fichier .env (un modèle figure dans
.env.example). La classe Settings énumère les réglages attendus et interrompt
le démarrage si l'un d'eux manque ou si une clé est mal orthographiée.

Contrainte de projet : seuls des composants gratuits sont retenus. Chaque
réglage de fournisseur n'accepte donc qu'une valeur locale ou une offre
gratuite ; aucun service payant n'est proposé.
"""
from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="forbid")

    database_url: str

    # Embeddings : modèle local et gratuit. Un autre modèle local se choisit
    # via embeddings_model (et embeddings_dimension si sa taille diffère).
    embeddings_provider: Literal["local"] = "local"
    embeddings_model: str = "intfloat/multilingual-e5-base"
    embeddings_dimension: int = 768
    # Préfixes attendus par la famille e5 devant la question et devant
    # l'article. Vides pour un modèle sans cette convention (BAAI/bge-m3).
    embeddings_prefixe_requete: str = "query: "
    embeddings_prefixe_passage: str = "passage: "

    # Reclassement des résultats de recherche : modèle local et gratuit. Un
    # autre modèle local se choisit via rerank_model. "onnx" (OnnxReranker,
    # reranker.py) exécute le même modèle sur la carte graphique ; "local"
    # reste le défaut, qui fonctionne sur toute machine.
    rerank_provider: Literal["local", "onnx"] = "local"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    # Dossier du modèle exporté en ONNX (scripts/exporter_reclasseur_onnx.py),
    # utilisé seulement si rerank_provider="onnx".
    rerank_onnx_dir: str = ".cache/reclasseur_onnx"
    # Longueur maximale, en tokens, de chaque paire (question, morceau) soumise
    # au reclasseur. bge-reranker-v2-m3 accepte jusqu'à 8192 tokens et traite
    # sinon les articles longs en entier, ce qui rend une passe CPU très lente.
    # 512 borne ce coût et aligne la fenêtre du reclasseur sur celle des embeddings e5.
    rerank_max_length: int = 512

    # Garde-fou étage 1 (cf. CLAUDE.md) : sous ce score de reclassement, un
    # morceau est écarté des résultats plutôt que soumis au LLM générateur.
    # 0,3 jusqu'au 2026-10-27 : aucune question du golden n'y tombait, mais sur
    # 20 questions neuves le reclasseur notait de bons articles entre 0,02 et
    # 0,21, refusés à tort (3 refus sur 6 échecs). Aucun seuil ne sépare plus
    # les deux groupes (une question hors corpus atteint 0,83) : l'étage 1
    # n'arrête que le vide manifeste, l'étage 2 refuse le reste (7/7 questions
    # hors corpus refusées). Gain mesuré : n13 juste, q33/q43 toujours refusées.
    seuil_garde_fou_retrieval: float = 0.1
    # Question réécrite en termes juridiques puis cherchée une seconde fois,
    # au même seuil (cf. langage_courant.py), quand le meilleur score du
    # reclasseur est sous seuil_reformulation_langage_courant. La recherche
    # au meilleur premier score est gardée. 0,7 choisi sur golden, jeu
    # familier 1 et jeu figé (2026-11-17) : une question familière passe
    # souvent l'étage 1 avec un mauvais article (0,28–0,51), qu'un
    # déclenchement sur refus seul ne rattrapait pas.
    reformuler_langage_courant: bool = True
    seuil_reformulation_langage_courant: float = 0.7
    # Article de champ d'application du titre (loi 1989 : art. 2, 25-3, 25-12)
    # placé en tête quand la question parle d'un critère de champ (champ.py).
    champ_application: bool = True
    # Rédacteur des réponses par branches (champ.py, situation hors du champ de
    # la loi de 1989 ou incertaine) : « champ » = qwen sans raisonnement
    # (generator.get_llm_champ, comme la qualification), « principal » =
    # llm_model. s12 (2026-11-24) : gpt-oss-20b refusait 3 fois sur 3 (« pas de
    # délai précis ») ; qwen répond « délais fixés par l'usage des lieux ».
    redacteur_branches_champ: str = "champ"

    # Reclasseur noté aussi sur les fenêtres des articles longs (cf.
    # retriever._fenetres_a_reclasser) : il ne lit que ~512 tokens par texte.
    # Mesuré le 2026-10-27 et laissé coupé : MRR golden 0,786 → 0,804, questions
    # neuves 0,670 → 0,691, mais reclassement 1,3 s → 5,2 s (p95 8,2 s) sur
    # carte graphique, soit environ quatre fois plus de textes à noter.
    rerank_fenetres: bool = False
    # Reclasseur noté aussi sur la seule fenêtre qui a fait retrouver un article
    # long par le sens, précédée des 500 premiers caractères de l'article, score
    # diminué de 0,3 (retriever._meilleure_fenetre_a_reclasser, MARGE_FENETRE).
    # x013 : la règle de la caution (art. 8-1, car. 2 969 sur 3 567) restait
    # invisible au reclasseur (rang 10). Mesuré le 2026-11-12, 344 questions :
    # MRR golden 0,801 → 0,806, examen 0,874 → 0,905 (hit@5 92,7 → 98,2 %),
    # jeu figé 0,861 inchangé, test2 0,941 → 0,942 ; x013 10e → 1re ; aucune
    # question en recul ; maxima hors corpus inchangés (seul vh13 monte,
    # 0,23 → 0,35, déjà au-dessus du seuil). Sans retenue ni début d'article :
    # 4 questions en recul et t42 (hors corpus) franchissait le seuil de
    # l'étage 1. Coût : +24 % de textes à noter (≈ 10 fenêtres par question).
    rerank_meilleure_fenetre: bool = True
    # Article classé 1er à la fois par le sens et par mots-clés gardé parmi les
    # passages transmis, même si le reclasseur le fait tomber plus bas
    # (retriever.HybridRetriever, garder_consensus). y040 (2026-11-13) :
    # 1383 J 1er des deux recherches, 9e après reclassement. Mesuré hors ligne
    # sur 386 questions (6 jeux, k = 5) : un seul déclenchement, y040, article
    # attendu retrouvé ; aucune perte ; 0 déclenchement sur 43 hors corpus.
    garder_consensus: bool = True

    # Résultats demandés à chaque recherche (sens, mots-clés) avant fusion, et
    # candidats de la fusion soumis au reclasseur. Mesuré sur le golden dataset
    # (ablation --rerank, 2026-10-03) : 30/30 au lieu de 20/20 fait remonter
    # l'article 18 de la loi de 1965 (missions du syndic, 23e en recherche par
    # le sens) — hit@5 83,9 % → 87,1 %, MRR 0,655 → 0,686, questions hors
    # corpus inchangées (max 0,13). 40/40 n'apportait rien de plus alors.
    # Le 2026-10-23, 40/40 retenu : l'article 977 (barème de l'IFI, « tarif »,
    # 20e par le sens, absent des mots-clés) entrait juste au-dessous des 30
    # candidats pour « Quels sont les taux de l'impôt sur la fortune
    # immobilière (IFI) ? » (q48, question de suivi réécrite) ; avec 40, 1er.
    # Gate : hit@5 et hit@10 inchangés, MRR 0,802 → 0,792 (q32 passe du 1er au
    # 2e rang, toujours parmi les articles envoyés au LLM), hors corpus inchangé.
    k_par_source: int = 40
    k_avant_rerank: int = 40

    # Décomposition de la question en points de droit (decomposition.py),
    # chacun cherché en plus de la question posée. Ces recherches d'appoint
    # soumettent moins de candidats au reclasseur (son coût sur processeur
    # est proportionnel au nombre de passages notés).
    decomposer_questions: bool = True
    k_avant_rerank_sous_questions: int = 10

    # Rédaction rejetée par le contrôle de fidélité : seconde rédaction
    # indépendante par le rédacteur des rôles (llm_modele_roles), soumise aux
    # mêmes garde-fous (pipeline._verifier_question). La plupart des refus
    # restants rattrapent une rédaction fausse du 20b alors que le bon
    # article est fourni (99 % des questions, eval/reculs.py, 2026-12-01).
    seconde_redaction_sur_refus: bool = True
    # Même seconde rédaction (qwen, consigne ordinaire) quand le rédacteur
    # refuse lui-même alors que l'étage 1 est passé (m13 : art. 9 fourni 8e,
    # « pas d'article pertinent »). Mesuré le 2026-12-13 sur les 33 refus du
    # rédacteur des traces : 22/22 hors corpus refusés aussi ; 5 justes dans
    # le corpus (m13, n06, q54, t22, v108), 0 fausse, 6 refus restants.
    seconde_redaction_sur_refus_redacteur: bool = True
    # Refus du rédacteur : seconde rédaction qui donne la règle avec ses
    # conditions quand seul un fait de la question manque (generator.py,
    # CONSIGNE_REPONSE_CONDITIONNELLE). Désactivée le 2026-12-12 (mesuré) :
    # 0 réponse juste sur 3 acceptées par ce chemin dans toutes les traces
    # (c03 fausse ; q35 et t43, hors corpus, acceptées sur l'art. 1122 C. civ.
    # sans aucun délai) ; la question de c03 n'y a jamais trouvé sa réponse.
    reponse_conditionnelle_sur_refus: bool = False

    # Second juge de la conclusion (pipeline.relire_conclusion) : Kimi
    # (app/rag/kimi.py, payant sur crédit prépayé, décision utilisateur du
    # 2026-12-13). Le 120b acceptait des conclusions fausses tirées de
    # citations exactes (v103, v168, t05). Mesuré avec Kimi
    # (eval/mesurer_conclusion.py, 2026-12-03) : 3/3 fausses et 3 erreurs
    # cachées attrapées, 1 refus à tort (y031) ; sur Groq (qwen, 120b, vote à
    # 3 tirages), 0/3. Sans KIMI_API_KEY, pas de second juge.
    second_juge_conclusion: bool = True
    # Conclusion contraire relevée par le second juge : rédaction refaite
    # (rédacteur des rôles, qwen) avec sa règle et sa phrase, puis tous les
    # contrôles et le second juge à nouveau ; refus si elle échoue
    # (pipeline.relire_conclusion, examen 3 : z032 z047 z056 z060).
    correction_conclusion: bool = True
    # KIMI_API_KEY, pas MOONSHOT_API_KEY : une ancienne clé MOONSHOT_API_KEY
    # dans l'environnement de la machine passe avant .env (401, 2026-12-13).
    kimi_api_key: str | None = None

    # Nombre d'articles envoyés au LLM pour rédiger la réponse. Chaque article
    # consomme du quota Groq gratuit (8000 tokens/minute). Mesuré sur le golden
    # dataset (2026-09-29) : 5 au lieu de 10 réduit les tokens d'entrée de 38 %
    # (médiane 3757 -> 2325) pour une seule question dont l'article attendu
    # sort du lot (23/28 -> 22/28) ; 3 en écarte trop (19/28).
    k_articles_generation: int = 5

    # Garde-fou étage 2 (cf. CLAUDE.md) : vérifie que chaque affirmation de la
    # réponse générée est bien impliquée par le texte des articles cités,
    # via un modèle NLI local et gratuit. Un modèle anglais-only échouerait
    # silencieusement sur des affirmations en français.
    # "onnx" (OnnxNLI) : le même modèle exporté en ONNX, sur la carte
    # graphique ; outil de dev, le défaut du produit reste "local".
    nli_provider: Literal["local", "onnx"] = "local"
    nli_model: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    # Dossier du modèle exporté (scripts/exporter_reclasseur_onnx.py),
    # utilisé seulement si nli_provider="onnx".
    nli_onnx_dir: str = ".cache/nli_onnx"
    nli_max_length: int = 512
    # Au-dessus de seuil_nli_haut, l'affirmation est jugée fondée sans recours
    # au LLM. En dessous, le score du NLI seul ne permet pas de trancher :
    # repli sur un juge LLM (cf. CLAUDE.md, "cas limites").
    seuil_nli_haut: float = 0.7
    # Même au-dessus de seuil_nli_haut, une affirmation qu'un extrait de
    # l'article contredit au-delà de ce seuil passe au juge LLM : signaux
    # opposés, le NLI seul ne tranche pas (cf. generator.verifier_fidelite).
    seuil_nli_contradiction: float = 0.7

    # LLM du contextual retrieval, de la génération de réponse, et du juge de
    # repli du garde-fou étage 2. Groq offre un accès gratuit ; le volume
    # d'usage doit rester dans ses limites.
    llm_provider: Literal["groq"] = "groq"
    llm_model: str = "openai/gpt-oss-20b"
    # Modèles de relais quand llm_model a épuisé son quota par minute : Groq
    # compte le quota séparément pour chaque modèle, deux modèles doublent
    # donc le débit (cf. generator.LLMEnCascade). qwen/qwen3.8-27b n'y est
    # pas : sa limite de 1000 tokens de sortie par minute ne permet qu'environ
    # une réponse par minute. Liste vide : un seul modèle, sans cascade.
    llm_modeles_relais: list[str] = ["openai/gpt-oss-120b"]
    # Juge de repli du garde-fou étage 2 : essayé en premier pour le juge, les
    # autres modèles servant de relais. Mesuré le 2026-10-02 : le 20b rejetait
    # « l'état des lieux est obligatoire » (art. 3-2 : « est établi »), le
    # 120b l'accepte, et les deux refusent les réponses fausses testées.
    llm_modele_juge: str = "openai/gpt-oss-120b"
    # Rédacteur de la seconde rédaction quand le contrôle des rôles signale
    # que l'article cité ne vise pas la situation (generator.verifier_roles).
    # v108 (2026-11-11, art. 554/555) : gpt-oss-20b et 120b inversaient les
    # rôles à chaque essai, qwen3.8-27b répond juste 3/3. Utilisé seulement sur
    # ce chemin, qui finissait en refus ; ses saturations passent au relais.
    # Vide : la seconde rédaction reste confiée à llm_model.
    llm_modele_roles: str = "qwen/qwen3.8-27b"
    # Réécriture en termes juridiques d'une question refusée par l'étage 1
    # (langage_courant.py). 2026-11-16, question familière « virer un
    # locataire qui héberge son fils… qui vit pas dedans (le locataire) » :
    # le 20b perdait ou inversait « le locataire n'habite pas le logement »
    # (3/3), le 120b aussi (2/2) ; qwen3.8-27b relève tous les faits (2/2).
    # Vide : la réécriture est confiée à llm_model.
    llm_modele_langage_courant: str = "qwen/qwen3.8-27b"
    # Effort de raisonnement de ce modèle. « low » : qwen raisonne quand même
    # (794 jetons pour une réécriture de s01, 2026-12-07) et vide son quota de
    # 1 000 jetons de sortie par minute juste avant les rédactions de branche
    # (50 s d'attente). « none » : à valider par eval/reculs.py.
    llm_raisonnement_langage_courant: str = "low"
    # Après les garde-fous, le juge relit la réponse en partant des articles
    # cités : une omission qui la rend trompeuse (règle générale tue derrière
    # un plafond majoré, q58) déclenche une seconde rédaction
    # (generator.verifier_completude). « cible » : seulement quand la réponse
    # s'appuie sur une dérogation ou un régime particulier
    # (generator.completude_a_verifier) ; « toujours » épuisait le quota
    # gratuit du juge (golden arrêté à q17 le 2026-10-22).
    controle_completude: Literal["cible", "toujours", "non"] = "cible"

    groq_api_key: str | None = None

    # Identifiants de l'application PISTE (piste.gouv.fr, gratuit), lus
    # seulement par le téléchargement des textes Légifrance
    # (scripts/telecharger_legifrance.py) : l'application ne l'appelle pas.
    piste_client_id: str = ""
    piste_client_secret: str = ""

    # Clé exigée (en-tête X-Admin-Key) par les routes qui modifient la base :
    # /ingest et la suppression d'un document. Sans clé configurée, ces
    # routes sont fermées : une API en ligne ne doit pas laisser n'importe
    # qui vider ou remplir le corpus.
    admin_api_key: str | None = None

    # Limites de /query (app/limite.py), pour ne pas épuiser le quota Groq
    # gratuit : par visiteur sur une minute, et pour tout le site sur une
    # journée (un robot qui change d'adresse reste borné). 0 : pas de limite.
    limite_questions_minute: int = 5
    limite_questions_jour: int = 200

    # Origines autorisées à appeler l'API depuis un navigateur (front, phase 3).
    # Format JSON dans .env, ex. ["http://localhost:5173"] ; vide par défaut.
    cors_origins: list[str] = []

    # Charger les modèles locaux dès le démarrage de l'API, en arrière-plan
    # (main.prechauffer). Désactivé par défaut : les tests et les scripts
    # n'ont pas à charger plusieurs Go de modèles.
    prechauffer: bool = False
