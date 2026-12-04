# immo-rag

Un assistant qui répond aux questions juridiques des professionnels de
l'immobilier (agents, gestionnaires, syndics) en s'appuyant uniquement sur les
textes de loi. Chaque réponse cite le passage exact de l'article utilisé. Et
quand les textes ne permettent pas de répondre, il le dit au lieu d'inventer.

C'est ce dernier point qui m'intéressait. Un modèle de langage qui se trompe
avec aplomb sur un délai de préavis ou un dépôt de garantie, c'est pire que pas
de réponse du tout. Une bonne partie du projet consiste donc à vérifier ce que
le modèle écrit avant de le montrer.

![Une réponse citée et vérifiée, puis un refus sur une question hors corpus](docs/capture-assistant.png)

## Ce qu'il y a dans la base

Les versions consolidées (donc à jour) de cinq textes, récupérées par l'API
Légifrance (PISTE) :

- la loi du 6 juillet 1989 sur les baux d'habitation ;
- la loi du 10 juillet 1965 sur la copropriété ;
- la loi Hoguet (agents immobiliers) ;
- le Code civil (vente, bail, voisinage, servitudes) ;
- le Code général des impôts (taxes foncières, plus-values, IFI…).

Au total, 7 894 articles. Chaque article est un morceau à part entière : je ne
découpe pas en blocs de taille fixe, parce qu'une règle coupée en deux devient
fausse.

## Comment une question est traitée

```
question
  │
  ├─ recherche par le sens (embeddings e5, pgvector)  ┐
  ├─ recherche par mots-clés (BM25 en français)       ┴─ fusion
  ├─ reclassement des 40 meilleurs articles (BGE-m3)
  ├─ rien de pertinent ? → refus, sans même appeler le LLM
  ├─ rédaction de la réponse avec citations (Groq)
  ├─ chaque citation est retrouvée mot pour mot dans l'article
  └─ chaque phrase de la réponse est confrontée aux articles cités
     (modèle NLI local, puis un second LLM en juge pour les cas douteux)
```

Il y a donc deux contrôles bien distincts. Le premier se demande si on a trouvé
quelque chose de pertinent. Le second vérifie que la réponse rédigée dit bien
ce que disent les articles, parce qu'un LLM peut très bien avoir la bonne source
sous les yeux et broder à côté.

Avec le temps, j'ai dû ajouter des contrôles plus fins, presque tous nés d'une
erreur réelle observée pendant les tests :

- **Les oublis.** Une réponse peut être vraie phrase par phrase et quand même
  tromper. Exemple vécu : donner le plafond de déficit foncier de 21 400 € sans
  dire qu'il ne vaut que pour certains travaux, la règle générale étant
  10 700 €. Quand une réponse s'appuie sur une exception, un juge relit tous les
  articles et doit recopier la règle oubliée ; la réponse est alors réécrite.
- **Les exceptions mal rattachées.** « Sauf si le logement est loué à un
  étudiant » collé à la mauvaise règle. Ces phrases ont droit à une seconde
  lecture.
- **Les rôles inversés.** « Donner congé au bailleur » alors que c'est le
  bailleur qui donne congé. Le système vérifie qui fait quoi envers qui.
- **Les montants.** Un chiffre qui n'apparaît dans aucun article cité est
  retiré, sans passer par un LLM.

## Les résultats

### Sur des questions jamais vues

C'est la mesure qui compte. J'ai généré deux séries de questions à partir
d'articles tirés au hasard, je les ai relues une par une contre le texte de
loi, puis j'ai fait passer chaque série une seule fois, sans rien corriger
avant d'avoir noté les réponses.

|                              | Examen 1 | Examen 2 | Total          |
|------------------------------|----------|----------|----------------|
| Questions                    | 55       | 57       | 112            |
| Réponses justes              | 51       | 51       | 102 (91 %)     |
| Réponses trompeuses          | 1        | 1        | 2 (1,8 %)      |
| Refus                        | 3        | 5        | 8 (7 %)        |
| Questions hors sujet refusées | 8 / 8   | 5 / 5    | 13 / 13        |

Les deux réponses trompeuses ont été corrigées ensuite. Sur les huit refus,
cinq sont justifiés : le premier jet du modèle était faux ou incomplet, et le
contrôle l'a arrêté. Les trois autres étaient des refus à tort ; deux ont été
corrigés depuis. Je préfère ce compromis, un refus de temps en temps plutôt qu'une
erreur.

Pour être honnête sur la portée de ces chiffres : chaque question a été écrite
à partir d'un seul article, ce qui est plus facile qu'une vraie question de
terrain qui mélange plusieurs textes. Et c'est moi qui ai noté les réponses.

### La recherche seule

Ces mesures tournent en local, sans LLM, et la CI les vérifie à chaque push.

| Jeu de questions                       | MRR   |
|----------------------------------------|-------|
| Golden dataset (50 questions de réglage) | 0,806 |
| Jeu écrit à la main, le plus difficile | 0,861 |
| test2 (170 questions)                  | 0,942 |
| Examen 1                               | 0,905 |

Le MRR vaut 1 si le bon article arrive toujours en tête. Sur l'examen 1, le bon
article est dans les cinq premiers résultats 98 % du temps.

## Ce que j'ai essayé, gardé ou jeté

Je me suis imposé une règle : rien n'entre dans le système sans avoir été
mesuré. Certaines idées qui paraissaient évidentes ont fait baisser les
résultats.

| Essai                                                    | Effet mesuré                    | Décision |
|----------------------------------------------------------|---------------------------------|----------|
| Recherche hybride + reclassement (vs sens seul)          | bon article dans le top 5 : 65 % → 84 % | gardé |
| Contextual retrieval (résumé du texte devant chaque article) | top 5 : 84 % → 71 %         | jeté     |
| Reformulation de la question, HyDE                       | des questions hors sujet passaient le filtre | jeté |
| Titre de la loi montré au reclasseur                     | MRR 0,60 → 0,66                 | gardé    |
| Le même titre dans les embeddings                        | MRR 0,66 → 0,62                 | jeté     |
| Retrait de la loi ALUR non consolidée                    | MRR 0,686 → 0,706               | gardé    |
| Questions générées pour chaque article (doc2query)       | MRR 0,725 → 0,765               | gardé    |
| Fenêtres de 1 000 caractères pour les articles longs     | MRR 0,765 → 0,790               | gardé    |
| Ces fenêtres aussi dans BM25                             | MRR 0,790 → 0,740               | jeté     |
| Articles cités en renvoi ajoutés aux candidats           | MRR 0,789 → 0,802               | gardé    |
| Reclasseur en ONNX sur carte graphique                   | 22 s → 0,6 s par question       | gardé    |
| Quantification INT8 du reclasseur                        | plus rapide, mais moins précis  | jeté     |
| Mistral comme modèle de secours                          | 48 % de réponses acceptées contre 87 % | jeté |
| Second relecteur de la conclusion, modèles Groq gratuits (vote à 3 tirages compris) | 0 conclusion fausse sur 3 attrapée | désactivé |

## Stack

Tout est gratuit, c'était une contrainte de départ.

- API en FastAPI (Python 3.12), base PostgreSQL avec pgvector.
- Modèles locaux : `multilingual-e5-base` pour les embeddings,
  `bge-reranker-v2-m3` pour le reclassement, `mDeBERTa-v3-base-mnli-xnli` pour
  la vérification des phrases. Ce dernier est multilingue : un modèle NLI
  entraîné uniquement en anglais se trompait sans prévenir sur le français.
- LLM via l'offre gratuite de Groq (`gpt-oss-20b` pour rédiger, `gpt-oss-120b`
  pour juger).
- Interface en React, TypeScript, Tailwind et shadcn/ui.
- Docker, GitHub Actions, Langfuse pour les traces (optionnel).

Chaque modèle est derrière une petite interface configurée dans `.env`, donc
en changer ne touche pas au reste du code.

## Lancer le projet

```bash
cp .env.example .env              # ajouter GROQ_API_KEY
docker compose up -d              # interface :8080, API :8000, base :5433
python scripts/ingerer_corpus.py  # indexation, à faire une fois
```

L'interface est sur <http://localhost:8080>. Pour travailler sur le front avec
rechargement à chaud (l'API doit tourner) :

```bash
cd frontend && npm install && npm run dev   # http://localhost:5173
```

Si la base a été créée avant l'ajout de la table `fenetres`, il faut
réappliquer le schéma puis réindexer :

```bash
docker compose exec -T db psql -U immo -d immo_rag < init.sql
```

Les routes principales :

| Route                    | Rôle                                      |
|--------------------------|-------------------------------------------|
| `POST /query`            | pose une question, renvoie la réponse citée ou un refus motivé |
| `GET /documents`         | liste des textes indexés                  |
| `POST /ingest`           | ajoute un texte                           |
| `DELETE /documents/{id}` | retire un texte                           |
| `GET /health`            | état du serveur et de la base             |

## Tests et évaluation

```bash
pytest -q                 # 650 tests, sans appel réseau
ruff check .
python -m eval.gate       # vérifie la recherche contre eval/seuils_gate.json
python -m eval.run_eval   # bout en bout, avec de vrais appels Groq
```

La CI lance les tests sur une vraie base pgvector, puis le gate. Une
modification qui fait reculer la recherche fait échouer la CI, même si tous les
tests passent.

## Limites

- Le juge LLM n'est pas parfaitement stable : sur une même réponse, il lui
  arrive de changer d'avis d'un passage à l'autre. C'est la principale source
  des erreurs restantes.
- Des conclusions fausses tirées de citations exactes passent encore le
  garde-fou. Il vérifie chaque phrase contre l'article cité, mais pas toujours
  le raisonnement qui mène au « Oui » ou au « Non ». Exemple : « les parents
  ne peuvent donc pas être cautions », déduit à tort d'une interdiction
  d'imposer leur cosignature. Un second relecteur LLM a été mesuré sur environ
  270 réponses acceptées. Un modèle payant (Kimi) a relevé 3 erreurs connues
  et 3 erreurs passées inaperçues. Deux de ces dernières sont désormais
  attrapées par des contrôles déterministes (délai d'une autre situation ;
  « dû par » au lieu de « versé par »). Les modèles gratuits de Groq n'en
  attrapent aucune, même avec un vote sur trois tirages. Il reste 4 erreurs
  connues sur environ 270 réponses acceptées. Le second relecteur est codé
  mais désactivé, faute de modèle gratuit fiable.
- Le rédacteur cite parfois le mauvais article alors que le bon était sous ses
  yeux. La réponse est alors refusée, ce qui est prudent mais frustrant.
- L'offre gratuite de Groq limite le débit à environ une réponse par minute.
- Le corpus ne couvre que les textes de loi : pas de jurisprudence, pas de
  documents propres à une agence.
