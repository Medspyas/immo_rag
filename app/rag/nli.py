"""Vérification d'implication logique (NLI) entre une source et une affirmation.

Le garde-fou étage 2 (cf. CLAUDE.md, generator.py) doit s'assurer qu'une
affirmation rédigée par le LLM découle réellement du texte source cité, et
n'est pas une extrapolation plausible mais non fondée. Un modèle NLI (Natural
Language Inference) répond directement à cette question : recevant une
prémisse (le texte source) et une hypothèse (l'affirmation), il évalue si la
seconde est impliquée par la première (entailment), la contredit
(contradiction), ou n'a pas de rapport avec elle (neutral).

Le fournisseur passe par le contrat NLIProvider et se règle dans .env, comme
pour les embeddings et le reclassement. Seule une implémentation locale et
gratuite est proposée : un modèle NLI multilingue ou français (mDeBERTa-v3-
base-mnli-xnli par défaut), pas un modèle anglais uniquement — celui-ci
échouerait silencieusement sur des affirmations en français (cf. CLAUDE.md,
section garde-fou).

Contenu du fichier :
- ScoreNLI : scores d'implication et de contradiction d'un couple.
- NLIProvider : contrat commun.
- LocalNLI : modèle libre exécuté sur la machine, retenu par défaut.
- OnnxNLI : le même modèle exporté en ONNX, sur la carte graphique (outil de dev).
- get_nli_provider : sélectionne l'implémentation selon .env.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.config import Settings


def _trouver_indice(id2label: dict, prefixe: str) -> int:
    """Retrouve l'indice d'une classe ("entailment", "contradiction") dans la
    configuration d'un modèle NLI, d'après le début de son étiquette.

    L'ordre des classes (entailment/neutral/contradiction) dépend du modèle :
    mieux vaut le lire dans sa configuration que le figer en dur, ce qui
    casserait silencieusement avec un autre modèle NLI.
    """
    for indice, etiquette in id2label.items():
        if str(etiquette).lower().startswith(prefixe):
            return int(indice)
    raise ValueError(
        f"Aucune étiquette « {prefixe}… » trouvée dans la configuration du modèle."
    )


@dataclass(frozen=True)
class ScoreNLI:
    """Probabilités (0 à 1) qu'un texte source implique une affirmation, ou
    la contredise.

    Les deux sont utiles au garde-fou : un extrait court peut sembler
    impliquer une affirmation fausse par simple proximité des mots, alors
    qu'un autre extrait du même article la contredit nettement.
    """

    implication: float
    contradiction: float


class NLIProvider(ABC):
    """Contrat commun à tous les fournisseurs de vérification NLI."""

    @abstractmethod
    def evaluer(self, premisses: list[str], hypothese: str) -> list[ScoreNLI]:
        """Scores de chaque prémisse face à une même hypothèse, dans l'ordre.

        Les prémisses sont des extraits du texte source (l'article cité),
        l'hypothèse l'affirmation générée à vérifier. Traiter les extraits
        ensemble permet un seul passage du modèle (un lot) au lieu d'un
        passage par extrait.
        """


# Paires notées par passage du modèle : 2 le plus rapide sur processeur
# (lots de 1 : 38,6 s, de 2 : 36,1 s, de 4 : 40,2 s, mesuré le 2026-12-06).
_TAILLE_LOT_NLI = 2


class LocalNLI(NLIProvider):
    """Modèle libre exécuté sur la machine : gratuit et sans quota, au prix du
    calcul local. Implémentation retenue par défaut.

    Modèle retenu : MoritzLaurer/mDeBERTa-v3-base-mnli-xnli, entraîné sur des
    données multilingues (dont le français) — un point important, un modèle
    NLI anglais-only ne détecterait pas les affirmations non fondées en
    français, il donnerait juste un score sans rapport avec la réalité.

    Le modèle n'est chargé qu'au premier appel : la création de l'objet reste
    instantanée et les tests n'ont pas à le charger.
    """

    def __init__(self, model_name: str, max_length: int = 512):
        self._model_name = model_name
        self._max_length = max_length
        self._tokenizer = None
        self._model = None
        self._indice_entailment: int | None = None
        self._indice_contradiction: int | None = None

    def _charger(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        # float32 imposé : sans précision explicite, transformers reprend celle
        # enregistrée avec le modèle (float16 pour mDeBERTa), un format sans
        # accélération sur processeur — environ 12 fois plus lent, mesuré.
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self._model_name, dtype=torch.float32
        )
        self._model.eval()
        etiquettes = self._model.config.id2label
        self._indice_entailment = _trouver_indice(etiquettes, "entail")
        self._indice_contradiction = _trouver_indice(etiquettes, "contradict")

    def evaluer(self, premisses: list[str], hypothese: str) -> list[ScoreNLI]:
        import torch

        if not premisses:
            return []
        self._charger()
        # truncation="only_first" : si un couple dépasse la limite, seule la
        # prémisse est raccourcie, jamais l'affirmation à vérifier.
        paires = self._tokenizer(
            premisses,
            [hypothese] * len(premisses),
            truncation="only_first",
            max_length=self._max_length,
        )
        # Petits lots formés par longueur croissante : un lot est complété
        # (padding) jusqu'à son texte le plus long, et un seul lot pour tous
        # les extraits calculait surtout du remplissage. Notes inchangées (le
        # remplissage est masqué ; écart < 1e-5, aucune décision changée sur
        # 141 paires réelles), temps 50,6 s → 36,1 s (mesuré le 2026-12-06).
        ordre = sorted(range(len(premisses)), key=lambda i: len(paires["input_ids"][i]))
        probabilites: list = [None] * len(premisses)
        for debut in range(0, len(ordre), _TAILLE_LOT_NLI):
            indices = ordre[debut : debut + _TAILLE_LOT_NLI]
            lot = self._tokenizer.pad(
                {cle: [valeurs[i] for i in indices] for cle, valeurs in paires.items()},
                return_tensors="pt",
            )
            with torch.no_grad():
                sorties = torch.softmax(self._model(**lot).logits, dim=-1)
            for i, ligne in zip(indices, sorties):
                probabilites[i] = ligne
        return [
            ScoreNLI(
                implication=float(ligne[self._indice_entailment]),
                contradiction=float(ligne[self._indice_contradiction]),
            )
            for ligne in probabilites
        ]


# Paires par passage sur carte graphique : elle calcule en parallèle et paie
# surtout chaque appel (lots de 8 : 5,0 s, de 32 : 4,7 s, un par un : 21,6 s
# sur 48 appels réels ; mesuré le 2026-12-06). 8 borne la mémoire utilisée.
_TAILLE_LOT_NLI_GPU = 8


class OnnxNLI(NLIProvider):
    """Le même modèle que LocalNLI, exporté au format ONNX et exécuté par ONNX
    Runtime : sur la carte graphique via DirectML, sur le processeur à défaut.

    Mesuré le 2026-12-06 sur 64 paires réelles (q02, q58, s11) : 15,7 s avec
    LocalNLI, 5,0 s sur carte graphique, 11,3 s sur processeur ; écart des
    notes < 4e-5, aucune décision du garde-fou changée.

    Modèle exporté (~1,1 Go, non versionné) par
    scripts/exporter_reclasseur_onnx.py --modele <nli_model> --destination
    <nli_onnx_dir>. Classe utilisée si NLI_PROVIDER=onnx.
    """

    def __init__(self, model_dir: str, max_length: int = 512):
        self._model_dir = model_dir
        self._max_length = max_length
        self._session = None
        self._tokenizer = None
        self._taille_lot = _TAILLE_LOT_NLI
        self._indice_entailment: int | None = None
        self._indice_contradiction: int | None = None

    def _charger(self):
        if self._session is None:
            import onnxruntime as ort
            from transformers import AutoConfig, AutoTokenizer

            from app.rag.reranker import _fournisseurs_onnx

            self._tokenizer = AutoTokenizer.from_pretrained(self._model_dir)
            etiquettes = AutoConfig.from_pretrained(self._model_dir).id2label
            self._indice_entailment = _trouver_indice(etiquettes, "entail")
            self._indice_contradiction = _trouver_indice(etiquettes, "contradict")
            self._session = ort.InferenceSession(
                f"{self._model_dir}/model.onnx",
                providers=_fournisseurs_onnx(ort.get_available_providers()),
            )
            if self._session.get_providers()[0] != "CPUExecutionProvider":
                self._taille_lot = _TAILLE_LOT_NLI_GPU
        return self._session, self._tokenizer

    def evaluer(self, premisses: list[str], hypothese: str) -> list[ScoreNLI]:
        import numpy as np

        if not premisses:
            return []
        session, tokenizer = self._charger()
        noms_entrees = [e.name for e in session.get_inputs()]
        # Même découpage que LocalNLI : seule la prémisse est raccourcie, et
        # les lots sont formés par longueur croissante.
        paires = tokenizer(
            premisses,
            [hypothese] * len(premisses),
            truncation="only_first",
            max_length=self._max_length,
        )
        ordre = sorted(range(len(premisses)), key=lambda i: len(paires["input_ids"][i]))
        scores: list = [None] * len(premisses)
        for debut in range(0, len(ordre), self._taille_lot):
            indices = ordre[debut : debut + self._taille_lot]
            lot = tokenizer.pad(
                {cle: [valeurs[i] for i in indices] for cle, valeurs in paires.items()},
                return_tensors="np",
            )
            logits = session.run(
                ["logits"], {nom: lot[nom].astype(np.int64) for nom in noms_entrees}
            )[0]
            # Softmax : logits → probabilités, comme torch.softmax dans LocalNLI.
            exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probabilites = exp / exp.sum(axis=-1, keepdims=True)
            for i, ligne in zip(indices, probabilites):
                scores[i] = ScoreNLI(
                    implication=float(ligne[self._indice_entailment]),
                    contradiction=float(ligne[self._indice_contradiction]),
                )
        return scores


def get_nli_provider(settings: Settings) -> NLIProvider:
    """Sélectionne l'implémentation selon le réglage NLI_PROVIDER de .env."""
    if settings.nli_provider == "local":
        return LocalNLI(settings.nli_model, settings.nli_max_length)
    if settings.nli_provider == "onnx":
        return OnnxNLI(settings.nli_onnx_dir, settings.nli_max_length)
    raise ValueError(f"Fournisseur NLI inconnu : {settings.nli_provider}")
