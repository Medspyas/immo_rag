import pytest
import torch

from app.config import Settings
from app.rag.nli import LocalNLI, OnnxNLI, ScoreNLI, _trouver_indice, get_nli_provider


def _settings(**overrides) -> Settings:
    base = {"database_url": "postgresql://x"}
    base.update(overrides)
    return Settings(**base)


# --- _trouver_indice ---------------------------------------------------------


def test_trouve_lindice_quel_que_soit_son_rang():
    assert _trouver_indice({0: "contradiction", 1: "neutral", 2: "entailment"}, "entail") == 2
    assert _trouver_indice({0: "entailment", 1: "neutral", 2: "contradiction"}, "entail") == 0
    assert _trouver_indice({0: "entailment", 1: "neutral", 2: "contradiction"}, "contradict") == 2


def test_insensible_a_la_casse():
    assert _trouver_indice({0: "ENTAILMENT", 1: "neutral"}, "entail") == 0


def test_etiquette_absente_leve_une_erreur():
    with pytest.raises(ValueError):
        _trouver_indice({0: "positive", 1: "negative"}, "entail")


# --- LocalNLI ----------------------------------------------------------------


class _TokenizerFake:
    """Retient les options reçues. Chaque paire devient une suite de tokens
    dont le 1er vaut le rang de la prémisse et dont la longueur est celle de
    la prémisse : le modèle factice retrouve ainsi la ligne de logits de
    chaque paire, quel que soit le découpage en lots."""

    def __init__(self):
        self.options: dict = {}

    def __call__(self, premisses, hypotheses, **options):
        self.options = options
        ids = [[i] + [0] * (len(p) - 1) for i, p in enumerate(premisses)]
        return {"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]}

    def pad(self, lot, return_tensors=None):
        largeur = max(len(x) for x in lot["input_ids"])
        return {
            cle: torch.tensor([x + [0] * (largeur - len(x)) for x in valeurs])
            for cle, valeurs in lot.items()
        }


class _ModeleFake:
    """Remplace le modèle de classification : renvoie des logits fixés (une
    ligne par prémisse), sans rien charger."""

    def __init__(self, logits: list[float] | list[list[float]]):
        self._logits = logits if isinstance(logits[0], list) else [logits]

    def __call__(self, input_ids=None, **kwargs):
        if input_ids is None:
            lignes = self._logits
        else:
            lignes = [self._logits[int(i)] for i in input_ids[:, 0]]
        return type("Sortie", (), {"logits": torch.tensor(lignes)})()


def test_local_ne_charge_pas_le_modele_a_la_construction():
    nli = LocalNLI("modele-test")
    assert nli._model is None


def test_local_borne_la_longueur_a_512_par_defaut():
    assert LocalNLI("modele-test")._max_length == 512


def test_local_charge_le_modele_en_float32(monkeypatch):
    import transformers

    options_recues = {}

    class _ModeleCharge(_ModeleFake):
        config = type("Config", (), {"id2label": {0: "entailment", 1: "contradiction"}})()

        def eval(self):
            return self

    def _from_pretrained(nom, **options):
        options_recues.update(options)
        return _ModeleCharge([0.0, 0.0])

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda nom: _TokenizerFake())
    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_pretrained", _from_pretrained)
    LocalNLI("modele-test")._charger()
    assert options_recues.get("dtype") is torch.float32


def test_local_transmet_la_longueur_max_du_reglage():
    provider = get_nli_provider(_settings(nli_provider="local", nli_max_length=256))
    assert isinstance(provider, LocalNLI)
    assert provider._max_length == 256


def _nli_fake(logits) -> LocalNLI:
    nli = LocalNLI("modele-test")
    nli._tokenizer = _TokenizerFake()
    nli._model = _ModeleFake(logits)
    nli._indice_entailment = 0
    nli._indice_contradiction = 2
    return nli


def test_local_renvoie_implication_et_contradiction():
    nli = _nli_fake([5.0, 0.0, -5.0])
    attendu = torch.softmax(torch.tensor([5.0, 0.0, -5.0]), dim=-1)
    [score] = nli.evaluer(["texte source"], "affirmation")
    assert score.implication == pytest.approx(attendu[0].item())
    assert score.contradiction == pytest.approx(attendu[2].item())


def test_local_un_score_par_premisse_dans_lordre():
    nli = _nli_fake([[5.0, 0.0, -5.0], [-5.0, 0.0, 5.0]])
    scores = nli.evaluer(["extrait qui implique", "extrait qui contredit"], "affirmation")
    assert scores[0].implication > 0.9
    assert scores[1].contradiction > 0.9


def test_local_garde_l_ordre_des_premisses_malgre_les_lots_tries():
    # Prémisses de longueurs désordonnées, plus nombreuses qu'un lot : chaque
    # note revient à sa prémisse d'origine.
    logits = [[float(i), 0.0, -float(i)] for i in range(5)]
    nli = _nli_fake(logits)
    premisses = ["x" * n for n in (40, 5, 30, 10, 20)]
    scores = nli.evaluer(premisses, "affirmation")
    for score, ligne in zip(scores, logits):
        attendu = torch.softmax(torch.tensor(ligne), dim=-1)
        assert score.implication == pytest.approx(attendu[0].item())


def test_local_ne_tronque_que_la_premisse():
    nli = _nli_fake([0.0, 0.0, 0.0])
    nli.evaluer(["texte"], "affirmation")
    assert nli._tokenizer.options["truncation"] == "only_first"


def test_local_sans_premisse_ne_sollicite_pas_le_modele():
    assert LocalNLI("modele-test").evaluer([], "affirmation") == []


def test_score_nli_est_immuable():
    score = ScoreNLI(implication=0.9, contradiction=0.1)
    with pytest.raises(AttributeError):
        score.implication = 0.0


# --- get_nli_provider --------------------------------------------------------


def test_local_est_selectionne_sans_aucune_cle_api():
    provider = get_nli_provider(_settings(nli_provider="local"))
    assert isinstance(provider, LocalNLI)


def test_fournisseur_inconnu_est_refuse():
    with pytest.raises(ValueError):
        _settings(nli_provider="autre")


# --- OnnxNLI -----------------------------------------------------------------


class _EntreeOnnx:
    def __init__(self, nom):
        self.name = nom


class _SessionOnnxFake:
    """Remplace la session ONNX Runtime : chaque paire est reconnue par son
    1er token (rang de la prémisse, cf. _TokenizerFake) et reçoit sa ligne de
    logits ; les tailles de lot reçues sont notées."""

    def __init__(self, logits):
        self._logits = logits
        self.lots: list[int] = []

    def get_inputs(self):
        return [_EntreeOnnx("input_ids"), _EntreeOnnx("attention_mask")]

    def run(self, sorties, entrees):
        import numpy as np

        rangs = entrees["input_ids"][:, 0]
        self.lots.append(len(rangs))
        return [np.array([self._logits[int(i)] for i in rangs], dtype=np.float32)]


def _onnx_nli_fake(logits, taille_lot=2):
    nli = OnnxNLI("dossier-test")
    session = _SessionOnnxFake(logits)
    tokenizer = _TokenizerFake()
    tokenizer.pad = lambda lot, return_tensors=None: {
        cle: v.numpy() for cle, v in _TokenizerFake.pad(tokenizer, lot).items()
    }
    nli._session, nli._tokenizer, nli._taille_lot = session, tokenizer, taille_lot
    nli._indice_entailment, nli._indice_contradiction = 0, 2
    return nli, session


def test_onnx_ne_charge_pas_le_modele_a_la_construction():
    assert OnnxNLI("dossier-test")._session is None


def test_onnx_memes_probabilites_que_le_softmax():
    nli, _ = _onnx_nli_fake([[5.0, 0.0, -5.0]])
    attendu = torch.softmax(torch.tensor([5.0, 0.0, -5.0]), dim=-1)
    [score] = nli.evaluer(["texte source"], "affirmation")
    assert score.implication == pytest.approx(attendu[0].item(), abs=1e-6)
    assert score.contradiction == pytest.approx(attendu[2].item(), abs=1e-6)


def test_onnx_garde_l_ordre_des_premisses_et_respecte_la_taille_des_lots():
    logits = [[float(i), 0.0, -float(i)] for i in range(5)]
    nli, session = _onnx_nli_fake(logits, taille_lot=2)
    scores = nli.evaluer(["x" * n for n in (40, 5, 30, 10, 20)], "affirmation")
    for score, ligne in zip(scores, logits):
        attendu = torch.softmax(torch.tensor(ligne), dim=-1)
        assert score.implication == pytest.approx(attendu[0].item(), abs=1e-6)
    assert session.lots == [2, 2, 1]


def test_onnx_ne_tronque_que_la_premisse():
    nli, _ = _onnx_nli_fake([[0.0, 0.0, 0.0]])
    nli.evaluer(["texte"], "affirmation")
    assert nli._tokenizer.options["truncation"] == "only_first"


def test_onnx_sans_premisse_ne_charge_rien():
    assert OnnxNLI("dossier-inexistant").evaluer([], "affirmation") == []


def test_fabrique_onnx_transmet_dossier_et_longueur():
    provider = get_nli_provider(
        _settings(nli_provider="onnx", nli_onnx_dir="dossier-nli", nli_max_length=256)
    )
    assert isinstance(provider, OnnxNLI)
    assert provider._model_dir == "dossier-nli"
    assert provider._max_length == 256
