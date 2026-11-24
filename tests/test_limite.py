from app.limite import FenetreGlissante


class _Horloge:
    """Horloge réglable à la main."""

    def __init__(self):
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_accepte_jusqu_au_maximum_puis_refuse():
    fenetre = FenetreGlissante(60, horloge=_Horloge())
    assert fenetre.attente("a", 2) == 0.0
    assert fenetre.attente("a", 2) == 0.0
    assert fenetre.attente("a", 2) == 60.0


def test_un_passage_sorti_de_la_fenetre_est_oublie():
    horloge = _Horloge()
    fenetre = FenetreGlissante(60, horloge=horloge)
    fenetre.attente("a", 1)
    horloge.t += 30
    assert fenetre.attente("a", 1) == 30.0
    horloge.t += 30
    assert fenetre.attente("a", 1) == 0.0


def test_chaque_visiteur_a_son_compte():
    fenetre = FenetreGlissante(60, horloge=_Horloge())
    assert fenetre.attente("a", 1) == 0.0
    assert fenetre.attente("b", 1) == 0.0
    assert fenetre.attente("a", 1) > 0


def test_maximum_zero_ne_limite_pas():
    fenetre = FenetreGlissante(60, horloge=_Horloge())
    assert all(fenetre.attente("a", 0) == 0.0 for _ in range(100))
