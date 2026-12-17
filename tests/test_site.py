import os

os.environ.setdefault("DATABASE_URL", "postgresql://immo:immo@localhost:5433/immo_rag")

from fastapi.testclient import TestClient

from app.site import creer_site


def _front(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "index-abc.js").write_text("console.log(1)", encoding="utf-8")
    (tmp_path / "index.html").write_text("<html>accueil</html>", encoding="utf-8")
    (tmp_path / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    return tmp_path


def test_api_servie_sous_api(tmp_path):
    client = TestClient(creer_site(_front(tmp_path)))
    reponse = client.get("/api/health")
    assert reponse.status_code == 200
    assert reponse.json()["status"] == "ok"


def test_fichiers_du_front_servis(tmp_path):
    client = TestClient(creer_site(_front(tmp_path)))
    assert client.get("/assets/index-abc.js").text == "console.log(1)"
    assert client.get("/favicon.svg").text == "<svg/>"


def test_page_du_routeur_renvoie_index(tmp_path):
    client = TestClient(creer_site(_front(tmp_path)))
    assert client.get("/").text == "<html>accueil</html>"
    assert client.get("/documents").text == "<html>accueil</html>"


def test_pas_de_fichier_hors_du_front(tmp_path):
    front = _front(tmp_path / "front")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    client = TestClient(creer_site(front))
    assert "secret" not in client.get("/..%2Fsecret.txt").text
