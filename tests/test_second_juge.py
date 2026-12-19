from app.config import Settings
from app.rag.kimi import KimiLLM, get_second_juge


def _settings(**overrides) -> Settings:
    base = {"database_url": "postgresql://x", "groq_api_key": "fake-key"}
    base.update(overrides)
    return Settings(**base)


def test_second_juge_kimi_avec_cle():
    assert isinstance(get_second_juge(_settings(kimi_api_key="cle")), KimiLLM)


def test_pas_de_second_juge_sans_cle_ou_coupe():
    assert get_second_juge(_settings(kimi_api_key=None)) is None
    assert get_second_juge(_settings(kimi_api_key="cle", second_juge_conclusion=False)) is None


def test_kimi_sans_raisonnement():
    import json

    import httpx

    corps = []

    def _ok(requete):
        corps.append(json.loads(requete.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    llm = KimiLLM("cle", client=httpx.Client(transport=httpx.MockTransport(_ok)))
    llm.generer("consigne", "question")
    assert corps[0]["thinking"] == {"type": "disabled"}
