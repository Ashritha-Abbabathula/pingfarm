"""The GPT-OSS answerer against a fake HTTP client: no key and no network."""
from pingfarm.generation import REFUSAL, GroqAnswerer
from pingfarm.rag.documents import Chunk
from pingfarm.rag.search import Hit

HITS = [Hit(Chunk(doc_id="d1", chunk_id=0, title="Late blight", url="https://example.org", text="Spray mancozeb 2.5 g per litre."), 1.0)]


class FakeResponse:
    def __init__(self, status, text=""):
        self.status_code, self.headers = status, {"retry-after": "1"}
        self._text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return {"choices": [{"message": {"content": self._text}}]}


class FakeClient:
    def __init__(self, *responses):
        self.responses, self.sent = list(responses), []

    def post(self, url, headers, json):
        self.sent.append(json)
        return self.responses.pop(0)


def test_sends_the_passages_to_gpt_oss_and_tidies_citations():
    client = FakeClient(FakeResponse(200, "Spray mancozeb 2.5 g per litre. 【1†source】"))
    ans = GroqAnswerer(client=client).answer("late blight?", HITS)
    assert ans.text == "Spray mancozeb 2.5 g per litre. [1]"
    assert client.sent[0]["model"] == "openai/gpt-oss-120b"
    assert "[1] Spray mancozeb" in client.sent[0]["messages"][1]["content"]


def test_dose_guard_applies_to_this_model_too():
    client = FakeClient(FakeResponse(200, "Spray 9 g per litre."))
    ans = GroqAnswerer(client=client).answer("late blight?", HITS)
    assert ans.guard_triggered and ans.text == REFUSAL


def test_waits_out_a_rate_limit():
    waits = []
    client = FakeClient(FakeResponse(429), FakeResponse(200, "Remove infected leaves. [1]"))
    ans = GroqAnswerer(client=client, rate_limit_waits=2, sleep=waits.append).answer("late blight?", HITS)
    assert waits == [1.0] and ans.text.startswith("Remove")
