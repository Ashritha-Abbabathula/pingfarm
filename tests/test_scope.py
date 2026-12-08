"""The word-level scope check. The confidences below are what the trained router gave for these messages."""
import pytest

from pingfarm.scope import keeps_route


@pytest.mark.parametrize("text, intent, confidence", [
    ("How do I grow wheat in winter?", "outlook", 0.58),
    ("Should I invest in bitcoin this month?", "outlook", 0.41),
    ("Write me a poem about the sea.", "outlook", 0.54),
    ("What is the bitcoin price today?", "price", 0.60),
    ("When should I sow wheat?", "outlook", 0.47),
    ("आज प्याज का भाव क्या है", "price", 0.95),
])
def test_off_topic_is_dropped(text, intent, confidence):
    assert not keeps_route(text, intent, confidence)


@pytest.mark.parametrize("text, intent, confidence", [
    ("Can I spray fungicide tomorrow?", "spray_timing", 0.95),
    ("weather forecast for next few days", "spray_timing", 0.81),
    ("aaj spray karna theek rahega kya", "spray_timing", 0.89),
    ("क्या अभी आलू लगाना ठीक रहेगा?", "outlook", 0.57),
    ("ఈ రోజు టమాటా మార్కెట్ ధర ఎంత?", "price", 0.60),
    ("how much will I get today", "price", 0.90),          # no farm word, but the router is sure
    ("tomato after wheat, will the weather suit it?", "outlook", 0.50),
])
def test_real_questions_keep_their_route(text, intent, confidence):
    assert keeps_route(text, intent, confidence)


def test_advice_route_is_left_to_the_topic_gate():
    assert keeps_route("How do I grow wheat in winter?", "advice", 0.3)
