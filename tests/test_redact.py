"""All the identifiers here are made up."""
import pytest

from pingfarm.redact import mask
from pingfarm.state import State


@pytest.mark.parametrize("raw, masked", [
    ("call me on 9876543210", "call me on [phone number]"),
    ("my number is +91 98765 43210.", "my number is [phone number]."),
    ("919876543210 par phone karo", "[phone number] par phone karo"),
    ("aadhaar 2345 6789 0123 hai", "aadhaar [id number] hai"),
    ("PAN ABCDE1234F", "PAN [id number]"),
    ("mail me at some.farmer@example.com", "mail me at [email]"),
    ("मेरा नंबर 9876543210 है", "मेरा नंबर [phone number] है"),
])
def test_identifiers_are_masked(raw, masked):
    assert mask(raw) == masked


@pytest.mark.parametrize("text", [
    "mix 2.5 g of mancozeb per litre",
    "I planted on 12-10-2026 over 2 acres",
    "tomato price was 2400 rupees per quintal",
    "pincode 600127",
    "location 13.0827, 80.2707",
])
def test_ordinary_numbers_are_left_alone(text):
    assert mask(text) == text


def test_history_is_stored_masked():
    state = State()
    state.add_history("u1", "user", "my leaves are yellow, call 9876543210")
    assert state.recent_history("u1") == [("user", "my leaves are yellow, call [phone number]")]
