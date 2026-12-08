"""Where is it worth selling? Money from the sale minus the cost of getting there. Only arithmetic, no forecasts.

Prices come from the government mandi data, or from what the farmer types when that service has nothing.
A price is never invented.
"""
import re
from dataclasses import dataclass

KG_IN = {"kg": 1.0, "quintal": 100.0, "tonne": 1000.0}
# "Madanapalle 1800 per quintal 40 km": a name, a price, and a unit or a distance so ordinary sentences do not match
OFFER_LINE = re.compile(r"^\s*([^\d,?]{3,40}?)[\s,:-]+(?:rs\.?\s*)?(\d+(?:\.\d+)?)\s*(?:rupees\s*)?(?:(?:per\s*|/\s*)(quintal|kg))?"
                        r"(?:\D+?(\d+(?:\.\d+)?)\s*km)?", re.I)


def parse_offer(text: str) -> tuple[str, float, str | None, float | None] | None:
    """(market, price, unit, km) from a plainly typed line, or None."""
    m = OFFER_LINE.search(text)
    if not m or not (m.group(3) or m.group(4)):
        return None
    return (m.group(1).strip(), float(m.group(2)), (m.group(3) or "").lower() or None,
            float(m.group(4)) if m.group(4) else None)


@dataclass
class Offer:
    market: str
    km: float                    # one way
    price_per_quintal: float
    when: str                    # date of the price, or "you told me"


@dataclass
class Result:
    offer: Offer
    sale: float
    transport: float
    left: float


def compare(offers: list[Offer], quantity_kg: float, cost_per_km: float) -> list[Result]:
    """Best first. The vehicle goes there and comes back, so the distance is counted twice."""
    out = []
    for offer in offers:
        sale = offer.price_per_quintal * quantity_kg / 100
        transport = 2 * offer.km * cost_per_km
        out.append(Result(offer, sale, transport, sale - transport))
    return sorted(out, key=lambda r: r.left, reverse=True)


def describe(crop: str, results: list[Result], quantity_kg: float, cost_per_km: float, limit: int = 4) -> str:
    lines = [f"💰 Selling {quantity_kg:g} kg of {crop} (transport Rs {cost_per_km:g} per km, going and coming back):"]
    for i, r in enumerate(results[:limit]):
        lines.append(f"\n{'🥇' if i == 0 else '▫️'} {r.offer.market}, {r.offer.km:.0f} km (price: {r.offer.when})\n"
                     f"Rs {r.offer.price_per_quintal:.0f} per quintal → sale Rs {r.sale:.0f} − transport Rs {r.transport:.0f} "
                     f"= Rs {r.left:.0f}")
    best = results[0]
    if best.left <= 0:
        lines.append("\n⚠️ Transport costs more than the sale at every market here. Do not take it there.")
    elif len(results) > 1:
        lines.append(f"\n👉 {best.offer.market} leaves you the most.")
    lines.append("This does not count loading, commission or spoilage, and road distance can be longer than shown. "
                 "Confirm the price before you travel.")
    return "\n".join(lines)
