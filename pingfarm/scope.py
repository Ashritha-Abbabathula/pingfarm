"""A word-level check on the router, for the weather and price routes only.

The trained router sometimes sends an off-topic message ("write me a poem about the sea") to a weather step, which
then asks for the farm's location. The knowledge-base gate never sees it, because that gate only guards the advice
route. Two plain rules close the gap:

  1. the message names another crop and neither of ours -> out of scope;
  2. the message has no farming or weather word at all AND the router is unsure -> out of scope.
"""
import re

WEATHER_AND_PRICE_ROUTES = {"spray_timing", "outlook", "price"}
UNSURE_BELOW = 0.75

FARM_WORDS = [
    # English
    "tomato", "potato", "crop", "farm", "field", "spray", "weather", "forecast", "rain", "humid", "plant", "soil",
    "harvest", "seed", "mandi", "disease", "blight", "fungicide", "pesticide", "irrigat",
    # romanised Hindi and Telugu
    "tamatar", "tamata", "aloo", "bangaladumpa", "fasal", "panta", "khet", "polam", "mausam", "baarish", "barish",
    "varsham", "vatavaranam", "dawa", "mandu", "bhav", "dhara", "chhidak", "pichikari",
    # Hindi
    "टमाटर", "आलू", "फसल", "खेत", "मौसम", "बारिश", "छिड़काव", "स्प्रे", "दवा", "मंडी", "भाव", "रोग", "मिट्टी",
    # Telugu
    "టమాటా", "టమోటా", "బంగాళదుంప", "ఆలు", "పంట", "పొలం", "వాతావరణం", "వర్షం", "పిచికారీ", "మందు", "మార్కెట్", "ధర", "తెగులు", "నేల",
]

OUR_CROPS = ["tomato", "potato", "tamatar", "tamata", "aloo", "bangaladumpa", "टमाटर", "आलू", "టమాటా", "టమోటా", "బంగాళదుంప", "ఆలు"]

OTHER_CROP = re.compile(
    r"\b(wheat|rice|paddy|maize|cotton|sugarcane|onion|chilli|chili|brinjal|okra|mango|banana|groundnut|soybean|mustard|"
    r"gehun|dhaan|kapas|pyaaz|mirchi|vari|patti)\b|गेहूं|गेहूँ|धान|कपास|गन्ना|प्याज|मिर्च|గోధుమ|పత్తి|చెరకు|ఉల్లి|మిరప")


def keeps_route(text: str, intent: str, confidence: float) -> bool:
    """False when a weather or price route should be treated as off-topic instead."""
    if intent not in WEATHER_AND_PRICE_ROUTES:
        return True
    low = text.lower()
    if OTHER_CROP.search(low) and not any(word in low for word in OUR_CROPS):
        return False
    return confidence >= UNSURE_BELOW or any(word in low for word in FARM_WORDS)
