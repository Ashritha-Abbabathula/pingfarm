"""Button labels. They are fixed (not written by a model) so that tapping one always means the same thing.

The Telugu, Tamil and Hindi labels are short and machine-drafted: have a native speaker read them before real use.
"""
LABELS = {
    #            soil / crop choice       water              sick plant               sell                end the visit
    "en":   ["🌱 Soil & crop",        "💧 Water",           "🍂 Sick plant",          "💰 Sell",           "⏹️ End"],
    "te":   ["🌱 నేల & పంట",          "💧 నీళ్లు",            "🍂 మొక్కకు రోగం",          "💰 అమ్మకం",          "⏹️ ముగించు"],
    "ta":   ["🌱 மண் & பயிர்",          "💧 தண்ணீர்",          "🍂 செடிக்கு நோய்",          "💰 விற்பனை",         "⏹️ முடி"],
    "hi":   ["🌱 मिट्टी और फसल",        "💧 पानी",             "🍂 पौधा बीमार",            "💰 बेचना",           "⏹️ खत्म"],
    "te_r": ["🌱 Nela & panta",       "💧 Neellu",          "🍂 Mokkaki rogam",       "💰 Ammakam",        "⏹️ Mugimpu"],
    "ta_r": ["🌱 Mann & payir",       "💧 Thanni",          "🍂 Chediku noi",         "💰 Virpanai",       "⏹️ Mudi"],
    "hi_r": ["🌱 Mitti aur fasal",    "💧 Paani",           "🍂 Paudha bimar",        "💰 Bechna",         "⏹️ Khatam"],
}
ACTIONS = ["soil_check", "watering", "sick", "sell", "finish"]
START = "▶️ Start"   # a visit begins with this button and ends with "End"
START_WORDS = {START.lower(), "start", "/start", "hello", "hi"}  # Telegram's own /start arrives as "hello"
NEW_FARMER = "➕ New farmer"
LANGUAGE_BUTTONS = {"English": ("en", False), "తెలుగు": ("te", False), "தமிழ்": ("ta", False), "हिन्दी": ("hi", False),
                    "Telugu (abc)": ("te", True), "Tamil (abc)": ("ta", True)}
CROP_BUTTONS = ["🍅 Tomato", "🥔 Potato"]
ACTION_OF = {label: ACTIONS[i] for row in LABELS.values() for i, label in enumerate(row)}


def menu(language: str, romanised: bool) -> list[list[str]]:
    row = LABELS.get(f"{language}_r" if romanised and language != "en" else language, LABELS["en"])
    return [row[0:2], row[2:4], row[4:]]
