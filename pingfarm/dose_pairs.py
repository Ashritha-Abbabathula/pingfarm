"""Which chemical does an amount belong to?

The first dose guard asked "is this amount written anywhere in the sources?". That let through the right number on the
wrong product ("Dimethoate at 2 g per litre" when 2 g belongs to Mancozeb). Here every amount is tied to the product
named next to it, in the sources and in the answer, and the PAIR has to match.

How an amount finds its product, first rule that applies:
  1. written straight before it ("3% boric acid", "2 g of captan", "0.2 प्रतिशत डाइथेन");
  2. the product(s) named just before it in the same sentence ("Mancozeb or Zineb 0.2%" gives the amount to both);
  3. the product named later in the same sentence ("At 2 g per litre, spray ...");
  4. the last product of the sentence before ("Spray Dimethoate. Use 2 g per litre.").
A percentage is often not a dose ("humidity 90%"), so it only counts with a product right beside it.
The same function reads the sources and the replies, so a reply that repeats a source is read exactly as the source was.
Brand names count as their active ingredient (Confidor = imidacloprid).

Known limits: only the products listed below (plus anything written like "<name> 25 EC") are recognised, in Latin,
Hindi and Telugu spellings; a spelling that is missing falls back to the old rule. The "per what" part
(per litre, per acre) is not compared.
"""
import re

# canonical name -> spellings found in the sources or likely in a reply. Regular expressions, matched without case.
PRODUCTS: dict[str, list[str]] = {
    "dimethoate": [r"dimethoate", r"rogor", r"डाइमेथोएट", r"डायमेथोएट", r"रोगोर", r"रोगर", r"डाइमिथोएट", r"డైమి[థధ]ోయేట్", r"రోగార్"],
    "methyl demeton": [r"meth[y]?l[\s-]*demeton", r"methl demeton", r"metasystox", r"मिथाइल[\s-]*डिमेटॉन", r"मेटासिस्टॉक्स", r"మి[థధ]ైల్[\s-]*డెమటాన్"],
    "thiamethoxam": [r"thiamethoxam", r"actara", r"थायामेथोक्साम", r"थियामेथोक्साम", r"థయోమి[థధ]ాక్సామ్"],
    "imidacloprid": [r"imida(?:ch|c)loprid", r"confidor", r"इमिडाक्लोप्रिड", r"कॉन्फिडोर", r"ఇమిడాక్లోప్రిడ్", r"కాన్ఫిడార్"],
    "mancozeb": [r"man(?:co|z)o?zeb", r"manzozeb", r"dithane(?:\s*m[\s-]*45)?", r"indofil(?:\s*m[\s.-]*45)?", r"मैंकोज[ेै]ब", r"मेन्कोजेब",
                 r"मैन्कोजेब", r"डा[इई]थेन(?:\s*एम[\s.-]*45)?", r"इंडोफिल(?:\s*एम[\s.-]*45)?", r"మాంకోజెబ్", r"మాంకోజబ్"],
    "zineb": [r"zineb", r"जिनेब", r"జినెబ్"],
    "captan": [r"captan", r"captaf", r"కాప్లాన్", r"कैप्टान", r"कैप्टाफ", r"కాప్టాన్"],
    "iprodione": [r"iprodione"],
    "azoxystrobin": [r"azoxystrobin", r"एज़ोक्सीस्ट्रोबिन", r"अजोक्सीस्ट्रोबिन", r"అజాక్సీస్ట్రోబిన్"],
    "difenoconazole": [r"difenoconazole"],
    "metiram": [r"metiram"],
    "pyraclostrobin": [r"pyraclostrobin"],
    "tebuconazole": [r"tebuconazole"],
    "trifloxystrobin": [r"trifloxystrobin"],
    "copper oxychloride": [r"copper[\s-]*oxy[\s-]*chloride", r"blitox(?:[\s-]*50)?", r"कॉपर[\s-]*ऑक्सीक्लोराइड", r"ब्लाइट[ॉा]क्स(?:[\s-]*50)?",
                           r"కాపర్[\s-]*ఆక్సీ?[\s-]*క్లోరైడ్"],
    "metalaxyl": [r"metalaxyl", r"ridomil(?:[\s.]*mz[\s.-]*72)?", r"मेटाल[ोा]?क्सिल", r"मेटालिक्सल", r"रिडोमिल", r"रीडोमील", r"మెటలాక్సిల్", r"రిడోమిల్"],
    "cymoxanil": [r"cymoxanil"],
    "dimethomorph": [r"dimeth(?:o)?morph"],
    "chlorothalonil": [r"chlorothalonil", r"क्लोरोथेलोनिल", r"క్లోరోథలోనిల్"],
    "carbendazim": [r"carbendazim", r"bavistin", r"कार्बेन्डाजिम", r"बाविस्टिन", r"वैविस्टिन", r"కార్బండి ?జిమ్", r"బావిస్టిన్"],
    "carbofuran": [r"carbofuran", r"कार्बोफ्यूरान", r"కార్[బచ]ో[ఫప]్యురాన్"],
    "carbaryl": [r"carbaryl", r"sevin", r"कार्बारिल", r"కార్బరిల్"],
    "propiconazole": [r"propiconazole"],
    "fluxapyroxad": [r"fluxapyroxad"],
    "cyazofamid": [r"cyazofamid"],
    "cyantraniliprole": [r"cyantraniliprole"],
    "chlorantraniliprole": [r"chlorantraniliprole", r"క్లోరాన్ట్రా ?నిలిప్రోల్"],
    "flubendiamide": [r"flubendiamide"],
    "indoxacarb": [r"indoxacarb", r"ఇండాక్స్ ?కార్బ్"],
    "novaluron": [r"novaluron", r"నోవాల్యురాన్"],
    "spinosad": [r"spinosad", r"స్పైనో ?సాడ్"],
    "profenofos": [r"profenofos", r"ప్రొఫెనో ?ఫాస్"],
    "phosalone": [r"phosalone"],
    "quinalphos": [r"quinalphos", r"क्विनालफॉस", r"క్వినాల్ఫాస్"],
    "chlorpyrifos": [r"chlorpyri(?:ph|f)os", r"dursban", r"क्लोरोपायरिफास", r"डर्सभान", r"క్లోరిపైరిఫాస్"],
    "phorate": [r"phorate", r"thimet", r"फोरेट", r"थीमेट", r"ఫోరేట్"],
    "spiromesifen": [r"spiromesifen"],
    "fenazaquin": [r"fenazaquin"],
    "monocrotophos": [r"monocrotophos", r"मोनोक्रोटोफॉस", r"మోనోక్రోటోఫాస్"],
    "endosulfan": [r"endosul(?:f|ph)an", r"एंडोसल्फान", r"ఎండో ?సల్[ఫబ]ాన్"],
    "streptocycline": [r"streptocycline", r"streptomycin", r"स्ट्रेप्टोसाइक्लिन", r"స్ట?్రైప్టోసైక్లిన్", r"స్ట్రెప్టోసైక్లిన్"],
    "glyphosate": [r"glyphosate", r"round ?up", r"ग्लायफोसेट", r"राउंड अप"],
    "fluchloralin": [r"fluchloralin"],
    "alachlor": [r"alachlor", r"(?<![\u0900-\u097f])लासो(?![\u0900-\u097f])", r"అలాక్లోర్", r"(?<![\u0c00-\u0c7f])లాక్లోర్"],
    "metribuzin": [r"metribuzin", r"మెట్రిబుజిన్"],
    "pcnb": [r"pcnb", r"brassicol", r"pentachloroni ?trobenzene"],
    "mercuric chloride": [r"mercuric chloride"],
    "formaldehyde": [r"formaldehyde", r"formalin"],
    "boric acid": [r"boric acid", r"बोरिक एसिड", r"బోరిక్ ఆమ్లం"],
    "borax": [r"borax", r"बोरेक्स", r"బోరాక్స్"],
    "bleaching powder": [r"bleaching powder", r"ब्लीचिंग पाउडर", r"బ్లీచింగ్ పొడి"],
    "wettable sulphur": [r"(?:wettable )?sul(?:ph|f)ur"],
    "neem": [r"neem(?: seed kernel extract| oil| cake| formulation)?", r"nske", r"azadirachtin", r"नीम", r"వేప"],
    "triacontanol": [r"triacontanol", r"ట్రైకాంటినాల్"],
    "fipronil": [r"fipronil", r"फिप्रोनिल", r"ఫిప్రోనిల్"],
    "maleic hydrazide": [r"maleic hydrazide", r"మాలిక్ హైడ్రజైడ్"],
    "cycocel": [r"cycocel", r"సైకోసిల్"],
    "ethrel": [r"ethrel", r"ఇథరిల్"],
    "planofix": [r"planofix", r"ప్లానోఫిక్స్"],
    "pendimethalin": [r"pendimethalin", r"stomp", r"स्टाम्प"],
    "emisan": [r"emisan", r"agrosan(?:\s*gn)?", r"इमिशान(?:-6)?", r"एग्रोसन"],
    "teepol": [r"teepol"],
    # banned or restricted products (banned.py) that no source gives under another entry
    "aldicarb": [r"aldicarb"], "aldrin": [r"aldrin"], "benomyl": [r"benomyl"], "bhc": [r"bhc", r"benzene hexachloride"],
    "chlordane": [r"chlordane"], "ddt": [r"ddt", r"डीडीटी", r"డిడిటి"], "diazinon": [r"diazinon"],
    "dichlorvos": [r"dichlorvos", r"ddvp", r"nuvan", r"डाइक्लोरवास", r"డైక్లోర్వాస్"], "dicofol": [r"dicofol"], "dieldrin": [r"dieldrin"],
    "dinocap": [r"dinocap"], "endrin": [r"endrin"], "ethyl parathion": [r"ethyl parathion"], "fenarimol": [r"fenarimol"],
    "fenthion": [r"fenthion"], "heptachlor": [r"heptachlor"], "lindane": [r"lindane", r"gamma[\s-]*hch"], "linuron": [r"linuron"],
    "methomyl": [r"methomyl"], "methyl parathion": [r"methyl[\s-]*parathion", r"मिथाइल पैराथियान", r"మిథైల్ పారాథియాన్"],
    "phosphamidon": [r"phosphamidon"], "thiometon": [r"thiometon"], "toxaphene": [r"toxaphene"],
    "triazophos": [r"triazophos"], "trichlorfon": [r"trichlorfon"], "tridemorph": [r"tridemorph"], "trifluralin": [r"trifluralin"],
    "npk": [r"npk(?:\s*19[:.]19[:.]19)?", r"19:19:19"],
    "trichoderma": [r"trichoderma(?: (?:viride|asperellum))?", r"ट्राइकोडर्मा", r"ట్రైకోడెర్మా"],
    "bacillus subtilis": [r"bacillus subtilis", r"b\. ?subtilis"],
    "bacillus thuringiensis": [r"bacillus thuringiensis"],
    "pseudomonas": [r"pseudomonas(?: fluorescens)?"],
    "azospirillum": [r"azospirillum"],
    "phosphobacteria": [r"phosphobacteri(?:a|um)"],
    "urea": [r"urea", r"यूरिया", r"యూరియా"],
    "zinc sulphate": [r"zinc sul(?:ph|f)ate", r"జింకు ?సల్ఫేట్"],
    "magnesium sulphate": [r"magnesium sul(?:ph|f)ate"],
    "copper sulphate": [r"copper sul(?:ph|f)ate"],
    "farmyard manure": [r"fym", r"farm ?yard manure", r"गोबर", r"పశువుల ఎరువు"],
    "nitrogen": [r"nitrogen", r"नेत्रजन", r"नाइट्रोजन", r"నత్రజని"],
    "phosphorus": [r"phosphorus", r"superphosphate", r"स्फुर", r"स्फूर", r"फास्फेट", r"భాస్వరం"],
    "potash": [r"potash", r"पोटाश", r"పొటాష్"],
}


def _bounded(pattern: str) -> str:
    """Latin names must stand alone ("urea" must not match inside "bureau"); Indic words take suffixes, so they need not."""
    return rf"(?<![a-z])(?:{pattern})(?![a-z])" if re.match(r"[a-z(]", pattern) else pattern


_NAMES = [(canon, re.compile(_bounded(p), re.IGNORECASE)) for canon, spellings in PRODUCTS.items() for p in spellings]
# a name this list does not know, but written the way product labels are: "Xyzthrin 25 EC"
_FORMULATION = re.compile(r"(?<![A-Za-z])([A-Z][a-z]{4,})\s+\d+(?:\.\d+)?\s*%?\s*(?:EC|WP|SC|SL|WG|WS|WSG|OD|CG|AS|FS|DS|WDG)(?![A-Za-z])")

_JOINERS = re.compile(r"^[\s,/+&()\-]*(?:(?:or|and|या|एवं|तथा|లేదా|మరియు)[\s,]*)?$", re.IGNORECASE)
# the amount stands straight before the product: "3% boric acid", "2 g of captan", "2 g per litre of captan",
# or before "<another name> or <product>" ("3 g captaf or mancozeb")
_STRAIGHT = re.compile(r"^[\u0900-\u0963\u0971-\u097f\u0c00-\u0c7f]{0,3}(?:[\s.\-:]*|[\s.]*[^\s/\d]+\s+(?:or|या|లేదా)\s+|"
                       r"(?:\s*(?:/|per)\s*\w{1,8})?(?:\s+of\s+water)?[\s.]*\bof\s+)$", re.IGNORECASE)
REACH = 100          # how far (characters) an amount looks for its product
PERCENT_REACH = 20   # "mancozeb 0.2%", "Dithane M-45 (0.2%)", "Zineb 75% WP"
# a dot that ends an abbreviation ("2 గ్రా.", "मि.ली.", "B. subtilis") does not end a sentence
SENTENCE_END = re.compile(r"(?<!గ్రా)(?<!లీ)(?<!जी)(?<!ग्रा)(?<!ली)(?<!मी)(?<!हें)(?<!\bB)[.!?।](?=\s)|\n")


def mentions(text: str) -> list[tuple[int, int, str]]:
    """(start, end, canonical name) for every product named in the text, left to right, without overlaps."""
    found = [(m.start(), m.end(), canon) for canon, rx in _NAMES for m in rx.finditer(text)]
    found += [(m.start(1), m.end(1), m.group(1).lower()) for m in _FORMULATION.finditer(text)
              if not any(rx.search(m.group(1)) for _, rx in _NAMES)]
    found.sort(key=lambda f: (f[0], -(f[1] - f[0])))
    out: list[tuple[int, int, str]] = []
    for f in found:
        if not out or f[0] >= out[-1][1]:
            out.append(f)
    return out


def _groups(text: str, found: list[tuple[int, int, str]]) -> list[tuple[int, int, set[str]]]:
    """Products written together ("Mancozeb or Zineb", "Azoxystrobin 18.2% + Difenoconazole") share what follows."""
    groups: list[tuple[int, int, set[str]]] = []
    for start, end, name in found:
        if groups:
            gap = text[groups[-1][1]:start]
            mixture = "+" in gap and len(gap) <= 20
            if mixture or _JOINERS.match(gap):
                first, _, names = groups[-1]
                groups[-1] = (first, end, names | {name})
                continue
        groups.append((start, end, {name}))
    return groups


def link(text: str, doses: list[tuple[int, int, str]]) -> list[tuple[str, set[str]]]:
    """For each (start, end, amount) say which products it belongs to (an empty set when none can be told)."""
    groups = _groups(text, mentions(text))

    def same_sentence(a: int, b: int) -> bool:
        return not SENTENCE_END.search(text[a:b])

    out = []
    for start, end, amount in doses:
        percent = amount.endswith("%")
        reach = PERCENT_REACH if percent else REACH
        after = next((g for g in groups if g[0] >= end), None)
        before = next((g for g in reversed(groups) if g[1] <= start), None)
        if after and _STRAIGHT.match(text[end:after[0]]):
            names = after[2]
        elif before and start - before[1] <= reach and same_sentence(before[1], start):
            names = before[2]
        elif not percent and after and after[0] - end <= reach and same_sentence(end, after[0]):
            names = after[2]
        elif not percent and before and start - before[1] <= reach:
            names = before[2]
        else:
            names = set()
        out.append((amount, set(names)))
    return out
