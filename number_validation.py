"""Conservative quantity comparison. This never changes retrieval text.

Arabic/English 0–99 words and digit values are supported. Larger spelled-out
expressions are retained as unparsed signatures, not guessed or discarded.
Dates/ranges remain exact digit expressions. Implicit duals and ordinals are
not parsed. Ambiguous number words can still cause a review warning.
"""
import re
from decimal import Decimal, InvalidOperation
from preprocessing import normalize_arabic_for_lexical

AR_UNITS = {
    "صفر": 0, "واحد": 1, "واحدة": 1,
    "اثنان": 2, "اثنين": 2, "اثنتان": 2, "اثنتين": 2,
    "ثلاث": 3, "ثلاثة": 3, "اربع": 4, "اربعة": 4,
    "خمس": 5, "خمسة": 5, "ست": 6, "ستة": 6,
    "سبع": 7, "سبعة": 7, "ثمان": 8, "ثماني": 8, "ثمانية": 8,
    "تسع": 9, "تسعة": 9, "عشر": 10, "عشرة": 10,
}
AR_TENS = {form: value for value, forms in [
    (20, "عشرون عشرين"), (30, "ثلاثون ثلاثين"), (40, "اربعون اربعين"),
    (50, "خمسون خمسين"), (60, "ستون ستين"), (70, "سبعون سبعين"),
    (80, "ثمانون ثمانين"), (90, "تسعون تسعين"),
] for form in forms.split()}
AR_TEEN_FIRST = {**AR_UNITS, "احد": 1, "احدى": 1, "اثنا": 2, "اثني": 2, "اثنتا": 2, "اثنتي": 2}
AR_LARGE = set("مئة مائة مئتان مائتان مئتين مائتين الف الفان الفين الاف مليون مليونان مليونين ملايين مليار مليارات".split())
EN_SMALL = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20)))
EN_TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20,100,10)))
EN_LARGE = set("hundred thousand million billion".split())
AR_WORDS = set(AR_TEEN_FIRST) | set(AR_TENS) | AR_LARGE
EN_WORDS = set(EN_SMALL) | set(EN_TENS) | EN_LARGE
_ar_alternatives = "|".join(re.escape(w) for w in sorted(AR_WORDS, key=lambda w: (-len(w), w)))
_en_alternatives = "|".join(re.escape(w) for w in sorted(EN_WORDS, key=lambda w: (-len(w), w)))
# Full-word matching avoids extracting عشر from عشرين. Capture attached particles.
_AR_TOKEN = rf"(?<!\w)(?P<prefix>[ولبكف]{{0,2}})(?P<word>{_ar_alternatives})(?!\w)"
_AR_TOKEN_RE = re.compile(_AR_TOKEN)
_AR_BARE = _AR_TOKEN.replace("(?P<prefix>", "(?:").replace("(?P<word>", "(?:")
_AR_PHRASE = rf"{_AR_BARE}(?:\s+(?:و\s*)?{_AR_BARE})*"
_EN_TOKEN_RE = re.compile(rf"(?<!\w)({_en_alternatives})(?!\w)")
_EN_BARE = rf"(?<!\w)(?:{_en_alternatives})(?!\w)"
_EN_PHRASE = rf"{_EN_BARE}(?:(?:\s+(?:and\s+)?|\s*-\s*){_EN_BARE})*"
_DIGITS = r"[+-]?[0-9]+(?:[.,/:-][0-9]+)*"
_ALL = re.compile(rf"(?P<digit>{_DIGITS})|(?P<arabic>{_AR_PHRASE})|(?P<english>{_EN_PHRASE})")


def _decimal_signature(raw):
    if re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", raw):
        value = Decimal(raw)
    elif re.fullmatch(r"[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?", raw):
        value = Decimal(raw.replace(",", ""))
    else:
        return "expression:" + raw  # Do not guess dates, ranges or comma decimals.
    return "value:" + format(value.normalize(), "f")


def _arabic_value(expression):
    matches = list(_AR_TOKEN_RE.finditer(expression))
    words = [m.group("word") for m in matches]
    if len(words) == 1:
        return {**AR_UNITS, **AR_TENS}.get(words[0])
    if len(words) == 2:
        first, second = words
        # ثلاثة عشر means 13; ثلاثة وعشرة is not silently treated as 13.
        between = expression[matches[0].end():matches[1].start()]
        has_and = "و" in between or "و" in matches[1].group("prefix")
        if not has_and and first in AR_TEEN_FIRST and second in {"عشر", "عشرة"}:
            unit = AR_TEEN_FIRST[first]
            if 1 <= unit <= 9:
                return 10 + unit
        if has_and and first in AR_UNITS and second in AR_TENS:
            unit = AR_UNITS[first]
            if 1 <= unit <= 9:
                return unit + AR_TENS[second]
    return None


def _english_value(expression):
    words = _EN_TOKEN_RE.findall(expression)
    if len(words) == 1:
        return {**EN_SMALL, **EN_TENS}.get(words[0])
    if len(words) == 2 and "and" not in expression.split():
        if words[0] in EN_TENS and 1 <= EN_SMALL.get(words[1], -1) <= 9:
            return EN_TENS[words[0]] + EN_SMALL[words[1]]
    return None


def number_signature(text):
    """Return ordered quantities; keep unsupported word expressions explicit."""
    normalized = normalize_arabic_for_lexical(text)
    result = []
    for match in _ALL.finditer(normalized):
        expression = match.group()
        if match.lastgroup == "digit":
            try:
                result.append(_decimal_signature(expression))
            except InvalidOperation:
                result.append("expression:" + expression)
        else:
            value = (_arabic_value(expression) if match.lastgroup == "arabic"
                     else _english_value(expression))
            if value is not None:
                result.append("value:" + str(value))
            else:
                # Unknown compound expressions must not disappear from the check.
                words = ([m.group("word") for m in _AR_TOKEN_RE.finditer(expression)]
                         if match.lastgroup == "arabic" else _EN_TOKEN_RE.findall(expression))
                result.append("unparsed:" + match.lastgroup + ":" + " ".join(words))
    return result


def numbers_preserved(original, rewritten):
    return number_signature(original) == number_signature(rewritten)
