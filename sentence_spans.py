import re

def sentence_spans(text):
    """Return original-string offsets; preserve punctuation and avoid decimal splits."""
    spans, start = [], 0
    boundaries = list(re.finditer(r"[!?؟]+|(?<!\d)\.(?=\s|$)|\n+", text))
    for boundary in boundaries:
        end = boundary.end()
        lo, hi = start, end
        while lo < hi and text[lo].isspace():
            lo += 1
        while hi > lo and text[hi-1].isspace():
            hi -= 1
        if lo < hi:
            spans.append((lo, hi))
        start = end
    lo, hi = start, len(text)
    while lo < hi and text[lo].isspace():
        lo += 1
    while hi > lo and text[hi-1].isspace():
        hi -= 1
    if lo < hi:
        spans.append((lo, hi))
    return spans
