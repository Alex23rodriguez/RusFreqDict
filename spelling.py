"""Everyday spellings for a few dictionary forms.

Everything that turns a word into its dictionary form to look it up in the
table has to use this, because the table is keyed by these spellings.
"""

# pymorphy gives these nouns an old-fashioned "-ие" dictionary form, but people
# write "-ье": subtitles have счастье 14,811 times and счастие 44 times.
# Reviewed by hand. Words used in both spellings, such as проклятие, are left
# out. "воскресение" (resurrection) is counted with "воскресенье" (Sunday),
# which is far more common; the sources are too mixed to separate them.
SPELLINGS = {
    "счастие": "счастье",
    "воскресение": "воскресенье",
    "печение": "печенье",
    "веселие": "веселье",
    "несчастие": "несчастье",
    "ожерелие": "ожерелье",
    "ущелие": "ущелье",
    "похмелие": "похмелье",
    "варение": "варенье",
    "питие": "питьё",
    "предгорие": "предгорье",
}


def everyday(lemma: str) -> str:
    """The spelling the table uses for a pymorphy dictionary form."""
    return SPELLINGS.get(lemma, lemma)
