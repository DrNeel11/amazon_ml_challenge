"""Shared normalization vocabularies for business names and addresses.

Pure offline, rule-based knowledge — no external lookups. Used by
``preprocess.py``'s vectorized (polars) cleaning pipeline.
"""

# Legal-entity / generic business words stripped when building blocking keys.
# Covers US, Indian and French company-suffix conventions (the test set adds
# France on top of the US/India training countries) plus generic connector
# words. This is generic linguistic knowledge, not a business-identity lookup.
LEGAL_SUFFIXES = {
    "inc", "incorporated", "llc", "llp", "lp", "ltd", "limited", "corp",
    "corporation", "co", "company", "group", "plc", "pc", "pa", "dba",
    "pvt", "private", "opc", "enterprises", "enterprise", "associates",
    "holdings", "holding", "partners", "partnership", "trust",
    "sarl", "sas", "sasu", "sa", "eurl", "sci", "snc", "ei", "societe",
    "and", "the", "of", "a", "an", "&",
}

# Common street/address abbreviation expansions (English-centric but harmless
# no-ops on non-English tokens since they only fire on exact token match).
ADDR_ABBREV = {
    "rd": "road", "st": "street", "str": "street", "ave": "avenue",
    "av": "avenue", "blvd": "boulevard", "dr": "drive", "ln": "lane",
    "ct": "court", "cir": "circle", "hwy": "highway", "pkwy": "parkway",
    "apt": "apartment", "bldg": "building", "fl": "floor", "ste": "suite",
    "no": "number", "opp": "opposite", "nr": "near",
}
