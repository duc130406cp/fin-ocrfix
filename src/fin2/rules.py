"""VAS (Circular 200/2014/TT-BTC, 202/2014 consolidated) equations for B01, B02, B03."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    id: str
    section: str
    total: str
    terms: tuple[tuple[int, str], ...]
    kind: str = "rollup"
    required: tuple[str, ...] = ()

    def formula(self) -> str:
        parts = []
        for index, (sign, code) in enumerate(self.terms):
            op = "-" if sign < 0 else "+"
            parts.append(code if index == 0 and sign > 0 else f"{op} {code}")
        return f"{self.total} == " + " ".join(parts)


def _sum(section: str, total: str, codes: str, kind: str = "rollup",
         required: tuple[str, ...] = ()) -> Rule:
    terms = []
    for token in codes.split():
        sign = -1 if token.startswith("-") else 1
        terms.append((sign, token.lstrip("+-")))
    return Rule(f"{section}-{total}", section, total, tuple(terms), kind, required)


B01 = (
    _sum("B01", "100", "110 120 130 140 150"),
    _sum("B01", "110", "111 112"),
    _sum("B01", "120", "121 122 123"),
    _sum("B01", "130", "131 132 133 134 135 136 137 139"),
    _sum("B01", "140", "141 149"),
    _sum("B01", "150", "151 152 153 154 155"),
    _sum("B01", "200", "210 220 230 240 250 260"),
    _sum("B01", "210", "211 212 213 214 215 216 219"),
    _sum("B01", "220", "221 224 227"),
    _sum("B01", "221", "222 223"),
    _sum("B01", "224", "225 226"),
    _sum("B01", "227", "228 229"),
    _sum("B01", "230", "231 232"),
    _sum("B01", "240", "241 242"),
    _sum("B01", "250", "251 252 253 254 255"),
    _sum("B01", "260", "261 262 263 268 269"),
    _sum("B01", "270", "100 200", "balance", ("100", "200")),
    _sum("B01", "300", "310 330", "balance", ("310", "330")),
    _sum("B01", "310", "311 312 313 314 315 316 317 318 319 320 321 322 323 324"),
    _sum("B01", "330", "331 332 333 334 335 336 337 338 339 340 341 342 343"),
    _sum("B01", "400", "410 430", "rollup", ("410",)),
    _sum("B01", "410", "411 412 413 414 415 416 417 418 419 420 421 422 429"),
    _sum("B01", "411", "411a 411b"),
    _sum("B01", "421", "421a 421b"),
    _sum("B01", "430", "431 432"),
    _sum("B01", "440", "300 400", "balance", ("300", "400")),
    Rule("B01-270=440", "B01", "270", ((1, "440"),), "balance", ("440",)),
)

# Line 23 ("of which: interest expense") is a memo line and is not summed.
B02 = (
    _sum("B02", "10", "01 -02", required=("01",)),
    _sum("B02", "20", "10 -11", required=("10", "11")),
    _sum("B02", "30", "20 21 -22 24 -25 -26", required=("20",)),
    _sum("B02", "40", "31 -32", required=("31", "32")),
    _sum("B02", "50", "30 40", "balance", ("30", "40")),
    _sum("B02", "60", "50 -51 -52", "balance", ("50", "51")),
    Rule("B02-60-split", "B02", "60", ((1, "61"), (1, "62")), "balance", ("61",)),
)

# Deferred tax (B02 line 52) is presented as income or expense with either sign.
FREE_SIGN = frozenset({("B02", "52")})

B03 = (
    _sum("B03", "08", "01 02 03 04 05 06 07", required=("01",)),
    _sum("B03", "20", "08 09 10 11 12 13 14 15 16 17", required=("08",)),
    _sum("B03", "30", "21 22 23 24 25 26 27"),
    _sum("B03", "40", "31 32 33 34 35 36"),
    _sum("B03", "50", "20 30 40", "balance", ("20", "30", "40")),
    _sum("B03", "70", "50 60 61", "balance", ("50", "60")),
)

RULES = {"B01": B01, "B02": B02, "B03": B03}

CROSS = (
    ("X-B01.110=B03.70", ("B01", "110", "current"), ("B03", "70", "current"),
     "Tiền cuối kỳ trên B01 (110) phải bằng tiền cuối kỳ trên B03 (70)"),
    ("X-B01.110p=B03.60", ("B01", "110", "prior"), ("B03", "60", "current"),
     "Tiền đầu kỳ trên B01 (110, số đầu năm) phải bằng tiền đầu kỳ trên B03 (60)"),
    ("X-B02.50=B03.01", ("B02", "50", "current"), ("B03", "01", "current"),
     "Lợi nhuận trước thuế B02 (50) phải bằng dòng 01 của B03 gián tiếp"),
)
