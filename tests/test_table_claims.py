from diw.table_claims import table_order_warnings
from diw.types import Chunk


def source():
    return Chunk(
        "c003", "table", "", 1, 1, [], "",
        table_columns=[
            "Item", "Series X.Yield (kN)", "Series X.Ultimate (kN)", "Series X.Service capacity (kN)",
            "Series Y.Yield (kN)", "Series Y.Ultimate (kN)", "Series Y.Service capacity (kN)",
        ],
        table_rows=[
            ["PX-300", "600", "900", "720", "1,200", "1,700", "1,125.5"],
            ["PX-400", "700", "950", "730", "850", "1,100", "900"],
        ],
    )


def test_comparative_interpretation_is_checked_within_groups():
    citations = {"s01": source()}
    claim = "For **PX-300**, yield increases across series, and **service capacity** tracks between yield and ultimate [s01]."
    warnings = table_order_warnings(claim, citations)
    assert len(warnings) == 1 and "PX-300 (Series Y)" in warnings[0]
    assert not table_order_warnings(
        "For PX-300 Series X, service capacity lies between yield and ultimate [s01].", citations,
    )
    assert not table_order_warnings(
        "For PX-400, service capacity lies between yield and ultimate [s01].", citations,
    )


def test_checker_abstains_for_uncited_claims_and_incompatible_units():
    grid = source()
    claim = "For PX-300, service capacity lies between yield and ultimate"
    assert not table_order_warnings(claim + ".", {"s01": grid})
    grid.table_columns[-1] = "Series Y.Service capacity (N)"
    assert not table_order_warnings(claim + " [s01].", {"s01": grid})


def test_validator_uses_only_the_cited_table():
    actual = source()
    different = source()
    different.table_rows[0][-1] = "1,300"
    claim = "For PX-300, service capacity lies between yield and ultimate [s02]."
    assert not table_order_warnings(claim, {"s01": actual, "s02": different})
