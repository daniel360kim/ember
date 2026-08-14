"""Package import smoke test."""


def test_imports() -> None:
    import ember_proto
    import ember_gs
    import ember_gs_sim

    assert ember_proto is not None
    assert ember_gs is not None
    assert ember_gs_sim is not None
