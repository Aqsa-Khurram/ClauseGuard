from clauseguard.pipeline import analyse_file


def test_rental_sample():
    res = analyse_file("data/samples/rental_sample.txt")
    assert len(res) >= 7
    assert any(r["risk"] == "high" for r in res)
    assert any(r["type"] == "termination" for r in res)
