from vns.matching.results import MatchResult


def test_match_result_constructors():
    best = {"tile_id": 1}

    accepted = MatchResult.accepted(best)
    held = MatchResult.held("held_no_match")
    skipped = MatchResult.skipped_frame("skipped_frame")

    assert accepted.best == best
    assert accepted.candidates == [best]
    assert accepted.status == "accepted"
    assert not accepted.skipped
    assert held.best is None
    assert held.status == "held_no_match"
    assert skipped.skipped
