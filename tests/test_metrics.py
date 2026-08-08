from vlm.evaluation import bootstrap_interval, win_rate


def test_win_rate_counts_ties_as_half():
    result = win_rate(["WIN", "LOSS", "TIE", "WIN"])
    assert result == {"wins": 2, "losses": 1, "ties": 1, "total": 4, "win_rate": 0.625}


def test_empty_interval():
    assert bootstrap_interval([]) == (0.0, 0.0)
