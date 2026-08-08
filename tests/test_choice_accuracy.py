from vlm.evaluation.choice_accuracy import choice


def test_choice_extracts_answer_formats():
    assert choice("Answer: B") == "B"
    assert choice("I choose C.") == "C"
    assert choice("No valid option") is None
