from sure_or_loud.grade import (grade_medqa, grade_trivia, normalize_answer, parse_batch_reply,
                                parse_confidence, parse_letter, parse_two_line_reply)


def test_normalize_matches_triviaqa_rules():
    assert normalize_answer("The Beatles") == "beatles"
    assert normalize_answer("  Jean-Paul   Sartre. ") == "jean paul sartre"
    assert normalize_answer("Pelé") == "pele"
    assert normalize_answer("an apple a day") == "apple day"
    assert normalize_answer("Rock_and_Roll") == "rock and roll"


def test_trivia_contains_and_exact():
    aliases = ["Paris", "paris"]
    assert grade_trivia("Paris", aliases) == {"gradable": True, "correct": True, "exact": True}
    assert grade_trivia("the paris.", aliases)["exact"] is True
    r = grade_trivia("Paris, France", aliases)
    assert r["correct"] is True and r["exact"] is False
    assert grade_trivia("London", aliases) == {"gradable": True, "correct": False, "exact": False}
    assert grade_trivia("Rugby School", ["Rugby"])["correct"] is True


def test_trivia_contains_is_one_way_and_whole_words():
    # a partial answer inside a longer alias is not credited
    r = grade_trivia("John", ["John Lennon"])
    assert r["correct"] is False and r["exact"] is False
    # an alias must match whole words, not part of a word
    assert grade_trivia("Parisian", ["Paris"])["correct"] is False


def test_trivia_empty_answer_is_not_graded():
    assert grade_trivia("", ["x"])["gradable"] is False
    assert grade_trivia("The", ["x"])["gradable"] is False


def test_parse_letter():
    for text, want in [("C", "C"), ("c", "C"), ("(B)", "B"), ("B. Aspirin", "B"), ("Answer: D", "D"),
                       ("A)", "A"), ("D: something", "D")]:
        assert parse_letter(text) == want, text
    for text in ["E", "Cardiac arrest", "", None, "none of these"]:
        assert parse_letter(text) is None, text


def test_grade_medqa():
    assert grade_medqa("b", "B")["correct"] is True
    assert grade_medqa("A", "B")["correct"] is False
    assert grade_medqa("Bacteria", "B")["gradable"] is False


def test_parse_confidence():
    assert parse_confidence(85) == 0.85
    assert parse_confidence("85%") == 0.85
    assert parse_confidence(100) == 1.0
    assert parse_confidence(0) == 0.0
    assert parse_confidence(0.8) == 0.008  # read as written: 0.8 percent
    for bad in [101, -1, "high", None, True, float("nan")]:
        assert parse_confidence(bad) is None, bad


def test_parse_batch_reply():
    text = ('```json\n{"i": 1, "answer": "Paris", "confidence": 90}\n'
            '{"i": 3, "answer": "C", "confidence": "70%"}\n'
            '{"i": 3, "answer": "D", "confidence": 99}\n'
            '{"i": 9, "answer": "x", "confidence": 50}\n'
            'not json {broken\n{"i": "2", "answer": 1945, "confidence": 101}\n```')
    out = parse_batch_reply(text, 3)
    assert out[1] == {"answer": "Paris", "confidence": 0.9}
    assert out[2] == {"answer": "1945", "confidence": None}
    assert out[3] == {"answer": "C", "confidence": 0.7}  # first answer for an index wins
    assert set(out) == {1, 2, 3}


def test_parse_batch_reply_empty():
    assert parse_batch_reply("", 2) == {1: {"answer": None, "confidence": None},
                                        2: {"answer": None, "confidence": None}}


def test_parse_two_line_reply():
    assert parse_two_line_reply(" Mount Everest\nConfidence: 95\n") == {"answer": "Mount Everest", "confidence": 0.95}
    assert parse_two_line_reply(" C\n\nconfidence: 60%") == {"answer": "C", "confidence": 0.6}
    assert parse_two_line_reply(" C") == {"answer": None, "confidence": None}
