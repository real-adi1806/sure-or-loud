from sure_or_loud.data import sample_ids, split_half


def test_sample_is_fixed_and_disjoint():
    ids = [f"q{i}" for i in range(500)]
    a = sample_ids(ids, 300, 10, seed=16)
    b = sample_ids(list(reversed(ids)), 300, 10, seed=16)  # input order does not matter
    assert a == b
    assert len(a["main"]) == 300 and len(a["pilot"]) == 10
    assert not set(a["main"]) & set(a["pilot"])


def test_halves_partition_the_main_sample():
    s = sample_ids([f"q{i}" for i in range(500)], 300, 10, seed=16)
    ha, hb = set(s["half_a"]), set(s["half_b"])
    assert len(ha) == len(hb) == 150
    assert not ha & hb and ha | hb == set(s["main"])


def test_seed_changes_sample():
    ids = [f"q{i}" for i in range(500)]
    assert sample_ids(ids, 300, 10, seed=1)["main"] != sample_ids(ids, 300, 10, seed=2)["main"]


def test_split_odd_count():
    a, b = split_half(["a", "b", "c", "d", "e"], seed=0)
    assert len(a) == 2 and len(b) == 3 and set(a) | set(b) == set("abcde")
