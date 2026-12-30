from resiver.guards import Guard, fit_guard

RED, BLUE = ("color", "==", "red"), ("color", "==", "blue")
BIG, NEW = ("size", ">", 0), ("age", "==", True)


def sets(*groups):
    return [frozenset(group) for group in groups]


def test_single_literal():
    fitted = fit_guard(sets([RED], [RED, BIG]), sets([BLUE], [BLUE, BIG]), 0.95)
    assert fitted.accuracy == 1.0
    assert fitted.guard.accepts({RED})
    assert not fitted.guard.accepts({BLUE})


def test_conjunction_and_disjunction():
    both = fit_guard(sets([RED, BIG]) * 4, sets([RED], [BIG], []) * 4, 0.95)
    assert both.accuracy == 1.0 and not both.guard.disjunctive
    either = fit_guard(sets([RED], [BIG], [RED, BIG]) * 4, sets([], [NEW]) * 4, 0.95)
    assert either.accuracy == 1.0 and either.guard.disjunctive


def test_ties_are_resolved_deterministically():
    positive, negative = sets([RED, NEW]) * 3, sets([]) * 3
    guards = {fit_guard(positive, negative, 0.95).guard for _ in range(5)}
    assert len(guards) == 1


def test_round_trip_and_rendering():
    guard = Guard(((RED, False), (("x", "null", None), True)), disjunctive=True)
    assert Guard.from_dict(guard.to_dict()) == guard
    assert guard.render() == "color == 'red' or not (x is absent)"
