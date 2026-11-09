"""Value filters in searches (nlq.intents.ValueFilter): exact dates,
months ("released after 2027-03-01", "in March 2027") and rating or box-office
thresholds ("a user rating of at least 9.9"), from the Stage 2
evaluation log (docs/stage2_evaluation_logs.txt, Q14 and Q15).

Runs on the small graph of tests/test_nlq.py: Inception 2010-07-16, Dunkirk
2017-07-21, Following 1998-09-12, Barbie 2023-07-21, Star Wars 1977-05-25.
"""

import pytest

from nlq.intents import Search, ValueFilter
from nlq.nlq import answer
from nlq.parser import parse_question
from nlq.relations import DDIS_RATING, P_DATE, Lexicon, date_bounds
from nlq.sparql_builder import build_query
from tests.test_nlq import engine  # noqa: F401  (the shared small-graph fixture)


@pytest.mark.parametrize(
    "text, bounds",
    [
        ("2027-03-01", ("2027-03-01", "2027-03-01")),
        ("2016-1-5", ("2016-01-05", "2016-01-05")),
        ("march 5, 2016", ("2016-03-05", "2016-03-05")),
        ("5th of march 2016", ("2016-03-05", "2016-03-05")),
        ("march 2027", ("2027-03-01", "2027-03-31")),
        ("sept 2001", ("2001-09-01", "2001-09-31")),
    ],
)
def test_date_bounds(text, bounds):
    assert date_bounds(text) == bounds


def _filters(engine, question):  # noqa: F811
    intent = parse_question(question, engine.graph, engine.index, engine.lexicon)
    assert isinstance(intent, Search), intent
    return [(f.op, f.value) for f in intent.filters]


@pytest.mark.parametrize(
    "question, filters",
    [
        ("Which movies were released after 2010-07-16?", [(">", "2010-07-16")]),
        ("Which films came out before 2010-07-16?", [("<", "2010-07-16")]),
        ("Which movies were released on July 16, 2010?", [(">=", "2010-07-16"), ("<=", "2010-07-16")]),
        ("Which movies were released in July 2017?", [(">=", "2017-07-01"), ("<=", "2017-07-31")]),
        ("Which films came out between 1998-01-01 and 2010-12-31?", [(">=", "1998-01-01"), ("<=", "2010-12-31")]),
        ("Which movies were not released after 2010-07-16?", [("<=", "2010-07-16")]),
    ],
)
def test_dates_become_filters(engine, question, filters):  # noqa: F811
    assert _filters(engine, question) == filters


def test_a_plain_year_stays_a_year_filter(engine):  # noqa: F811
    intent = parse_question("Which movies were released after 2010?", engine.graph, engine.index, engine.lexicon)
    assert intent.years == [(">", 2010)] and intent.filters == []


@pytest.mark.parametrize(
    "question, titles",
    [
        ("Which movies were released after 2010-07-16?", {"Dunkirk", "Barbie"}),
        ("Which movies were released on 2010-07-16?", {"Inception"}),
        ("Which movies were released in July 2017?", {"Dunkirk"}),
        ("Which films came out between 1998-01-01 and 2010-12-31?", {"Following", "Inception"}),
        ("Which films did Christopher Nolan direct after 2010-07-16?", {"Dunkirk"}),
    ],
)
def test_date_filters_find_the_films(engine, question, titles):  # noqa: F811
    reply = answer(engine, question, natural=True)
    assert all(t in reply for t in titles), reply
    others = {"Inception", "Dunkirk", "Following", "Barbie", "Star Wars"} - titles
    assert not any(t in reply for t in others), reply


def test_a_date_compares_the_day_only():
    query = build_query(Search(filters=[ValueFilter(P_DATE, ">", "2027-03-01", "date")]))
    assert 'FILTER(SUBSTR(STR(?value0), 1, 10) > "2027-03-01")' in query


@pytest.mark.parametrize("bad", [ValueFilter(P_DATE, "> 0) || (", "2027-03-01", "date"),
                                 ValueFilter(P_DATE, ">", '2027" || "', "date")])
def test_filters_only_take_known_operators_and_real_dates(bad):
    with pytest.raises(ValueError):
        build_query(Search(filters=[bad]))


# ---- rating and box-office thresholds (Stage 2 log, Q15) ---------------------------


@pytest.mark.parametrize(
    "text, op, value",
    [
        ("which movies did not have a user rating below 9.9?", ">=", 9.9),
        ("which movies have a user rating of at least 9.9?", ">=", 9.9),
        ("which movies are rated 9.5 or more?", ">=", 9.5),
        ("films rated 9+", ">=", 9.0),
        ("films with a rating of 2 or less", "<=", 2.0),
        ("films rated over 8.5", ">", 8.5),
        ("which films are not rated below 5?", ">=", 5.0),
        ("films with a rating of 9.9", "=", 9.9),
        ("which films have a box office above 2 billion?", ">", 2e9),
        ("which films grossed more than $500 million?", ">", 5e8),
        ("films with a box office of 2,797,501,328", "=", 2797501328.0),
    ],
)
def test_thresholds(text, op, value):
    found = [s.payload for s in Lexicon().scan(text) if s.kind == "threshold"]
    assert [(o, v) for _, o, v in found] == [(op, value)]


@pytest.mark.parametrize("text", ["films rated 9", "who earned 5 oscars?", "what is the highest rated film?",
                                  "what is the top 3 rated comedy?"])
def test_no_threshold_without_a_comparison(text):
    assert not [s for s in Lexicon().scan(text) if s.kind == "threshold"]


def test_thresholds_find_the_films(engine):  # noqa: F811
    # Inception has a box office of 1000 in the small graph, no other film has one.
    assert answer(engine, "Which films have a box office above $500?", natural=True) == (
        "The matching film is Inception."
    )
    assert answer(engine, "Which films have a box office below $500?", natural=True) == (
        "I couldn't find any films matching that in my movie database."
    )


def test_a_number_filter_compares_numbers():
    query = build_query(Search(filters=[ValueFilter(DDIS_RATING, ">=", 9.9)]))
    assert "?s <http://ddis.ch/atai/rating> ?value0 ." in query and "FILTER(?value0 >= 9.9)" in query
