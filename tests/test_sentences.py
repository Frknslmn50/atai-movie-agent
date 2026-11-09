"""Natural answer sentences (nlq/sentences.py) and their wiring in nlq.answer.

The first group runs real questions through the parser and SPARQL on the
small graph from tests/test_nlq.py; the second checks shapes that graph
doesn't produce (long lists, generic relation names, multi-hop).
"""

import pytest
from rdflib import URIRef

import nlq.nlq
from nlq.intents import Ask, Constraint, Hop, Lookup, Search
from nlq.nlq import ANSWERED, NO_ANSWER, NOT_UNDERSTOOD, answer, answer_with_status
from nlq.relations import DDIS_RATING, P_GENRE
from nlq.sentences import join, no_answer_sentence, to_sentence
from tests.test_nlq import engine  # noqa: F401  (the shared small-graph fixture)

WD = "http://www.wikidata.org/entity/"
WDT = "http://www.wikidata.org/prop/direct/"
NAMES = {
    WD + "Q1": "Inception", WD + "Q10": "Christopher Nolan", WD + "Q99": "Roma",
    WDT + "P344": "director of photography", WDT + "P166": "award received",
    WD + "Q40": "action film", WD + "Q41": "comedy film",
}


def label(uri: URIRef) -> str:
    return NAMES.get(str(uri), str(uri).rsplit("/", 1)[-1])


def _e(qid):
    return URIRef(WD + qid)


def _p(pid):
    return URIRef(WDT + pid)


# ---- through the real pipeline ---------------------------------------------------


@pytest.mark.parametrize(
    "question, sentence",
    [
        ("Who directed Inception?", "Christopher Nolan directed Inception."),
        ("Who wrote Inception?", "Inception was written by Christopher Nolan."),
        ("Who starred in Inception?", "Inception stars Actor One."),
        ("Who composed the music for Inception?", "The music for Inception was composed by Hans Z."),
        ("What language is Inception in?", "Inception is in English."),
        ("When was Inception released?", "Inception was released on 2010-07-16."),  # ISO, as stored
        ("How many films did Christopher Nolan direct?", "Christopher Nolan directed 3 films."),
        ("How many films did Greta Gerwig direct?", "Greta Gerwig directed 1 film."),
        ("Did Christopher Nolan direct Inception?", "Yes, Christopher Nolan directed Inception."),
        ("Did Greta Gerwig direct Inception?", "No."),
        ("Is Inception a science fiction film?", "Yes, Inception is a science fiction film."),
        ("Is Barbie a war film?", "No, Barbie isn't a war film."),
        ("What is the earliest film?", "The earliest film is Star Wars."),
    ],
)
def test_natural_answers(engine, question, sentence):  # noqa: F811
    assert answer(engine, question, natural=True) == sentence


def test_a_persons_films_are_listed_as_a_sentence(engine):  # noqa: F811
    reply = answer(engine, "Which movies did Christopher Nolan direct?", natural=True)
    assert reply.startswith("Christopher Nolan directed ") and reply.endswith(".")
    assert all(title in reply for title in ("Inception", "Dunkirk", "Following"))


def test_several_constraints_use_the_general_form(engine):  # noqa: F811
    reply = answer(engine, "Which war films did Christopher Nolan direct?", natural=True)
    assert reply.startswith("These films match: ")


def test_the_default_is_still_the_stage_2_template(engine):  # noqa: F811
    assert answer(engine, "Who directed Inception?") == "The factual answer is: Christopher Nolan"


def test_a_failing_sentence_falls_back_to_the_template(engine, monkeypatch):  # noqa: F811
    def broken(*args):
        raise RuntimeError("template bug")

    monkeypatch.setattr(nlq.nlq, "to_sentence", broken)
    assert answer(engine, "Who directed Inception?", natural=True) == "The factual answer is: Christopher Nolan"


def test_unanswerable_replies_are_unchanged(engine):  # noqa: F811
    assert answer(engine, "asdf qwer zxcv", natural=True) == nlq.nlq.NOT_UNDERSTOOD_REPLY


# ---- shapes the small graph doesn't produce --------------------------------------------


def test_join():
    assert join(["A"]) == "A"
    assert join(["A", "B"]) == "A and B"
    assert join(["A", "B", "C"]) == "A, B and C"


def test_a_long_list_of_films_says_the_total():
    intent = Search([Constraint(_p("P57"), _e("Q10"))])
    values = [f"Film {i}" for i in range(15)]
    sentence = to_sentence(intent, values, 34, label)
    assert sentence.startswith("Christopher Nolan directed 34 films, including Film 0, ")
    assert sentence.endswith("and Film 14 (15 shown).")


def test_a_long_forward_list_says_how_many_are_shown():
    intent = Lookup(_e("Q1"), [Hop(_p("P161"))])
    sentence = to_sentence(intent, [f"Actor {i}" for i in range(15)], 22, label)
    assert sentence.endswith("and Actor 14 (15 of 22 shown).")


def test_other_relations_use_the_graphs_name():
    assert to_sentence(Lookup(_e("Q99"), [Hop(_p("P344"))]), ["Alfonso Cuarón"], 1, label) == (
        "The director of photography of Roma is Alfonso Cuarón."
    )
    assert to_sentence(Lookup(_e("Q99"), [Hop(_p("P750"))]), ["A", "B"], 2, label) == (
        "The distributors of Roma are A and B."
    )


def test_awards_read_as_received():
    assert to_sentence(Lookup(_e("Q10"), [Hop(_p("P166"))]), ["A", "B"], 2, label) == (
        "Christopher Nolan received A and B."
    )


def test_no_double_stop_after_a_title_ending_in_punctuation():
    intent = Ask(_e("Mamma"), _p("P161"), _e("Q10"))
    assert to_sentence(intent, [True], 1, lambda uri: "Mamma Mia!" if "Mamma" in str(uri) else "Meryl Streep") == (
        "Yes, Meryl Streep starred in Mamma Mia!"
    )


def test_genre_lists_drop_the_repeated_film():
    sentence = to_sentence(Lookup(_e("Q1"), [Hop(P_GENRE)]), ["horror film", "thriller film", "cinematic fairy tale"], 3, label)
    assert sentence == "The genres of Inception are horror, thriller and cinematic fairy tale."


def test_box_office_gets_thousands_separators():
    from nlq.relations import P_BOX_OFFICE

    assert to_sentence(Lookup(_e("Q1"), [Hop(P_BOX_OFFICE)]), ["2797501328"], 1, label) == (
        "The box office of Inception is 2,797,501,328."
    )


def test_a_single_matching_film():
    listing = Search([Constraint(P_GENRE, _e("Q41"))], years=[("=", 1998)])
    assert to_sentence(listing, ["Shakespeare in Love"], 1, label) == "The matching film is Shakespeare in Love."


def test_a_lookup_count_uses_the_relation_name():
    assert to_sentence(Lookup(_e("Q1"), [Hop(_p("P161"))], count=True), ["22"], 1, label) == (
        "Inception has 22 cast members."
    )


def test_chained_relations_fall_back_to_the_answer_is():
    intent = Lookup(_e("Q1"), [Hop(_p("P58")), Hop(_p("P27"))])
    assert to_sentence(intent, ["United Kingdom"], 1, label) == "The answer is United Kingdom."


def test_sorted_searches():
    best = Search(sort=(DDIS_RATING, "DESC"), limit=1)
    assert to_sentence(best, ["X"], 1, label) == "The highest rated film is X."
    top3 = Search(sort=(DDIS_RATING, "DESC"), limit=3)
    assert to_sentence(top3, ["A", "B", "C"], 3, label) == "The 3 highest rated films are A, B and C."
    horror = Search([Constraint(P_GENRE, _e("Q41"))], sort=(DDIS_RATING, "ASC"), limit=1)
    assert to_sentence(horror, ["Y"], 1, label) == "The lowest rated match is Y."


def test_other_counts_and_lists():
    comedies = Search([Constraint(P_GENRE, _e("Q41"))], count=True)
    assert to_sentence(comedies, ["42"], 1, label) == "I found 42 films matching your question."
    listing = Search([Constraint(P_GENRE, _e("Q41"))])
    assert to_sentence(listing, ["A", "B"], 2, label) == "These films match: A and B."


def test_films_based_on_a_film_agree_in_number():
    based_on = Search([Constraint(_p("P144"), _e("Q1"))])
    assert to_sentence(based_on, ["Remake"], 1, label) == "Remake is based on Inception."
    assert to_sentence(based_on, ["A", "B"], 2, label) == "A and B are based on Inception."
    counted = Search([Constraint(_p("P144"), _e("Q1"))], count=True)
    assert to_sentence(counted, ["1"], 1, label) == "1 film is based on Inception."


def test_answers_that_are_not_films_are_not_called_films():
    italy = Search([Constraint(_p("P1376"), _e("Italy"))], film_only=False)
    names = {WD + "Italy": "Italy", WD + "France": "France"}
    by_name = lambda uri: names.get(str(uri), label(uri))  # noqa: E731
    assert to_sentence(italy, ["Rome"], 1, by_name) == "Rome is the capital of Italy."
    france = Search([Constraint(_p("P1376"), _e("France"))], film_only=False)
    assert to_sentence(france, ["Paris", "Bordeaux"], 2, by_name) == "Paris and Bordeaux are the capital of France."
    other = Search([Constraint(_p("P31"), _e("Q5"))], film_only=False)
    assert to_sentence(other, ["A", "B"], 2, by_name) == "The answer is A and B."


def test_genre_questions_pick_a_or_an():
    assert to_sentence(Ask(_e("Q1"), P_GENRE, _e("Q40")), [True], 1, label) == "Yes, Inception is an action film."
    assert to_sentence(Ask(_e("Q1"), P_GENRE, _e("Q41")), [False], 1, label) == "No, Inception isn't a comedy film."


# ---- when the graph has no answer ------------------------------------------------


def test_a_missing_value_says_what_is_missing():
    assert no_answer_sentence(Lookup(_e("Q1"), [Hop(DDIS_RATING)]), label) == (
        "I don't have a rating for Inception in my movie database."
    )
    assert no_answer_sentence(Lookup(_e("Q1"), [Hop(_p("P344"))]), label) == (
        "I don't have the director of photography of Inception in my movie database."
    )
    assert no_answer_sentence(Lookup(_e("Q1"), [Hop(_p("P161"))]), label) == (
        "I don't have the cast of Inception in my movie database."
    )
    assert no_answer_sentence(Search([Constraint(P_GENRE, _e("Q41"))]), label) == (
        "I couldn't find any films matching that in my movie database."
    )


def test_zero_counts_read_naturally():
    assert to_sentence(Search([Constraint(P_GENRE, _e("Q41"))], count=True), ["0"], 1, label) == (
        "I couldn't find any films matching your question in my movie database."
    )
    assert to_sentence(Lookup(_e("Q1"), [Hop(_p("P166"))], count=True), ["0"], 1, label) == (
        "I don't have any awards for Inception in my movie database."
    )


def test_answer_with_status(engine):  # noqa: F811
    assert answer_with_status(engine, "Who directed Inception?", natural=True) == (
        "Christopher Nolan directed Inception.", ANSWERED
    )
    # Dunkirk has no composer in the small graph.
    assert answer_with_status(engine, "Who composed the music for Dunkirk?", natural=True) == (
        "I don't have the composer of Dunkirk in my movie database.", NO_ANSWER
    )
    assert answer_with_status(engine, "asdf qwer zxcv")[1] == NOT_UNDERSTOOD
    # The Stage 2 template keeps its plain reply for the regression set.
    assert answer_with_status(engine, "Who composed the music for Dunkirk?") == (
        "I couldn't find an answer to that.", NO_ANSWER
    )


def test_a_missing_role_is_not_answered_with_another_role(engine):  # noqa: F811
    # Greta Gerwig directed Barbie but produced nothing in the small graph:
    # the answer must not quietly switch to the films she directed.
    reply = answer(engine, "How many films did Greta Gerwig produce?", natural=True)
    assert reply == "I couldn't find any films matching your question in my movie database."
    assert "Barbie" not in answer(engine, "Which films did Greta Gerwig produce?", natural=True)


def test_irregular_plurals():
    names = {WD + "Q7": "Francis Ford Coppola", WDT + "P40": "child", WDT + "P17": "country"}
    by_name = lambda uri: names.get(str(uri), label(uri))  # noqa: E731
    assert to_sentence(Lookup(_e("Q7"), [Hop(_p("P40"))]), ["Sofia", "Roman"], 2, by_name) == (
        "The children of Francis Ford Coppola are Sofia and Roman."
    )
    assert to_sentence(Lookup(_e("Q7"), [Hop(_p("P40"))]), ["Sofia"], 1, by_name) == (
        "The child of Francis Ford Coppola is Sofia."
    )
