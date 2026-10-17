"""Tests for the Stage 2 natural-language question answering (`nlq/`).

Fast tests run against a small synthetic graph; the slow tests run the
course's example questions and the Stage 1 grading questions (rephrased in
natural language) against the real knowledge graph.
"""

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS, XSD

from nlq.entities import build_entity_index, normalize
from nlq.nlq import (
    FACTUAL_ANSWER_PREFIX,
    NO_ANSWER_REPLY,
    NOT_UNDERSTOOD_REPLY,
    NlqEngine,
    answer,
    build_engine,
    strip_preamble,
)
from nlq.relations import Lexicon

WD = "http://www.wikidata.org/entity/"
WDT = "http://www.wikidata.org/prop/direct/"


def _e(qid: str) -> URIRef:
    return URIRef(WD + qid)


def _p(pid: str) -> URIRef:
    return URIRef(WDT + pid)


def _add(g: Graph, s: URIRef, p: URIRef, o) -> None:
    g.add((s, p, o))


def _label(g: Graph, s: URIRef, text: str) -> None:
    g.add((s, RDFS.label, Literal(text)))


def _date(text: str) -> Literal:
    return Literal(text, datatype=XSD.date)


def factual(*answers: str) -> str:
    """The expected reply for a list of answers (joined like `format_answer`)."""
    if len(answers) == 1:
        body = answers[0]
    elif len(answers) == 2:
        body = f"{answers[0]} and {answers[1]}"
    else:
        body = ", ".join(answers[:-1]) + f", and {answers[-1]}"
    return FACTUAL_ANSWER_PREFIX + body


def answers_of(reply: str) -> set[str]:
    """The set of answers in a factual reply (order doesn't matter)."""
    assert reply.startswith(FACTUAL_ANSWER_PREFIX), reply
    body = reply[len(FACTUAL_ANSWER_PREFIX) :]
    return set(body.replace(", and ", ", ").replace(" and ", ", ").split(", "))


@pytest.fixture(scope="module")
def engine() -> NlqEngine:
    """Tiny graph: Nolan films (one new, one old), a Gerwig film, a genre, and
    the extra cases the bug fixes need (remakes, an unlabeled director, ...)."""
    g = Graph()
    film = _e("Q11424")
    _label(g, film, "film")
    for qid, title, director, date, genre in [
        ("Q1", "Inception", "Q10", "2010-07-16", "Q20"),
        ("Q2", "Dunkirk", "Q10", "2017-07-21", "Q21"),
        ("Q3", "Following", "Q10", "1998-09-12", "Q21"),
        ("Q4", "Barbie", "Q11", "2023-07-21", "Q22"),
        ("Q5", "Star Wars", "Q12", "1977-05-25", "Q20"),
        ("Q6", "There Will Be Blood", "Q13", "2007-12-26", "Q23"),
        ("Q7", "A Star Is Born", "Q14", "1980-01-01", "Q23"),
        ("Q8", "A Star Is Born", "Q15", "2018-10-05", "Q23"),
        ("Q60", "Pulp Fiction", "Q16", "1994-10-14", "Q23"),
        ("Q61", "Her", "Q18", "2013-12-18", "Q23"),
    ]:
        _label(g, _e(qid), title)
        _add(g, _e(qid), _p("P31"), film)
        _add(g, _e(qid), _p("P57"), _e(director))
        _add(g, _e(qid), _p("P136"), _e(genre))
        _add(g, _e(qid), _p("P577"), _date(date))
    # A second release date: "the two earliest" must still list Following once.
    _add(g, _e("Q3"), _p("P577"), _date("1999-04-02"))
    # Lowercase titles containing cue words ("music", "kid"); "The Sound" is
    # a trap for reading "the sound of music" as "the sound" + "music".
    for qid, title, director, name in [
        ("Q62", "The Sound of Music", "Q63", "Robert Wise"),
        ("Q64", "The Sound", "Q65", "Wrong Director"),
        ("Q66", "The Kid", "Q67", "Charlie Chaplin"),
    ]:
        _label(g, _e(qid), title)
        _add(g, _e(qid), _p("P57"), _e(director))
        _label(g, _e(director), name)
    _add(g, _e("Q62"), _p("P31"), film)
    _add(g, _e("Q64"), _p("P31"), film)
    _add(g, _e("Q66"), _p("P31"), _e("Q226730"))  # only typed "silent film"
    # Wes Anderson: four films (one unlabeled, rated lowest), two labelled
    # ones tied on rating, and more produced non-film entities than films.
    _label(g, _e("Q80"), "Wes Anderson")
    for qid, title, date, rating in [
        ("Q81", "Rushmore", "1998-12-11", "7.7"),
        ("Q82", None, "2001-10-05", "7.6"),
        ("Q83", "Moonrise Kingdom", "2012-05-16", "7.8"),
        ("Q89", "Bottle Rocket", "1996-02-21", "7.7"),
    ]:
        if title:
            _label(g, _e(qid), title)
        _add(g, _e(qid), _p("P31"), film)
        _add(g, _e(qid), _p("P57"), _e("Q80"))
        _add(g, _e(qid), _p("P577"), _date(date))
        _add(g, _e(qid), URIRef("http://ddis.ch/atai/rating"), Literal(rating, datatype=XSD.decimal))
    for qid in ("Q84", "Q85", "Q86", "Q87", "Q88"):
        _label(g, _e(qid), f"Series {qid}")
        _add(g, _e(qid), _p("P31"), _e("Q5398426"))  # television series
        _add(g, _e(qid), _p("P162"), _e("Q80"))
    _add(g, _e("Q1"), URIRef("http://ddis.ch/atai/rating"), Literal("8.8", datatype=XSD.decimal))
    # A name as close to "Christopher Nolen" as Nolan is (fuzzy tie).
    _label(g, _e("Q90"), "Christopher Olsen")
    _add(g, _e("Q5"), _p("P161"), _e("Q90"))
    _label(g, _e("Q91"), "Hans Zimmer")
    _add(g, _e("Q1"), _p("P86"), _e("Q91"))
    _add(g, _e("Q2"), _p("P86"), _e("Q91"))
    # Linking traps: punctuation-only differences, sequels, short titles,
    # numeric titles, "&", possessives, and an "unknown value" director.
    animated = _e("Q202866")
    for qid, title, kind, director, name in [
        ("Q100", "Up", animated, "Q120", "Pete Docter"),
        ("Q101", "Up!", film, "Q121", "Russ Meyer"),
        ("Q102", "Help!", film, "Q122", "Richard Lester"),
        ("Q103", "The Help", film, "Q123", "Tate Taylor"),
        ("Q104", "Toy Story", animated, "Q124", "John Lasseter"),
        ("Q105", "Toy Story 2", animated, "Q125", "Ash Brannon"),
        ("Q106", "The Godfather", film, "Q126", "Francis Ford Coppola"),
        ("Q107", "The Godfather Part II", film, "Q126", "Francis Ford Coppola"),
        ("Q108", "Psycho", film, "Q127", "Alfred Hitchcock"),
        ("Q109", "Mr. & Mrs. Smith", film, "Q128", "Doug Liman"),
        ("Q110", "1917", film, "Q129", "Sam Mendes"),
        ("Q111", "Schindler's List", film, "Q130", "Steven Spielberg"),
        ("Q112", "What's Eating Gilbert Grape", film, "Q131", "Lasse Hallström"),
    ]:
        _label(g, _e(qid), title)
        _add(g, _e(qid), _p("P31"), kind)
        _add(g, _e(qid), _p("P57"), _e(director))
        _label(g, _e(director), name)
    # (Fictional dates after 1977: Star Wars stays the earliest film here.)
    _add(g, _e("Q106"), _p("P577"), _date("1982-03-15"))
    _add(g, _e("Q107"), _p("P577"), _date("1984-12-12"))
    _add(g, _e("Q110"), _p("P161"), _e("Q132"))
    _label(g, _e("Q132"), "George MacKay")
    _label(g, _e("Q133"), "The Director")  # a fictional person, not a film
    _add(g, _e("Q133"), _p("P31"), _e("Q15632617"))
    _label(g, _e("Q114"), "Lost Film")
    _add(g, _e("Q114"), _p("P31"), film)
    _add(g, _e("Q114"), _p("P57"), URIRef("http://www.wikidata.org/.well-known/genid/abc123"))
    _add(g, _e("Q4"), _p("P750"), _e("Q52"))
    _label(g, _e("Q52"), "Warner Bros.")
    # Origin vs. producers' citizenship, nominations vs. wins, sequels,
    # parents, filming places, and a second cast member for Star Wars.
    _add(g, _e("Q1"), _p("P495"), _e("Q30"))
    _add(g, _e("Q1"), _p("P162"), _e("Q134"))
    _label(g, _e("Q134"), "Emma Thomas")
    _add(g, _e("Q134"), _p("P27"), _e("Q135"))
    _label(g, _e("Q135"), "Canada")
    _add(g, _e("Q6"), _p("P1411"), _e("Q42"))
    _label(g, _e("Q42"), "Academy Award for Best Picture")
    _add(g, _e("Q106"), _p("P156"), _e("Q107"))
    _add(g, _e("Q107"), _p("P155"), _e("Q106"))
    _label(g, _e("Q140"), "Sofia Coppola")
    _add(g, _e("Q140"), _p("P22"), _e("Q126"))
    _add(g, _e("Q140"), _p("P25"), _e("Q141"))
    _label(g, _e("Q141"), "Eleanor Coppola")
    _add(g, _e("Q2"), _p("P915"), _e("Q31"))
    _add(g, _e("Q5"), _p("P161"), _e("Q12"))
    # A non-film entity with the remake's label must not join its answers.
    _label(g, _e("Q9"), "A Star Is Born")
    _add(g, _e("Q9"), _p("P31"), _e("Q482994"))
    _add(g, _e("Q9"), _p("P57"), _e("Q19"))
    for qid, name in [
        ("Q10", "Christopher Nolan"), ("Q11", "Greta Gerwig"), ("Q12", "George Lucas"),
        ("Q13", "Paul Thomas Anderson"), ("Q14", "Frank Pierson"), ("Q15", "Bradley Cooper"),
        ("Q17", "Margot Robbie"), ("Q18", "Spike Jonze"), ("Q19", "Album Director"),
    ]:
        _label(g, _e(qid), name)
    # Q16 (Pulp Fiction's director) deliberately has no label.
    _label(g, _e("Q20"), "science fiction film")
    _label(g, _e("Q21"), "war film")
    _label(g, _e("Q22"), "comedy film")
    _label(g, _e("Q23"), "drama film")
    _label(g, _e("Q58"), "Wrote")  # a decoy label must not confuse cue matching
    _add(g, _e("Q1"), _p("P58"), _e("Q10"))
    _add(g, _e("Q10"), _p("P27"), _e("Q30"))
    _label(g, _e("Q30"), "United Kingdom")
    _add(g, _e("Q10"), _p("P19"), _e("Q31"))
    _label(g, _e("Q31"), "London")
    _add(g, _e("Q10"), _p("P569"), _date("1970-07-30"))
    _add(g, _e("Q11"), _p("P19"), _e("Q32"))
    _label(g, _e("Q32"), "Sacramento")
    for award, name in [("Q40", "Academy Award for Best Actor"),
                        ("Q41", "Academy Award for Best Cinematography")]:
        _add(g, _e("Q6"), _p("P166"), _e(award))
        _label(g, _e(award), name)
    _add(g, _e("Q1"), _p("P1657"), _e("Q50"))
    _label(g, _e("Q50"), "PG-13")
    _add(g, _e("Q4"), _p("P272"), _e("Q51"))
    _label(g, _e("Q51"), "Warner Bros. Pictures")
    _add(g, _e("Q4"), _p("P162"), _e("Q17"))
    for pid, text in [("P57", "director"), ("P136", "genre"), ("P577", "publication date"),
                      ("P1657", "MPA film rating"), ("P272", "production company")]:
        _label(g, _p(pid), text)
    # Round four: a cast member of two Wes Anderson films, an award class,
    # box office and IMDb ID, and someone who acts more than they direct.
    _label(g, _e("Q150"), "Bill Murray")
    for qid in ("Q81", "Q83"):
        _add(g, _e(qid), _p("P161"), _e("Q150"))
    _label(g, _e("Q170"), "Academy Awards")
    for award in ("Q40", "Q41"):
        _add(g, _e(award), _p("P31"), _e("Q170"))
    # As in the real graph: box office as xsd:float, ratings as xsd:decimal.
    _add(g, _e("Q1"), _p("P2142"), Literal("836848102.0", datatype=XSD.float))
    _add(g, _e("Q2"), URIRef("http://ddis.ch/atai/rating"), Literal("7.0", datatype=XSD.decimal))
    _add(g, _e("Q1"), _p("P345"), Literal("tt1375666"))
    # Round five: a third Godfather film (the second is now a middle film),
    # an award class given itself as the award, and a horror film.
    _label(g, _e("Q115"), "The Godfather Part III")
    _add(g, _e("Q115"), _p("P31"), film)
    _add(g, _e("Q107"), _p("P156"), _e("Q115"))
    _add(g, _e("Q115"), _p("P155"), _e("Q107"))
    _add(g, _e("Q17"), _p("P166"), _e("Q170"))
    _label(g, _e("Q24"), "horror film")
    _add(g, _e("Q114"), _p("P136"), _e("Q24"))
    _label(g, _e("Q160"), "Jane Roe")
    for qid, title in [("Q161", "Acted One"), ("Q162", "Acted Two"), ("Q163", "Acted Three"),
                       ("Q164", "Directed One")]:
        _label(g, _e(qid), title)
        _add(g, _e(qid), _p("P31"), film)
        _add(g, _e(qid), _p("P57" if qid == "Q164" else "P161"), _e("Q160"))
    return build_engine(g)


def test_normalize_strips_accents_case_and_punctuation():
    assert normalize("  Amélie: The   Film! ") == "amelie the film"


def test_entity_index_exact_and_without_leading_the():
    g = Graph()
    _label(g, _e("Q1"), "The Hunt")
    index = build_entity_index(g)
    assert index.candidates("the hunt") == [_e("Q1")]
    assert index.candidates("Hunt") == [_e("Q1")]


def test_forward_lookup(engine):
    assert answer(engine, "Who directed Inception?") == factual("Christopher Nolan")


def test_forward_lookup_with_noun_phrasing(engine):
    assert answer(engine, "Who is the director of Inception?") == factual("Christopher Nolan")


def test_typo_in_title_is_tolerated(engine):
    assert answer(engine, "Who directed Inceptoin?") == factual("Christopher Nolan")


def test_quoted_title(engine):
    assert answer(engine, 'Who directed the movie "Dunkirk"?') == factual("Christopher Nolan")


def test_inverse_relation_lists_all_entities(engine):
    reply = answer(engine, "Which movies were directed by Christopher Nolan?")
    assert answers_of(reply) == {"Inception", "Dunkirk", "Following"}


def test_inverse_relation_other_phrasing(engine):
    assert answer(engine, "What films did Greta Gerwig direct?") == factual("Barbie")


def test_count(engine):
    assert answer(engine, "How many movies did Christopher Nolan direct?") == factual("3")


def test_superlative_earliest(engine):
    assert answer(engine, "What is the earliest film?") == factual("Star Wars")


def test_superlative_latest_with_constraint(engine):
    assert answer(engine, "What is the latest film directed by Christopher Nolan?") == (
        factual("Dunkirk")
    )


def test_top_n_lists_each_film_once_even_with_several_release_dates(engine):
    reply = answer(engine, "What are the two earliest films directed by Christopher Nolan?")
    assert reply == factual("Following", "Inception")


def test_year_filter(engine):
    reply = answer(engine, "Which movies directed by Christopher Nolan were released after 2000?")
    assert answers_of(reply) == {"Inception", "Dunkirk"}


def test_decade_filter(engine):
    reply = answer(engine, "Which films directed by Christopher Nolan came out in the 2010s?")
    assert answers_of(reply) == {"Inception", "Dunkirk"}


def test_short_decade_filter(engine):
    reply = answer(engine, "Which films did Christopher Nolan direct in the '90s?")
    assert reply == factual("Following")


def test_negation(engine):
    reply = answer(engine, "Which films directed by Christopher Nolan are not war films?")
    assert reply == factual("Inception")


def test_date_answer_is_plain_iso(engine):
    assert answer(engine, "When was Dunkirk released?") == factual("2017-07-21")


@pytest.mark.parametrize(
    "question",
    [
        "In which year did Inception come out?",
        "What year was Inception released?",
        "Which year did Inception premiere?",
        "What is the release year of Inception?",
    ],
)
def test_year_questions_ask_for_the_release_date(engine, question):
    assert answer(engine, question) == factual("2010-07-16")


def test_chained_relations(engine):
    assert answer(engine, "What is the nationality of the screenwriter of Inception?") == (
        factual("United Kingdom")
    )


def test_cue_word_inside_title_is_not_a_relation(engine):
    assert answer(engine, "Who directed Star Wars?") == factual("George Lucas")


def test_lowercase_title_with_a_cue_word(engine):
    assert answer(engine, "who directed star wars?") == factual("George Lucas")


def test_lowercase_title_with_a_cue_word_beats_a_shorter_title(engine):
    assert answer(engine, "who directed the sound of music?") == factual("Robert Wise")


def test_lowercase_title_of_a_film_typed_only_as_silent_film(engine):
    assert answer(engine, "who directed the kid?") == factual("Charlie Chaplin")


def test_filler_word_titles(engine):
    assert answer(engine, "Who directed Her?") == factual("Spike Jonze")
    assert answer(engine, "who directed her?") == factual("Spike Jonze")


def test_yes_no_questions(engine):
    assert answer(engine, "Did Christopher Nolan direct Inception?") == "Yes."
    assert answer(engine, "Did Greta Gerwig direct Inception?") == "No."


def test_gibberish_gets_friendly_reply_not_exception(engine):
    assert answer(engine, "asdf qwer zxcv") == NOT_UNDERSTOOD_REPLY


@pytest.mark.parametrize("message", ["Hello", "Thanks!", "Inception", "Christopher Nolan"])
def test_a_bare_name_or_greeting_is_not_a_question(engine, message):
    assert answer(engine, message) == NOT_UNDERSTOOD_REPLY


def test_films_by_a_name_without_a_relation_word(engine):
    reply = answer(engine, "Show me Christopher Nolan movies.")
    assert answers_of(reply) == {"Inception", "Dunkirk", "Following"}


@pytest.mark.parametrize(
    "prefix",
    [
        "Please answer this question with a factual approach: ",
        "Please answer this question with an embedding approach: ",
        "Please answer this question: ",
        "please answer this question with a factual approach:",
        "Please answer the following question - ",
    ],
)
def test_grader_prefix_is_ignored(engine, prefix):
    assert answer(engine, prefix + "Who directed 'Inception'?") == factual("Christopher Nolan")


@pytest.mark.parametrize(
    "question",
    [
        "Can you tell me who directed Barbie?",
        "Could you please tell me who directed Barbie?",
        "Do you know who directed Barbie?",
        "I'd like to know who directed Barbie.",
        "Hello! Who directed Barbie?",
        "Please, who directed Barbie?",
        '"Who directed Barbie?"',
    ],
)
def test_polite_preambles_are_ignored(engine, question):
    assert answer(engine, question) == factual("Greta Gerwig")


def test_strip_preamble_keeps_titles_that_look_like_greetings():
    assert strip_preamble("Hello Dolly was directed by whom?") == "Hello Dolly was directed by whom?"
    assert strip_preamble("Please Give was directed by whom?") == "Please Give was directed by whom?"
    assert strip_preamble("Who directed Inception?") == "Who directed Inception?"


def test_title_followed_by_a_verb(engine):
    reply = answer(engine, "Which awards did the movie 'There Will Be Blood' receive?")
    assert answers_of(reply) == {
        "Academy Award for Best Actor",
        "Academy Award for Best Cinematography",
    }


def test_misspelled_title_followed_by_a_verb(engine):
    reply = answer(engine, "Which awards did There Will Be Bloood receive?")
    assert len(answers_of(reply)) == 2


def test_count_over_a_forward_relation(engine):
    assert answer(engine, "How many awards did There Will Be Blood receive?") == factual("2")


def test_when_born_asks_for_the_date_not_the_place(engine):
    assert answer(engine, "When was Christopher Nolan born?") == factual("1970-07-30")
    assert answer(engine, "Where was Christopher Nolan born?") == factual("London")
    assert answer(engine, "What is the birth date of Christopher Nolan?") == factual("1970-07-30")
    # No date of birth in the graph: say so instead of giving the birthplace.
    assert answer(engine, "When was Greta Gerwig born?") == NO_ANSWER_REPLY


def test_mpaa_rating(engine):
    assert answer(engine, "What is the MPAA rating of Inception?") == factual("PG-13")


def test_company_versus_producer(engine):
    assert answer(engine, "Which company produced Barbie?") == factual("Warner Bros. Pictures")
    assert answer(engine, "Who produced Barbie?") == factual("Margot Robbie")


def test_unlabeled_entity_is_shown_by_its_id(engine):
    assert answer(engine, "Who directed Pulp Fiction?") == factual("Q16")


def test_remakes_with_the_same_title_are_answered_together(engine):
    reply = answer(engine, "Who directed A Star Is Born?")
    assert answers_of(reply) == {"Frank Pierson", "Bradley Cooper"}
    reply = answer(engine, "When was A Star Is Born released?")
    assert answers_of(reply) == {"1980-01-01", "2018-10-05"}


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Which films by Christopher Nolan came out after 2000?", {"Inception", "Dunkirk"}),
        ("Which films released after 2000 were directed by Christopher Nolan?",
         {"Inception", "Dunkirk"}),
        ("Which films directed by Christopher Nolan were released between 2000 and 2015?",
         {"Inception"}),
        ("Which films directed by Christopher Nolan came out later than 2012?", {"Dunkirk"}),
        ("Which films did Christopher Nolan direct in 2010 or later?", {"Inception", "Dunkirk"}),
        ("Which films directed by Christopher Nolan came out in the 90's?", {"Following"}),
        ("Which film directed by Christopher Nolan came out first?", {"Following"}),
        ("Which film directed by Christopher Nolan was released most recently?", {"Dunkirk"}),
        ("What were the first two films directed by Christopher Nolan?",
         {"Following", "Inception"}),
        ("What is the highest rated movie of 2010?", {"Inception"}),
    ],
)
def test_release_date_phrasings_with_filters_and_sorting(engine, question, expected):
    assert answers_of(answer(engine, question)) == expected


def test_when_question_with_a_superlative_answers_the_date(engine):
    reply = answer(engine, "When was the first film directed by Christopher Nolan released?")
    assert reply == factual("1998-09-12")


def test_trailing_words_after_the_entity(engine):
    assert answer(engine, "How many films did Christopher Nolan direct in total?") == factual("3")
    assert answer(engine, "What films has Greta Gerwig directed so far?") == factual("Barbie")


def test_companies_produce_and_make_films(engine):
    assert answer(engine, "Which films were produced by Warner Bros. Pictures?") == factual("Barbie")
    assert answer(engine, "How many movies did Warner Bros. Pictures produce?") == factual("1")
    assert answer(engine, "Which films did Warner Bros. Pictures make?") == factual("Barbie")


def test_misspelled_name_prefers_the_entity_that_fits_the_relation(engine):
    assert answer(engine, "How many films did Christopher Nolen direct?") == factual("3")


def test_unlabeled_films_only_when_nothing_else_answers(engine):
    # Like the graders' label-based SPARQL: no IDs next to labelled answers ...
    reply = answer(engine, "Which films did Wes Anderson direct?")
    assert answers_of(reply) == {"Rushmore", "Moonrise Kingdom", "Bottle Rocket"}
    # ... but an ID rather than nothing.
    assert answer(engine, "Which films did Wes Anderson direct in 2001?") == factual("Q82")
    # Counts include every film.
    assert answer(engine, "How many films did Wes Anderson direct?") == factual("4")


def test_ties_at_the_cut_off_are_kept(engine):
    reply = answer(engine, "What is the lowest rated film directed by Wes Anderson?")
    assert answers_of(reply) == {"Rushmore", "Bottle Rocket"}
    reply = answer(engine, "What are the top 2 rated films directed by Wes Anderson?")
    assert answers_of(reply) == {"Moonrise Kingdom", "Rushmore", "Bottle Rocket"}


def test_films_by_a_person_count_only_films(engine):
    # Wes Anderson produced five TV series but directed three films.
    assert answer(engine, "What is the newest film by Wes Anderson?") == factual("Moonrise Kingdom")


def test_wrote_the_music_is_the_composer(engine):
    assert answer(engine, "Who wrote the music for Inception?") == factual("Hans Zimmer")
    reply = answer(engine, "What films did Hans Zimmer write the music for?")
    assert answers_of(reply) == {"Inception", "Dunkirk"}


def test_received_award_inverse(engine):
    reply = answer(engine, "Which films received the Academy Award for Best Actor?")
    assert reply == factual("There Will Be Blood")


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Who directed Up?", "Pete Docter"),  # not "Up!"
        ("Who directed Help!?", "Richard Lester"),  # not "The Help"
        ("Who directed Toy Story Two?", "Ash Brannon"),
        ("Who directed Pyscho?", "Alfred Hitchcock"),  # short title, swapped letters
        ("Who directed Mr and Mrs Smith?", "Doug Liman"),
        ("Who directed Schindlers List?", "Steven Spielberg"),
        ("who directed what's eating gilbert grape", "Lasse Hallström"),
        ("Who are the actors in 1917?", "George MacKay"),
        ("Which person directed Barbie?", "Greta Gerwig"),
        ("Which company distributed Barbie?", "Warner Bros."),
    ],
)
def test_entity_linking_traps(engine, question, expected):
    assert answer(engine, question) == factual(expected)


def test_misspelled_sequel_is_not_its_prequel(engine):
    assert answer(engine, "When was The Godfather Part 2 released?") == factual("1984-12-12")


@pytest.mark.parametrize(
    "question",
    ["WHO IS THE DIRECTOR OF INCEPTION?", "Who Is The Director Of Inception?"],
)
def test_all_caps_and_title_case_questions(engine, question):
    assert answer(engine, question) == factual("Christopher Nolan")


def test_questions_wrapped_in_quotes(engine):
    assert answer(engine, "'Who directed Inception?'") == factual("Christopher Nolan")
    assert answer(engine, '"Did Christopher Nolan direct Inception?"') == "Yes."


def test_unknown_value_nodes_are_not_shown(engine):
    assert answer(engine, "Who directed Lost Film?") == NO_ANSWER_REPLY


def test_trailing_when_asks_for_the_date(engine):
    assert answer(engine, "Christopher Nolan was born when?") == factual("1970-07-30")


def test_a_year_picks_one_version_of_a_remake(engine):
    assert answer(engine, "Who directed the 2018 film A Star Is Born?") == factual("Bradley Cooper")
    assert answer(engine, "Who directed A Star Is Born (1980)?") == factual("Frank Pierson")


@pytest.mark.parametrize(
    "question,expected",
    [
        # Framing words around an understood question.
        ("What is the official release date of Inception?", {"2010-07-16"}),
        ("When was Inception released in cinemas?", {"2010-07-16"}),
        # A second cue only rephrases the first: origin, not producers' nationality.
        ("Which country produced Inception?", {"United Kingdom"}),
        # Two relations, same entity.
        ("Which films were written and directed by Christopher Nolan?", {"Inception"}),
        ("Which films did Christopher Nolan direct but not write?", {"Dunkirk", "Following"}),
        # Nominations, not wins.
        ("Which awards was There Will Be Blood nominated for?", {"Academy Award for Best Picture"}),
        # Negation of a year filter, of a mention before its cue, and "didnt".
        ("Which films directed by Christopher Nolan were not released in the 2010s?", {"Following"}),
        ("Which films directed by Christopher Nolan don't have Hans Zimmer as composer?",
         {"Following"}),
        ("Which films directed by Christopher Nolan didnt have music by Hans Zimmer?",
         {"Following"}),
        ("Which films directed by Christopher Nolan are not sci-fi films?", {"Dunkirk", "Following"}),
        # A genre and a name in the same stretch of text; two names.
        ("Which war films did Christopher Nolan direct?", {"Dunkirk", "Following"}),
        ("Which films star Christopher Olsen and George Lucas?", {"Star Wars"}),
        # Parents are father and mother.
        ("Who are the parents of Sofia Coppola?", {"Francis Ford Coppola", "Eleanor Coppola"}),
        # Sequels in both directions; "from" decided by the question word.
        ("Which film followed The Godfather?", {"The Godfather Part II"}),
        ("What is The Godfather Part II a sequel to?", {"The Godfather"}),
        ("Where is Inception from?", {"United Kingdom"}),
        # When/where questions get dates/places only.
        ("What year was Christopher Nolan born in?", {"1970-07-30"}),
        ("When did Christopher Nolan direct his first film?", {"1998-09-12"}),
        # Counting people, not films.
        ("How many people were born in London?", {"1"}),
    ],
)
def test_round_three_phrasings(engine, question, expected):
    assert answers_of(answer(engine, question)) == expected


@pytest.mark.parametrize(
    "question",
    [
        "What year was Greta Gerwig born in?",  # no date of birth: not her birthplace
        "When was Dunkirk filmed?",  # filming places, no filming dates
        "Where was Inception released?",  # release dates, no release places
    ],
)
def test_question_word_never_gets_the_wrong_kind_of_answer(engine, question):
    assert answer(engine, question) == NO_ANSWER_REPLY


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Was Christopher Olsen in Star Wars?", "Yes."),
        ("Is Inception a science fiction film?", "Yes."),
        ("Is Dunkirk a comedy film?", "No."),
        ("Did Bradley Cooper direct A Star Is Born?", "Yes."),  # the other version
        ("Did George Lucas direct A Star Is Born?", "No."),
    ],
)
def test_yes_no_without_a_relation_word_and_with_remakes(engine, question, expected):
    assert answer(engine, question) == expected


@pytest.mark.parametrize(
    "question,expected",
    [
        # A year that picks a version keeps the release-date question.
        ("When was the 2018 film A Star Is Born released?", "2018-10-05"),
        ("When was A Star Is Born (1980) released?", "1980-01-01"),
        # "How much ... make" is the box office; "IMDb number" is not a count.
        ("How much did Inception make?", "836848102"),
        ("What did Inception make at the box office?", "836848102"),
        ("How much money did Inception earn?", "836848102"),
        ("What is the IMDb number of Inception?", "tt1375666"),
        # "IMDb rating" / "user rating" is the rating; a decimal keeps its ".0".
        ("What is the IMDb rating of Inception?", "8.8"),
        ("What is the user rating of Dunkirk?", "7.0"),
        ("What is the average rating of Dunkirk?", "7.0"),
        # The film directed second, the director of a film's sequel.
        ("Which film did Wes Anderson direct last?", "Moonrise Kingdom"),
        ("Who directed the sequel to The Godfather?", "Francis Ford Coppola"),
        ("What is the sequel to The Godfather?", "The Godfather Part II"),
        ("What is the prequel of The Godfather Part II?", "The Godfather"),
        # "In which films did X act/appear?": the "in" comes first.
        ("In which films did George Lucas act?", "Star Wars"),
        ("In which movies did George Lucas appear?", "Star Wars"),
        ("Which films feature George Lucas?", "Star Wars"),
    ],
)
def test_round_four_lookups(engine, question, expected):
    assert answer(engine, question) == factual(expected)


@pytest.mark.parametrize(
    "question,expected",
    [
        # A trailing "not", a name before the second relation, "with".
        ("Which Wes Anderson films was Bill Murray not in?", {"Bottle Rocket"}),
        ("Which films did Wes Anderson direct starring Bill Murray?", {"Rushmore", "Moonrise Kingdom"}),
        ("Which films did Wes Anderson direct with Bill Murray?", {"Rushmore", "Moonrise Kingdom"}),
        ("Which films star both Bill Murray and Wes Anderson?", None),  # he only directs
        # Named films left out; pronouns for the name before.
        ("Which films did Wes Anderson direct except Rushmore?", {"Moonrise Kingdom", "Bottle Rocket"}),
        ("Which Christopher Nolan films were not written by him?", {"Dunkirk", "Following"}),
        ("Which films did Christopher Nolan direct that he also wrote?", {"Inception"}),
        # Several years: any of them, or none of them.
        ("Which films did Christopher Nolan direct in 2010 or 2017?", {"Inception", "Dunkirk"}),
        ("Which Christopher Nolan films were not released in 2010 and not in 2017?", {"Following"}),
        # A misspelled name with an equally close other name: the director.
        ("Which Christopher Nolen films came out after 2000?", {"Inception", "Dunkirk"}),
        # Award classes: "Oscars" are the awards that are Academy Awards.
        ("Which Oscars did There Will Be Blood win?",
         {"Academy Award for Best Actor", "Academy Award for Best Cinematography"}),
        ("How many Oscars did There Will Be Blood win?", {"2"}),
        # "films by X": what X directed, though X acted in more films.
        ("Movies by Jane Roe", {"Directed One"}),
        ("Which films did Jane Roe act in?", {"Acted One", "Acted Two", "Acted Three"}),
    ],
)
def test_round_four_searches(engine, question, expected):
    reply = answer(engine, question)
    if expected is None:
        assert reply in (NO_ANSWER_REPLY, NOT_UNDERSTOOD_REPLY)
    else:
        assert answers_of(reply) == expected


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Was Inception released in 2010?", "Yes."),
        ("Was Inception released in 2011?", "No."),
        ("Is Inception from 2010?", "Yes."),
        ("Is Christopher Nolan a director?", "Yes."),
        ("Is Greta Gerwig a composer?", "No."),
        ("Did Christopher Nolan direct any films before 2000?", "Yes."),
        ("Did Christopher Nolan direct any films before 1990?", "No."),
        ("Are there any war films directed by Christopher Nolan?", "Yes."),
        ("Has Greta Gerwig directed any war films?", "No."),
        # Two relations through a film.
        ("Did Hans Zimmer write the music for a film directed by Christopher Nolan?", "Yes."),
        ("Did Hans Zimmer write the music for a film directed by Greta Gerwig?", "No."),
        ("Did Bill Murray star in a film directed by Wes Anderson?", "Yes."),
        # Both relations must hold.
        ("Did Christopher Nolan write and direct Inception?", "Yes."),
        ("Did Christopher Nolan write and direct Dunkirk?", "No."),
        ("Is it true that Christopher Nolan directed Inception?", "Yes."),
        # Award classes.
        ("Did There Will Be Blood win an Oscar?", "Yes."),
        ("Did There Will Be Blood win an Academy Award?", "Yes."),
        ("Did Inception win an Oscar?", "No."),
    ],
)
def test_round_four_yes_no(engine, question, expected):
    assert answer(engine, question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "How many are there?",  # nothing to count
        "I love movies",  # chit-chat, not a search
        "Nice movie",
        "Which actors starred in films directed by Christopher Nolan?",  # two steps
        "Which films were released before 1990 or after 2015?",  # "or" between filters
    ],
)
def test_round_four_not_understood(engine, question):
    assert answer(engine, question) == NOT_UNDERSTOOD_REPLY


@pytest.mark.parametrize(
    "question,expected",
    [
        # Sequels by word order, also for a middle film that has both neighbours.
        ("What is the sequel to The Godfather Part II?", factual("The Godfather Part III")),
        ("What is the prequel to The Godfather Part II?", factual("The Godfather")),
        ("Which film follows The Godfather Part II?", factual("The Godfather Part III")),
        ("Which film is followed by The Godfather Part II?", factual("The Godfather")),
        ("What is The Godfather Part III a sequel to?", factual("The Godfather Part II")),
        ("Is The Godfather the sequel to The Godfather Part II?", "No."),
        ("Is The Godfather Part III the sequel to The Godfather Part II?", "Yes."),
        # Award classes in searches, and the class itself given as the award.
        ("Which films won an Oscar?", factual("There Will Be Blood")),
        ("Did Margot Robbie win an Oscar?", "Yes."),
        # A year with "born" is the date of birth, not a birthplace.
        ("Was Christopher Nolan born in 1970?", "Yes."),
        ("Was Christopher Nolan born in 1971?", "No."),
        # A mention that describes films is not the other side of a yes/no.
        ("Was any Christopher Nolan film scored by Hans Zimmer?", "Yes."),
        ("Was any Greta Gerwig film scored by Hans Zimmer?", "No."),
        ("Did Christopher Olsen and George Lucas star together in a film?", "Yes."),
        # A genre named without "film".
        ("Is Barbie a comedy?", "Yes."),
        ("Is Dunkirk a comedy?", "No."),
        ("Is Lost Film a horror movie?", "Yes."),
        # Several excluded films; decades joined by "or"; "anything".
        ("Which films did Wes Anderson direct except Rushmore and Bottle Rocket?",
         factual("Moonrise Kingdom")),
        ("Has Greta Gerwig directed anything since 2020?", "Yes."),
    ],
)
def test_round_five(engine, question, expected):
    assert answer(engine, question) == expected


def test_decades_joined_by_or_are_either(engine):
    reply = answer(engine, "Which films did Christopher Nolan direct in the 1990s or 2010s?")
    assert answers_of(reply) == {"Following", "Inception", "Dunkirk"}


@pytest.mark.parametrize(
    "question",
    [
        "Who starred with George Lucas?",  # co-stars: two steps
        "Did Christopher Nolan direct Inception and write Barbie?",  # never half an answer
    ],
)
def test_round_five_not_understood(engine, question):
    assert answer(engine, question) == NOT_UNDERSTOOD_REPLY


def test_the_prequel_of_a_first_film_is_not_its_sequel(engine):
    assert answer(engine, "What is the prequel of The Godfather?") == NO_ANSWER_REPLY


def test_requests_starting_like_yes_no_questions_are_answered(engine):
    assert answer(engine, "Can you list the films directed by Greta Gerwig?") == factual("Barbie")
    assert answer(engine, "Do you know the director of Barbie?") == factual("Greta Gerwig")


def test_lexicon_recognises_year_lists():
    spans = Lexicon().scan("films released in 2010 or 2014")
    assert [(s.kind, s.payload) for s in spans if s.kind == "year"] == [
        ("year", [("in", (2010, 2014))])
    ]


def test_lexicon_recognises_decades():
    spans = Lexicon().scan("which films came out in the 1990s?")
    assert [(s.kind, s.payload) for s in spans if s.kind == "year"] == [
        ("year", [(">=", 1990), ("<", 2000)])
    ]


@pytest.fixture(scope="module")
def real_engine(real_graph) -> NlqEngine:
    return build_engine(real_graph)


P1 = "Please answer this question with a factual approach: "
P2 = "Please answer this question: "

# (question, substrings that must all appear in the reply)
REAL_CASES = [
    # Course slide examples, with the graders' prefix
    (P1 + "Who wrote the screenplay for 'The Handmaiden'?", ["Jeong Seo-kyeong", "Park Chan-wook"]),
    (P1 + "What are the countries of origin of 'Interstellar'?", ["United States", "United Kingdom"]),
    (P1 + "When did the movie 'Manchester by the Sea' come out?", ["2016-01-23"]),
    (P1 + "Which movie directed by 'Sofia Coppola' has the earliest release date?",
     ["The Virgin Suicides"]),
    (P1 + "Which awards did the movie 'There Will Be Blood' receive?",
     ["Academy Award for Best Actor", "Academy Award for Best Cinematography",
      "Amanda Award for Best Foreign Feature Film"]),
    (P2 + "Who is the composer of 'The Father'?", ["Ludovico Einaudi"]),
    ("Who directed the movie Inception?", ["Christopher Nolan"]),
    # Stage 1 grading questions, in natural language
    ("Who is the director of Get Out?", ["Jordan Peele"]),
    ("What is the genre of The Hunt?", ["drama film"]),
    ("When was Another Round released?", ["2020-09-24"]),
    ("What is the IMDb ID of Moonlight?", ["tt4975722"]),
    ("Who produced Her?", ["Megan Ellison", "Vincent Landay", "Spike Jonze"]),
    ("How many movies did Greta Gerwig direct?", ["3"]),
    (
        "Which movies did Asghar Farhadi direct?",
        ["A Separation", "The Salesman", "About Elly", "The Past"],
    ),
    ("What is the nationality of the screenwriter of Darkest Hour?", ["New Zealand"]),
    ("What is the earliest film?", ["Vie et Passion du Christ"]),
    ("What is the lowest rated movie?", ["SpaceCamp 2"]),
    # Typos
    ("Who directed Insde Out?", ["Pete Docter"]),
    # Regressions from the Stage 2 review
    ("In which year did Inception come out?", ["2010-07-08"]),
    ("What year was Inception released?", ["2010-07-08"]),
    ("Which films directed by Steven Spielberg came out in the 1990s?", ["Schindler's List"]),
    ("How many awards did There Will Be Blood receive?", ["3"]),
    ("Which company produced Toy Story?", ["Pixar"]),
    ("What is the MPAA rating of The Godfather?", ["The factual answer is: R"]),
    ("who directed the sound of music?", ["Robert Wise"]),
    ("who directed the kid?", ["Charlie Chaplin"]),
    ("Who directed Pulp Fiction?", ["Q3772"]),
    ("Who directed A Star Is Born?", ["George Cukor", "Bradley Cooper"]),
    ("Who directed Dune?", ["Denis Villeneuve", "David Lynch"]),
]


@pytest.mark.slow
@pytest.mark.parametrize("question,expected", REAL_CASES)
def test_real_graph_questions(real_engine, question, expected):
    reply = answer(real_engine, question)
    for fragment in expected:
        assert fragment in reply, f"{question!r} -> {reply!r}"


@pytest.mark.slow
def test_real_graph_when_born_does_not_answer_a_place(real_engine):
    reply = answer(real_engine, "When was Christopher Nolan born?")
    assert "London" not in reply
