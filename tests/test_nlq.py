"""Tests for the Stage 2 natural-language question answering (`nlq/`).

Fast tests run against a small synthetic graph; the slow tests run the
course's example questions and the Stage 1 grading questions (rephrased in
natural language) against the real knowledge graph.
"""

import re

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS, XSD

from nlq.entities import build_entity_index, normalize
from nlq.nlq import (
    FACTUAL_ANSWER_PREFIX,
    MAX_ANSWERS,
    NlqEngine,
    build_engine,
    strip_instruction_prefix,
)
from nlq.nlq import answer as full_answer

WD = "http://www.wikidata.org/entity/"
WDT = "http://www.wikidata.org/prop/direct/"


def answer(engine: NlqEngine, question: str) -> str:
    """The reply without the "The factual answer is: " template prefix and
    the " (Q...)" after each entity, which test_answers_use_the_course_template
    checks once."""
    reply = full_answer(engine, question).removeprefix(FACTUAL_ANSWER_PREFIX)
    return re.sub(r" \(Q\d+\)", "", reply)


def _e(qid: str) -> URIRef:
    return URIRef(WD + qid)


def _p(pid: str) -> URIRef:
    return URIRef(WDT + pid)


def _add(g: Graph, s: URIRef, p: URIRef, o) -> None:
    g.add((s, p, o))


def _label(g: Graph, s: URIRef, text: str) -> None:
    g.add((s, RDFS.label, Literal(text)))


@pytest.fixture(scope="module")
def engine() -> NlqEngine:
    """Tiny graph: Nolan films (one new, one old), a Gerwig film, a genre."""
    g = Graph()
    film = _e("Q11424")
    _label(g, film, "film")
    for qid, title, director, date, genre in [
        ("Q1", "Inception", "Q10", "2010-07-16", "Q20"),
        ("Q2", "Dunkirk", "Q10", "2017-07-21", "Q21"),
        ("Q3", "Following", "Q10", "1998-09-12", "Q21"),
        ("Q4", "Barbie", "Q11", "2023-07-21", "Q22"),
        ("Q5", "Star Wars", "Q12", "1977-05-25", "Q20"),
        # A film titled like a genre word, plus a documentary and a
        # mockumentary (an exact genre label must not be fuzzy-matched).
        ("Q6", "Drama", "Q12", "2001-03-04", "Q23"),
        ("Q7", "Docu", "Q12", "2002-01-01", "Q24"),
        ("Q8", "Mock", "Q12", "2003-01-01", "Q25"),
        # A film titled "Western" and a film of the Western genre.
        ("Q9", "Western", "Q12", "2004-01-01", "Q23"),
        ("Q90", "Rio", "Q12", "2004-06-01", "Q26"),
        # Two genre entities for "romantic comedy": the plain label is used by
        # more films than the "... film" label and must win for bare words.
        ("Q91", "Rom A", "Q13", "2005-01-01", "Q27"),
        ("Q92", "Rom B", "Q13", "2006-01-01", "Q27"),
        ("Q93", "Rom C", "Q13", "2007-01-01", "Q28"),
    ]:
        _label(g, _e(qid), title)
        _add(g, _e(qid), _p("P31"), film)
        _add(g, _e(qid), _p("P57"), _e(director))
        _add(g, _e(qid), _p("P136"), _e(genre))
        _add(g, _e(qid), _p("P577"), Literal(date, datatype=XSD.date))
    _label(g, _e("Q10"), "Christopher Nolan")
    _label(g, _e("Q11"), "Greta Gerwig")
    _label(g, _e("Q12"), "George Lucas")
    _label(g, _e("Q20"), "science fiction film")
    _label(g, _e("Q21"), "war film")
    _label(g, _e("Q22"), "comedy film")
    _label(g, _e("Q23"), "drama film")
    _label(g, _e("Q24"), "documentary film")
    _label(g, _e("Q25"), "mockumentary")
    _label(g, _e("Q26"), "Western film")
    _label(g, _e("Q27"), "romantic comedy")
    _label(g, _e("Q28"), "romantic comedy film")
    _label(g, _e("Q13"), "Nora Ephron")
    _label(g, _e("Q58"), "Wrote")  # a decoy label must not confuse cue matching
    _add(g, _e("Q1"), _p("P58"), _e("Q10"))
    # Countries of origin: Inception and Dunkirk are British, Following American.
    _add(g, _e("Q1"), _p("P495"), _e("Q30"))
    _add(g, _e("Q2"), _p("P495"), _e("Q30"))
    _add(g, _e("Q3"), _p("P495"), _e("Q31"))
    _label(g, _e("Q31"), "United States")
    # More relations for the phrasing tests: cast, composer, language, box
    # office, narrative location and a person's occupation.
    for qid, label in [("Q14", "Actor One"), ("Q15", "Hans Z"), ("Q16", "English"),
                       ("Q17", "Brooklyn"), ("Q18", "film director")]:
        _label(g, _e(qid), label)
    _add(g, _e("Q1"), _p("P161"), _e("Q14"))
    _add(g, _e("Q1"), _p("P86"), _e("Q15"))
    _add(g, _e("Q1"), _p("P364"), _e("Q16"))
    _add(g, _e("Q1"), _p("P2142"), Literal(1000.0))
    _add(g, _e("Q2"), _p("P840"), _e("Q17"))
    _add(g, _e("Q10"), _p("P106"), _e("Q18"))
    # Animated films are typed "animated film" (a subclass of film).
    _label(g, _e("Q40"), "animated film")
    _add(g, _e("Q40"), _p("P279"), film)
    for qid, director, date in [("Q95", "Q13", "1900-01-01"), ("Q96", "Q13", "2009-05-29")]:
        _add(g, _e(qid), _p("P31"), _e("Q40"))
        _add(g, _e(qid), _p("P57"), _e(director))
        _add(g, _e(qid), _p("P577"), Literal(date, datatype=XSD.date))
    _label(g, _e("Q95"), "Toon")
    # Two films called "Same Name": the animated one is better connected.
    _label(g, _e("Q96"), "Same Name")
    _add(g, _e("Q96"), _p("P364"), _e("Q31"))  # extra connections, no genre
    _label(g, _e("Q97"), "Same Name")
    _add(g, _e("Q97"), _p("P31"), film)
    _add(g, _e("Q97"), _p("P57"), _e("Q12"))
    _add(g, _e("Q10"), _p("P27"), _e("Q30"))
    _label(g, _e("Q30"), "United Kingdom")
    for pid, text in [("P57", "director"), ("P136", "genre"), ("P577", "publication date")]:
        _label(g, _p(pid), text)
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
    assert answer(engine, "Who directed Inception?") == "Christopher Nolan"


def test_answers_use_the_course_template(engine):
    assert full_answer(engine, "Who directed Inception?") == (
        "The factual answer is: Christopher Nolan"
    )
    assert full_answer(engine, "How many movies did Christopher Nolan direct?") == (
        "The factual answer is: 3"
    )
    assert full_answer(engine, "Did Christopher Nolan direct Inception?") == "Yes."


def test_qids_come_back_when_switched_on(engine, monkeypatch):
    # Stage 2's automatic grader got "Label (QID)"; in-person Stage 3 gets labels only.
    import nlq.nlq

    monkeypatch.setattr(nlq.nlq, "SHOW_QIDS", True)
    assert full_answer(engine, "Who directed Inception?") == (
        "The factual answer is: Christopher Nolan (Q10)"
    )


def test_mentions_film_entity_finds_films_and_film_people(engine):
    from nlq.nlq import mentions_film_entity

    assert mentions_film_entity(engine, "who made Inception?")
    assert mentions_film_entity(engine, "Where is christopher nolan from?")  # two words: any case
    # One lowercase word is too weak a hint ("bread", "23" can be titles too).
    assert not mentions_film_entity(engine, "who made inception?")
    assert not mentions_film_entity(engine, "How do I bake bread?")


def test_forward_lookup_with_noun_phrasing(engine):
    assert answer(engine, "Who is the director of Inception?") == "Christopher Nolan"


def test_typo_in_title_is_tolerated(engine):
    assert answer(engine, "Who directed Inceptoin?") == "Christopher Nolan"


def test_quoted_title(engine):
    assert answer(engine, 'Who directed the movie "Dunkirk"?') == "Christopher Nolan"


def test_inverse_relation_lists_all_entities(engine):
    reply = answer(engine, "Which movies were directed by Christopher Nolan?")
    assert {"Inception", "Dunkirk", "Following"} <= set(
        reply.replace(", and ", ", ").replace(" and ", ", ").split(", ")
    )


def test_inverse_relation_other_phrasing(engine):
    assert answer(engine, "What films did Greta Gerwig direct?") == "Barbie"


def test_count(engine):
    assert answer(engine, "How many movies did Christopher Nolan direct?") == "3"


def test_superlative_earliest(engine):
    assert answer(engine, "What is the earliest film?") == "Star Wars"


def test_superlative_latest_with_constraint(engine):
    assert answer(engine, "What is the latest film directed by Christopher Nolan?") == "Dunkirk"


def test_year_filter(engine):
    reply = answer(engine, "Which movies directed by Christopher Nolan were released after 2000?")
    assert "Inception" in reply and "Dunkirk" in reply and "Following" not in reply


def test_negation(engine):
    reply = answer(engine, "Which films directed by Christopher Nolan are not war films?")
    assert reply == "Inception"


def test_date_answer_is_plain_iso(engine):
    assert answer(engine, "When was Dunkirk released?") == "2017-07-21"


def test_chained_relations(engine):
    assert answer(engine, "What is the nationality of the screenwriter of Inception?") == (
        "United Kingdom"
    )


def test_cue_word_inside_title_is_not_a_relation(engine):
    assert answer(engine, "Who directed Star Wars?") == "George Lucas"


def test_yes_no_questions(engine):
    assert answer(engine, "Did Christopher Nolan direct Inception?") == "Yes."
    assert answer(engine, "Did Greta Gerwig direct Inception?") == "No."


def _items(reply: str) -> set[str]:
    return set(reply.replace(", and ", ", ").replace(" and ", ", ").split(", "))


def test_plural_genre_noun_is_the_film_genre(engine):
    assert answer(engine, "Which films are comedies?") == "Barbie"


def test_genre_phrase_forms(engine):
    for question in (
        "Which movies are of the genre comedy?",
        "Show me comedy films",
        "List the comedy movies",
    ):
        assert answer(engine, question) == "Barbie", question


def test_negated_genre_with_a_bare_two_word_genre(engine):
    reply = answer(engine, "Which films directed by Christopher Nolan are not science fiction?")
    assert _items(reply) == {"Dunkirk", "Following"}


def test_negated_genre_wordings(engine):
    for question in (
        "Which films directed by Christopher Nolan aren't war films?",
        "Which films directed by Christopher Nolan are without war genre?",
        "Which films directed by Christopher Nolan do not belong to the war film genre?",
    ):
        assert answer(engine, question) == "Inception", question


def test_more_negation_words(engine):
    for tail in (
        "apart from war films",
        "besides war films",
        "that are non-war films",
        "which are no war films",
    ):
        reply = answer(engine, f"Films directed by Christopher Nolan {tail}")
        assert reply == "Inception", tail


def test_negation_word_in_a_title_is_not_a_negation(engine):
    # "no" is only a negation when films/movies follow it.
    assert answer(engine, "Who directed Star Wars?") == "George Lucas"


def test_a_named_film_can_be_excluded(engine):
    assert _items(answer(engine, "Which films did Christopher Nolan direct except Dunkirk?")) == {
        "Inception", "Following",
    }
    other = answer(engine, "Which films directed by Christopher Nolan other than Inception?")
    assert _items(other) == {"Dunkirk", "Following"}
    combined = "Which films directed by Christopher Nolan other than Inception are not science fiction?"
    assert _items(answer(engine, combined)) == {"Dunkirk", "Following"}
    assert answer(engine, "How many films did Christopher Nolan direct besides Inception?") == "2"


def test_producing_in_a_country_means_country_of_origin(engine):
    """"produced" is the producer relation, but a country is no producer."""
    uk = answer(engine, "Which films were produced in the United Kingdom?")
    assert _items(uk) == {"Inception", "Dunkirk"}
    not_us = "Which films directed by Christopher Nolan were not produced in the United States?"
    assert _items(answer(engine, not_us)) == {"Inception", "Dunkirk"}


def test_animated_films_count_as_films_when_a_relation_narrows_the_question(engine):
    """Animated films are films, typed as a subclass of film in the graph."""
    reply = answer(engine, "Which films did Nora Ephron direct?")
    assert {"Toon", "Same Name", "Rom A"} <= _items(reply)
    assert answer(engine, "How many films did Nora Ephron direct?") == "5"


def test_without_a_relation_film_means_exactly_film(engine):
    """"Earliest film" is the plain film class, as in the course's own queries:
    the animated "Toon" (1900) must not win over Star Wars (1977)."""
    assert answer(engine, "What is the earliest film?") == "Star Wars"


def test_animated_film_ranks_like_any_other_film_when_names_clash(engine):
    # Two films called "Same Name": the animated, better connected one wins
    # (the animated "Up" used to lose to the 1976 "Up!").
    assert answer(engine, "Who directed Same Name?") == "Nora Ephron"


@pytest.mark.parametrize(
    "question,expected",
    [
        # cast
        ("Who's in Inception?", "Actor One"),
        ("Which actors are featured in Inception?", "Actor One"),
        ("In how many films did Actor One act?", "1"),
        ("In how many movies did Actor One appear?", "1"),
        ("Which movies feature Actor One?", "Inception"),
        # release date
        ("When did Inception hit theaters?", "2010-07-16"),
        ("In which year did Inception come out?", "2010-07-16"),
        ("On what date was Inception released?", "2010-07-16"),
        # genre, language, writer, director, composer, box office, occupation
        ("What genre is Inception classified as?", "science fiction film"),
        ("What language do they speak in Inception?", "English"),
        ("Which language is spoken in Inception?", "English"),
        ("Who wrote Inception's script?", "Christopher Nolan"),
        ("Who is credited with writing the screenplay of Inception?", "Christopher Nolan"),
        ("Who is the director behind Inception?", "Christopher Nolan"),
        ("Who wrote the music for Inception?", "Hans Z"),
        ("Who composed Inception's soundtrack?", "Hans Z"),
        ("How much did Inception gross?", "1000"),
        ("What does Christopher Nolan do for a living?", "film director"),
    ],
)
def test_more_ways_to_phrase_a_relation(engine, question, expected):
    assert answer(engine, question) == expected


def test_made_is_director_only_without_a_stronger_relation_word(engine):
    # Alone, "made" means director...
    assert answer(engine, "Who made Inception?") == "Christopher Nolan"
    made_by = answer(engine, "Which films were made by Christopher Nolan?")
    assert _items(made_by) == {"Inception", "Dunkirk", "Following"}
    # ...next to a country, language or year word it is only filler.
    assert answer(engine, "In which country was Inception made?") == "United Kingdom"
    assert answer(engine, "In which language was Inception originally made?") == "English"
    assert answer(engine, "Which films were made in 2017?") == "Dunkirk"


def test_where_questions_need_from_or_set(engine):
    assert answer(engine, "Where is Inception from?") == "United Kingdom"
    assert answer(engine, "where's inception from") == "United Kingdom"
    assert answer(engine, "Where is Dunkirk set?") == "Brooklyn"
    assert answer(engine, "Name the country Inception comes from.") == "United Kingdom"
    assert answer(engine, "Inception originates from which country?") == "United Kingdom"


def test_genre_next_to_a_year_filter(engine):
    assert answer(engine, "Which war films were released after 2000?") == "Dunkirk"


def test_genre_count(engine):
    assert answer(engine, "How many films are war films?") == "2"


def test_exact_genre_label_is_not_fuzzy_matched(engine):
    # "documentary" must not turn into "mockumentary".
    assert answer(engine, "Which movies are of the genre documentary?") == "Docu"


def test_film_titled_like_a_genre_stays_a_title(engine):
    assert answer(engine, "Who directed Drama?") == "George Lucas"
    assert answer(engine, "Who directed Western?") == "George Lucas"


def test_capitalised_genre_word_before_films_is_a_genre_not_a_title(engine):
    """There is a film called "Western", but "Western films" is the genre."""
    assert answer(engine, "Which Western films did George Lucas direct?") == "Rio"
    assert answer(engine, "How many Western films did George Lucas direct?") == "1"


def test_most_used_genre_entity_wins_for_a_shared_phrase(engine):
    # "romantic comedy" (2 films) beats the rarely used "romantic comedy film" (1).
    assert answer(engine, "How many romantic comedies are there?") == "2"
    assert _items(answer(engine, "Which films are romantic comedies?")) == {"Rom A", "Rom B"}
    # The exact "<x> film" label still means exactly that entity.
    assert answer(engine, "Which films are romantic comedy films?") == "Rom C"


def test_decade_filters(engine):
    nolan = "Which films directed by Christopher Nolan were released in the 2010s?"
    assert _items(answer(engine, nolan)) == {"Inception", "Dunkirk"}
    # Short decades: "the 90s" means 1990-1999.
    assert answer(engine, "Which films did Christopher Nolan direct in the 90s?") == "Following"
    assert answer(engine, "Which films did Christopher Nolan direct in the 1990s?") == "Following"


def test_year_ranges_and_inclusive_bounds(engine):
    between = "Which films did George Lucas direct between 2001 and 2003?"
    assert _items(answer(engine, between)) == {"Drama", "Docu", "Mock"}
    # "until 2002" includes 2002.
    until = answer(engine, "Which films did George Lucas direct until 2002?")
    assert _items(until) == {"Star Wars", "Drama", "Docu"}
    onward = answer(engine, "Which films did Christopher Nolan direct from 2010 on?")
    assert _items(onward) == {"Inception", "Dunkirk"}


def test_release_verbs_before_a_year_are_just_a_filter(engine):
    assert answer(engine, "Which films were released in 2017?") == "Dunkirk"
    assert answer(engine, "Which films were made in 2017?") == "Dunkirk"
    assert answer(engine, "Which films came out in 2017?") == "Dunkirk"
    # A release date question about one film still works.
    assert answer(engine, "When was Dunkirk released?") == "2017-07-21"


def test_person_without_a_relation_word_means_director_or_cast(engine):
    # Nolan directed 3 films: "Nolan films" means directed by.
    reply = answer(engine, "Christopher Nolan films that are not science fiction")
    assert _items(reply) == {"Dunkirk", "Following"}
    assert answer(engine, "Greta Gerwig films") == "Barbie"


@pytest.fixture(scope="module")
def tie_engine() -> NlqEngine:
    """Three films; A and B share both release date and rating."""
    g = Graph()
    film = _e("Q11424")
    _label(g, film, "film")
    for qid, title, date, rating in [
        ("Q81", "Film A", "2000-01-01", 5.0),
        ("Q82", "Film B", "2000-01-01", 5.0),
        ("Q83", "Film C", "2001-05-05", 3.0),
    ]:
        _label(g, _e(qid), title)
        _add(g, _e(qid), _p("P31"), film)
        _add(g, _e(qid), _p("P577"), Literal(date, datatype=XSD.date))
        _add(g, _e(qid), URIRef("http://ddis.ch/atai/rating"), Literal(rating))
    return build_engine(g)


def test_ties_at_the_cut_off_are_all_returned(tie_engine):
    assert _items(answer(tie_engine, "What is the earliest film?")) == {"Film A", "Film B"}
    assert _items(answer(tie_engine, "What is the highest rated film?")) == {"Film A", "Film B"}
    # No tie for the lowest: still a single answer.
    assert answer(tie_engine, "What is the lowest rated film?") == "Film C"


def test_top_n_includes_everything_tied_with_the_last(tie_engine):
    # Top 1 would drop one of two tied films; both stay.
    assert _items(answer(tie_engine, "Top 1 rated films")) == {"Film A", "Film B"}
    # Top 2 reaches the tied pair exactly, and Film C is not pulled in.
    assert _items(answer(tie_engine, "What are the top 2 rated films?")) == {"Film A", "Film B"}
    assert _items(answer(tie_engine, "Which are the 3 highest rated films?")) == {
        "Film A", "Film B", "Film C",
    }


def test_long_answer_lists_are_capped():
    """No graded question needs more than 10 answers; replies stop at 15."""
    g = Graph()
    film = _e("Q11424")
    _label(g, film, "film")
    _label(g, _e("Q200"), "Prolific Director")
    for i in range(20):
        qid = _e(f"Q3{i:02d}")
        _label(g, qid, f"Movie {i:02d}")
        _add(g, qid, _p("P31"), film)
        _add(g, qid, _p("P57"), _e("Q200"))
    engine = build_engine(g)
    reply = answer(engine, "Which films were directed by Prolific Director?")
    assert len(_items(reply)) == MAX_ANSWERS
    # A count is not capped: it is a number, not a list.
    assert answer(engine, "How many films did Prolific Director direct?") == "20"


def test_released_first_and_last_are_sorts(tie_engine):
    assert _items(answer(tie_engine, "Which film was released first?")) == {"Film A", "Film B"}
    assert answer(tie_engine, "Which film was released last?") == "Film C"
    assert answer(tie_engine, "Which film came out last?") == "Film C"


def test_unlabeled_entity_is_left_out():
    g = Graph()
    _label(g, _e("Q11424"), "film")
    _label(g, _e("Q70"), "Haystacks")
    _add(g, _e("Q70"), _p("P166"), _e("Q71"))  # an award entity with no label
    _label(g, _e("Q72"), "Best Film")
    _add(g, _e("Q70"), _p("P166"), _e("Q72"))
    reply = answer(build_engine(g), "Which awards did the movie Haystacks receive?")
    assert _items(reply) == {"Best Film"}
    assert answer(build_engine(g), "How many awards did the movie Haystacks receive?") == "1"


def test_film_series_are_movies_and_genres_include_sub_genres():
    """The course's forum answers: film series and trilogies count as movies,
    and "comedy" also covers sub-genres such as "romantic comedy"."""
    g = Graph()
    film, trilogy, director = _e("Q11424"), _e("Q13593818"), _e("Q9")
    comedy, comedy_film, romcom = _e("Q40831"), _e("Q157443"), _e("Q860626")
    _add(g, trilogy, _p("P279"), _e("Q24856"))
    _add(g, comedy_film, _p("P279"), comedy)
    _add(g, romcom, _p("P279"), comedy)
    for entity, label in [(comedy, "comedy"), (comedy_film, "comedy film"),
                          (romcom, "romantic comedy"), (director, "Some Director")]:
        _label(g, entity, label)
    for qid, title, kind, genre in [("Q1", "Alpha", film, comedy_film), ("Q2", "Beta", film, romcom),
                                    ("Q3", "Gamma Trilogy", trilogy, None)]:
        _label(g, _e(qid), title)
        _add(g, _e(qid), _p("P31"), kind)
        _add(g, _e(qid), _p("P57"), director)
        if genre is not None:
            _add(g, _e(qid), _p("P136"), genre)
    engine = build_engine(g)
    assert _items(answer(engine, "Which movies did Some Director direct?")) == {
        "Alpha", "Beta", "Gamma Trilogy"}
    assert _items(answer(engine, "Which comedies did Some Director direct?")) == {"Alpha", "Beta"}
    assert answer(engine, "Is Beta a comedy?") == "Yes."


PREFIXES = [
    "Please answer this question with a factual approach: ",
    "Please answer this question: ",
    "please answer this question with a factual approach:",
    "  Please   answer this question with a factual approach:   ",
    "Answer this question with a factual approach: ",
    "Please answer the following question: ",
    "Answer this: ",
    "Answer: ",
    "Please answer with a factual approach: ",
    "Respond to this question: ",
]


@pytest.mark.parametrize("prefix", PREFIXES)
def test_instruction_prefix_is_ignored(engine, prefix):
    assert answer(engine, prefix + "Who directed Inception?") == "Christopher Nolan"
    assert answer(engine, prefix + 'Who directed "Dunkirk"?') == "Christopher Nolan"


def test_strip_instruction_prefix_only_removes_the_instruction():
    strip = strip_instruction_prefix
    assert strip("Please answer this question with a factual approach: Who directed X?") == (
        "Who directed X?"
    )
    # Plain questions and titles containing colons are left alone.
    assert strip("Who directed Inception?") == "Who directed Inception?"
    assert strip("Who directed Star Wars: A New Hope?") == "Who directed Star Wars: A New Hope?"
    assert strip("Answer this: Who directed the movie Interstellar?") == (
        "Who directed the movie Interstellar?"
    )
    # Only the instruction is removed, never a colon later in the question.
    assert strip("Answer this: Who directed Star Wars: A New Hope?") == (
        "Who directed Star Wars: A New Hope?"
    )
    # A prefix with nothing after it must not produce an empty question.
    assert strip("Please answer this question:") == "Please answer this question:"


def test_trailing_receive_does_not_break_the_title(engine):
    """'Which awards did the movie X receive?' left 'receive' glued to the title."""
    g = engine.graph
    _label(g, _e("Q60"), "There Will Be Blood")
    _add(g, _e("Q60"), _p("P166"), _e("Q61"))
    _label(g, _e("Q61"), "Academy Award for Best Actor")
    _label(g, _p("P166"), "award received")
    rebuilt = build_engine(g)
    reply = answer(rebuilt, "Which awards did the movie 'There Will Be Blood' receive?")
    assert reply == "Academy Award for Best Actor"


def test_gibberish_gets_friendly_reply_not_exception(engine):
    reply = answer(engine, "asdf qwer zxcv")
    assert "couldn't" in reply or "Sorry" in reply


@pytest.fixture(scope="module")
def fix_engine() -> NlqEngine:
    """Nolan films with a writer, a cast member and dates; names and titles
    for the typo cases; a film whose director is an "unknown value"."""
    g = Graph()
    film = _e("Q11424")
    for qid, title, date in [("Q1", "Inception", "2010-07-16"), ("Q2", "Dunkirk", "2017-07-21"),
                             ("Q3", "Following", "1998-09-12")]:
        _label(g, _e(qid), title)
        _add(g, _e(qid), _p("P31"), film)
        _add(g, _e(qid), _p("P57"), _e("Q10"))
        _add(g, _e(qid), _p("P577"), Literal(date, datatype=XSD.date))
    _add(g, _e("Q1"), _p("P58"), _e("Q10"))
    _add(g, _e("Q1"), _p("P161"), _e("Q14"))
    for qid in ("Q1", "Q2"):
        _add(g, _e(qid), _p("P161"), _e("Q15"))
    for qid, rating in [("Q1", "8.8"), ("Q2", "7.8"), ("Q3", "7.5")]:
        _add(g, _e(qid), URIRef("http://ddis.ch/atai/rating"), Literal(rating, datatype=XSD.decimal))
    _add(g, _e("Q1"), _p("P1657"), _e("Q50"))
    _add(g, _e("Q1"), _p("P272"), _e("Q51"))
    _add(g, _e("Q1"), _p("P136"), _e("Q20"))
    _add(g, _e("Q10"), _p("P19"), _e("Q31"))
    _add(g, _e("Q10"), _p("P569"), Literal("1970-07-30", datatype=XSD.date))
    _add(g, _e("Q10"), _p("P22"), _e("Q32"))
    _add(g, _e("Q10"), _p("P20"), _e("Q31"))
    for qid, label in [("Q10", "Christopher Nolan"), ("Q14", "Actor One"), ("Q15", "Actor Two"),
                       ("Q50", "PG-13"), ("Q51", "Syncopy"), ("Q20", "science fiction film"),
                       ("Q31", "London"), ("Q32", "Brendan Nolan")]:
        _label(g, _e(qid), label)
    _label(g, _e("Q19"), "Christopher Olsen")
    _add(g, _e("Q4"), _p("P161"), _e("Q19"))
    _label(g, _e("Q99"), "The Director")
    for qid, title, director in [("Q4", "Lucas List", "Q12"), ("Q5", "Lost Film", None)]:
        _label(g, _e(qid), title)
        _add(g, _e(qid), _p("P31"), film)
        unknown = URIRef("http://www.wikidata.org/.well-known/genid/abc123")
        _add(g, _e(qid), _p("P57"), _e(director) if director else unknown)
    _label(g, _e("Q12"), "George Lucas")
    _label(g, _e("Q6"), "The Producers")
    _add(g, _e("Q6"), _p("P31"), film)
    _add(g, _e("Q6"), _p("P57"), _e("Q12"))
    _label(g, _e("Q7"), "Science Fiction")
    _add(g, _e("Q7"), _p("P31"), film)
    return build_engine(g)


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Which films did Christopher Nolan direct but not write?", {"Dunkirk", "Following"}),
        ("Which films directed by Christopher Nolan do not have Actor One in the cast?",
         {"Dunkirk", "Following"}),
        ("Which films directed by Christopher Nolan didnt star Actor One?", {"Dunkirk", "Following"}),
        ("Which films directed by Christopher Nolan were not released in the 2010s?", {"Following"}),
        ("How many films did Christopher Nolen direct?", {"3"}),
        ("Who directed Dunkrik?", {"Christopher Nolan"}),
        ("Who directed Lucass List?", {"George Lucas"}),
        ("WHO IS THE DIRECTOR OF INCEPTION?", {"Christopher Nolan"}),
        ("What is the MPAA film rating of Inception?", {"PG-13"}),
        ("Which company produced Inception?", {"Syncopy"}),
        ("Which movie has the highest user rating?", {"Inception"}),
        ("What is the highest rated movie of 2017?", {"Dunkirk"}),
        ("Which Christopher Nolan film is rated highest?", {"Inception"}),
        ("Which film did Christopher Nolan direct last?", {"Dunkirk"}),
        ("How many films did Christopher Nolan direct in total?", {"3"}),
        ("Which films star both Actor One and Actor Two?", {"Inception"}),
        ("Which films did Christopher Nolan direct starring Actor Two?", {"Inception", "Dunkirk"}),
        ("Was Actor One in Inception?", {"Yes."}),
        ("Was Actor One in Dunkirk?", {"No."}),
        ("Is Inception a science fiction film?", {"Yes."}),
        ("Is Dunkirk a science fiction film?", {"No."}),
        ("Where was Christopher Nolan born?", {"London"}),
        ("When was Christopher Nolan born?", {"1970-07-30"}),
        ("Where did Christopher Nolan die?", {"London"}),
        ("When did Christopher Nolan die?", {"I couldn't find an answer to that."}),
        ("Who is the father of Christopher Nolan?", {"Brendan Nolan"}),
        ("Who directed The Producers?", {"George Lucas"}),
        ("who directed the producers?", {"George Lucas"}),
        ("who is the director of inception?", {"Christopher Nolan"}),
        ("which films did christopher nolan direct that are not science fiction?",
         {"Dunkirk", "Following"}),
    ],
)
def test_general_question_fixes(fix_engine, question, expected):
    assert _items(answer(fix_engine, question)) == expected


def test_unknown_value_is_not_shown_as_a_url(fix_engine):
    assert answer(fix_engine, "Who directed Lost Film?") == "I couldn't find an answer to that."


# (question, substrings that must all appear in the reply)
REAL_CASES = [
    # Course slide examples
    ("Who wrote the screenplay for 'The Handmaiden'?", ["Jeong Seo-kyeong", "Park Chan-wook"]),
    ("What are the countries of origin of 'Interstellar'?", ["United States", "United Kingdom"]),
    ("When did the movie 'Manchester by the Sea' come out?", ["2016-01-23"]),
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
]


@pytest.mark.slow
@pytest.mark.parametrize("question,expected", REAL_CASES)
def test_real_graph_questions(real_engine, question, expected):
    reply = answer(real_engine, question)
    for fragment in expected:
        assert fragment in reply, f"{question!r} -> {reply!r}"


# The six examples from the official Evaluation 2 description, with the
# exact answers it lists. Every graded question arrives with the prefix.
OFFICIAL_EXAMPLES = [
    (
        "Who wrote the screenplay for 'The Handmaiden'?",
        ["Jeong Seo-kyeong", "Park Chan-wook"],
    ),
    (
        "What are the countries of origin of 'Interstellar'?",
        ["United States", "United Kingdom"],
    ),
    ("When did the movie 'Manchester by the Sea' come out?", ["2016-01-23"]),
    (
        "Which movie directed by 'Sofia Coppola' has the earliest release date?",
        ["The Virgin Suicides"],
    ),
    (
        "Which awards did the movie 'There Will Be Blood' receive?",
        [
            "Academy Award for Best Actor",
            "Academy Award for Best Cinematography",
            "Amanda Award for Best Foreign Feature Film",
        ],
    ),
    ("Who is the composer of 'The Father'?", ["Ludovico Einaudi"]),
]


@pytest.mark.slow
@pytest.mark.parametrize("prefix", ["", PREFIXES[0], PREFIXES[1]])
@pytest.mark.parametrize("question,expected", OFFICIAL_EXAMPLES)
def test_official_examples(real_engine, prefix, question, expected):
    reply = answer(real_engine, prefix + question)
    for fragment in expected:
        assert fragment in reply, f"{prefix + question!r} -> {reply!r}"
