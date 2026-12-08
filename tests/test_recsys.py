"""Tests for recsys/ (Stage 4): catalogue, shared features, reading messages,
the dialogue policy and the reply wording.

A small hand-made catalogue stands in for the knowledge graph; it copies the
situations of the course's examples (Herzog dramas, 2010s horror, a director
with few films, two films titled "Marie Antoinette", "Star Wars and Ghandi",
Tim Burton -> Helena Bonham Carter). The real-graph replay of the OLAT
dialogues is scripts/eval_recs.py.
"""

from __future__ import annotations

import itertools

import pytest
from rdflib import URIRef

import recsys
from recsys import dialogue as dialogue_module
from recsys import phrasing, wording
from recsys.catalog import Catalog, Film
from recsys.dialogue import FALLBACK_REPLY, Recommender
from recsys.recommender import (
    Constraint,
    Query,
    common_features,
    disambiguate,
    matching,
    query_from_features,
    recommend,
)
from recsys.understanding import Reader

WD = "http://www.wikidata.org/entity/"
_ids = itertools.count(1)


def q() -> URIRef:
    return URIRef(f"{WD}Q{next(_ids)}")


# ---- the toy world --------------------------------------------------------------

DRAMA, HORROR, DOCU, COMEDY, ANIMATED, THRILLER = (q() for _ in range(6))
HERZOG, KINSKI, BURTON, HBC, CANONERO, MOLLO, MCDONAGH, ACTOR_X, OTHER_DESIGNER = (q() for _ in range(9))
BCD, STAR_WARS, DISNEY, KOREA, USA = (q() for _ in range(5))
LABELS = {
    DRAMA: "drama film", HORROR: "horror film", DOCU: "documentary film", COMEDY: "comedy film",
    ANIMATED: "animated film", THRILLER: "thriller film", HERZOG: "Werner Herzog", KINSKI: "Klaus Kinski",
    BURTON: "Tim Burton", HBC: "Helena Bonham Carter", CANONERO: "Milena Canonero", MOLLO: "John Mollo",
    MCDONAGH: "Martin McDonagh", ACTOR_X: "Ziljki Ivunok", OTHER_DESIGNER: "Adrian",
    BCD: "Academy Award for Best Costume Design", STAR_WARS: "Star Wars", DISNEY: "Walt Disney Pictures",
    KOREA: "South Korea", USA: "United States",
}
FILMS: dict[str, URIRef] = {}


def _add(cat: Catalog, title: str, year: int, features, votes: int = 30, rating: float = 3.0) -> URIRef:
    uri = q()
    feats = set(features) | {("decade", year // 10 * 10)}
    direct = [v for k, v in feats if k == "genre"]
    cat.add_film(Film(uri, title, year, rating, votes, rating + votes / 1000), feats, direct)
    FILMS.setdefault(title, uri)
    return uri


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    cat = Catalog()
    for value, label in LABELS.items():
        cat.set_label(value, label)
    # Werner Herzog: three liked dramas, three more dramas, one documentary.
    for title, year in [("Aguirre, the Wrath of God", 1972), ("Bad Lieutenant: Port of Call New Orleans", 2009),
                        ("The Enigma of Kaspar Hauser", 1974)]:
        _add(cat, title, year, [("director", HERZOG), ("genre", DRAMA)])
    _add(cat, "Fitzcarraldo", 1982, [("director", HERZOG), ("genre", DRAMA), ("cast", KINSKI)], rating=4.5)
    _add(cat, "Nosferatu the Vampyre", 1979, [("director", HERZOG), ("genre", DRAMA), ("genre", HORROR)], rating=4.4)
    _add(cat, "Signs of Life", 1968, [("director", HERZOG), ("genre", DRAMA)], rating=4.0)
    _add(cat, "Grizzly Man", 2005, [("director", HERZOG), ("genre", DOCU)], rating=4.9, votes=90)
    # 2010s horror, and horror from other decades.
    for title, year in [("The Witch", 2015), ("The Babadook", 2014), ("Get Out", 2017)]:
        _add(cat, title, year, [("genre", HORROR), ("country", USA)])
    for i, title in enumerate(["A Quiet Place", "It Follows", "The Conjuring", "Don't Breathe"]):
        _add(cat, title, 2013 + i, [("genre", HORROR)], rating=4.0 + i / 10)
    for i in range(3):
        _add(cat, f"Old Horror {i}", 1981 + i, [("genre", HORROR)], rating=4.9)
    # Martin McDonagh: two liked films, two more; an actor credited on many films.
    for title, year in [("In Bruges", 2008), ("Three Billboards Outside Ebbing, Missouri", 2017)]:
        _add(cat, title, year, [("director", MCDONAGH), ("cast", ACTOR_X), ("genre", COMEDY)])
    _add(cat, "Seven Psychopaths", 2012, [("director", MCDONAGH), ("genre", COMEDY)])
    _add(cat, "The Banshees of Inisherin", 2022, [("director", MCDONAGH), ("genre", DRAMA)])
    for i in range(8):
        _add(cat, f"Ivunok Film {i}", 1990 + i, [("cast", ACTOR_X), ("genre", COMEDY)])
    # Milena Canonero, and two films titled "Marie Antoinette".
    for title, year in [("The Grand Budapest Hotel", 2014), ("Barry Lyndon", 1975)]:
        _add(cat, title, year, [("costume", CANONERO), ("award", BCD)])
    _add(cat, "Marie Antoinette", 1938, [("costume", OTHER_DESIGNER), ("genre", DRAMA)], votes=80)
    _add(cat, "Marie Antoinette", 2006, [("costume", CANONERO), ("award", BCD)], votes=20)
    for title in ("Out of Africa", "Chariots of Fire", "Dick Tracy"):
        _add(cat, title, 1985, [("costume", CANONERO), ("award", BCD)])
    _add(cat, "A Clockwork Orange", 1971, [("costume", CANONERO)])
    # John Mollo: Star Wars and Gandhi.
    _add(cat, "Star Wars: Episode IV – A New Hope", 1977,
         [("costume", MOLLO), ("award", BCD), ("series", STAR_WARS)], votes=79)
    _add(cat, "Star Wars: Episode VII – The Force Awakens", 2015, [("series", STAR_WARS)], votes=80)
    _add(cat, "Gandhi", 1982, [("costume", MOLLO), ("award", BCD), ("genre", DRAMA)])
    _add(cat, "Chandni", 1989, [("genre", DRAMA)], votes=5)
    _add(cat, "Greystoke", 1984, [("costume", MOLLO)])
    _add(cat, "King David", 1985, [("costume", MOLLO)])
    _add(cat, "Alien", 1979, [("costume", MOLLO), ("genre", HORROR)])
    # Tim Burton in the 2000s, Helena Bonham Carter in and outside his films.
    for i, title in enumerate(["Big Fish", "Corpse Bride", "Sweeney Todd", "Charlie and the Chocolate Factory",
                               "Planet of the Apes"]):
        cast = [("cast", HBC)] if i < 4 else []
        _add(cat, title, 2001 + i, [("director", BURTON), *cast], rating=4.0 + i / 10)
    _add(cat, "Harry Potter and the Order of the Phoenix", 2007, [("cast", HBC)], rating=3.5)
    _add(cat, "Fight Club", 1999, [("cast", HBC), ("genre", DRAMA)], rating=4.8)
    # Animation, a studio and a country, and filler so that genres aren't rare.
    for i in range(4):
        _add(cat, f"Cartoon {i}", 2000 + i, [("genre", ANIMATED), ("company", DISNEY)], rating=3.0 + i / 10)
    for i in range(3):
        _add(cat, f"Seoul Thriller {i}", 2003 + i, [("genre", THRILLER), ("country", KOREA)])
    for i in range(30):
        _add(cat, f"Filler Comedy {i}", 1950 + i, [("genre", COMEDY), ("country", USA)], rating=2.0)
    for i in range(6):
        _add(cat, f"Nineties Drama {i}", 1990 + i, [("genre", DRAMA)], rating=3.0 + i / 10)
    # Titles that are also ordinary words (Evaluation 4: "Given that I like The Fountain, The Wrestler, and Pi").
    _add(cat, "The Giver", 2014, [("country", USA)], votes=40)
    _add(cat, "Pi", 1998, [("country", USA)], votes=40)
    _add(cat, "Her", 2013, [("country", USA)], votes=40)
    return cat


@pytest.fixture(scope="module")
def reader(catalog) -> Reader:
    return Reader(catalog)


def labels(catalog: Catalog, films) -> list[str]:
    return [catalog.films[f].label for f in films]


# ---- what liked films share --------------------------------------------------------


def test_herzog_films_share_the_director_and_drama(catalog):
    seeds = [FILMS[t] for t in ("Aguirre, the Wrath of God", "Bad Lieutenant: Port of Call New Orleans",
                                "The Enigma of Kaspar Hauser")]
    features = common_features(catalog, seeds)
    assert features == [("director", HERZOG), ("genre", DRAMA)]
    query = query_from_features(catalog, features)
    films = labels(catalog, recommend(catalog, query, seeds))
    assert set(films) == {"Fitzcarraldo", "Nosferatu the Vampyre", "Signs of Life"}  # no documentary


def test_horror_seeds_give_2010s_horror(catalog):
    seeds = [FILMS[t] for t in ("The Witch", "The Babadook", "Get Out")]
    query = query_from_features(catalog, common_features(catalog, seeds))
    assert query.period == (2010, 2019)
    assert [c.label for c in query.constraints] == ["horror film"]
    films = recommend(catalog, query, seeds, limit=10)
    assert films and all(2010 <= catalog.films[f].year <= 2019 for f in films)


def test_a_director_with_few_films_beats_a_common_actor(catalog):
    seeds = [FILMS["In Bruges"], FILMS["Three Billboards Outside Ebbing, Missouri"]]
    assert common_features(catalog, seeds)[0] == ("director", MCDONAGH)


def test_costume_designer_and_award(catalog):
    seeds = [FILMS["The Grand Budapest Hotel"], FILMS["Barry Lyndon"]]
    features = common_features(catalog, seeds)
    assert features == [("costume", CANONERO), ("award", BCD)]
    films = labels(catalog, recommend(catalog, query_from_features(catalog, features), seeds, limit=10))
    assert "A Clockwork Orange" not in films and "Out of Africa" in films


def test_disambiguation_uses_the_other_liked_films(catalog):
    marie = [f for f in catalog.films if catalog.films[f].label == "Marie Antoinette"]
    chosen = disambiguate(catalog, [[FILMS["The Grand Budapest Hotel"]], marie, [FILMS["Barry Lyndon"]]])
    assert catalog.films[chosen[1]].year == 2006
    # Alone, and with as much known about both, the one more people rated wins.
    assert catalog.films[disambiguate(catalog, [marie])[0]].year == 1938


def test_a_title_alone_means_the_film_the_graph_says_most_about():
    # "Heat": the 1995 film has its cast and crew in the graph, the 1987 one a few credits
    # and, in the dataset's ratings, three more votes.
    cat = Catalog()
    known = _add(cat, "Heat", 1995, [("director", HERZOG), ("cast", KINSKI), ("cast", HBC), ("genre", DRAMA)], votes=28)
    obscure = _add(cat, "Heat", 1987, [("genre", DRAMA)], votes=31)
    assert disambiguate(cat, [[obscure, known]]) == [known]


def test_matching_with_period_and_negatives(catalog):
    query = Query([Constraint("cast", frozenset([HBC]), "Helena Bonham Carter")], period=(2000, 2009))
    assert set(labels(catalog, matching(catalog, query))) == {
        "Big Fish", "Corpse Bride", "Sweeney Todd", "Charlie and the Chocolate Factory",
        "Harry Potter and the Order of the Phoenix",
    }
    query = Query([Constraint("director", frozenset([HERZOG]), "Werner Herzog")],
                  negatives=[Constraint("genre", frozenset([DOCU]), "documentary film")])
    assert "Grizzly Man" not in labels(catalog, matching(catalog, query))


# ---- reading messages --------------------------------------------------------------


def test_titles_with_commas_and_colons(reader, catalog):
    u = reader.read("I like Aguirre, the Wrath of God, Bad Lieutenant: Port of Call New Orleans, "
                    "and The Enigma of Kaspar Hauser. Can you recommend some movies?")
    assert labels(catalog, u.films) == ["Aguirre, the Wrath of God", "Bad Lieutenant: Port of Call New Orleans",
                                        "The Enigma of Kaspar Hauser"]
    assert u.asks and u.likes


def test_a_title_start_and_a_typo(reader, catalog):
    u = reader.read("I watched Star Wars and Ghandi and I really liked them, what other similar movies could I watch?")
    assert labels(catalog, u.films) == ["Star Wars: Episode IV – A New Hope", "Gandhi"]


def test_given_is_not_the_giver_and_short_titles_count_in_a_list_of_films(reader, catalog):
    u = reader.read("Given that I like The Witch, Get Out, and Pi, can you recommend some movies?")
    assert labels(catalog, u.films) == ["The Witch", "Get Out", "Pi"]
    u = reader.read("I liked The Witch, Get Out and Her. What else would you recommend?")
    assert labels(catalog, u.films) == ["The Witch", "Get Out", "Her"]
    # Outside a list of films they stay words.
    assert labels(catalog, reader.read("I liked The Witch and her acting").films) == ["The Witch"]
    assert reader.read("Given the choice, I like her movies").films == []


def test_quoted_titles_and_negated_films(reader, catalog):
    u = reader.read("I enjoyed 'The Witch' but not Get Out")
    assert labels(catalog, u.films) == ["The Witch"]
    assert labels(catalog, u.negative_films) == ["Get Out"]


@pytest.mark.parametrize(
    "text, kind, value",
    [
        ("I like movies directed by Tim Burton", "director", BURTON),
        ("Tim Burton movies please", "director", BURTON),
        ("something with Helena Bonham Carter", "cast", HBC),
        ("I like Helena Bonham Carter", "cast", HBC),
        ("films with costumes by John Mollo", "costume", MOLLO),
    ],
)
def test_people_get_a_role(reader, text, kind, value):
    u = reader.read(text)
    assert [(c.kind, set(c.values)) for c in u.constraints] == [(kind, {value})]


@pytest.mark.parametrize(
    "text, genre",
    [("Recommend me a drama movie", DRAMA), ("any good horror films?", HORROR),
     ("Recommend me a cartoon to watch", ANIMATED), ("some thrillers", THRILLER)],
)
def test_genres_and_synonyms(reader, text, genre):
    u = reader.read(text)
    assert [set(c.values) for c in u.constraints if c.kind == "genre"] == [{genre}]


@pytest.mark.parametrize(
    "text, period",
    [("I like 90s movies actually", (1990, 1999)), ("from the 2000s", (2000, 2009)),
     ("anything after 2000", (2001, 2100)), ("I prefer newer movies", (2000, 2100)),
     ("older ones please", (1800, 1999)), ("something from the nineties", (1990, 1999))],
)
def test_periods(reader, text, period):
    assert reader.read(text).period == period


def test_studios_countries_negatives_and_length(reader):
    u = reader.read("Korean thrillers or something by Disney, but no horror. Maximum 75 min length.")
    kinds = {c.kind: c for c in u.constraints}
    assert set(kinds["company"].values) == {DISNEY} and set(kinds["country"].values) == {KOREA}
    assert [set(c.values) for c in u.negatives] == [{HORROR}]
    assert u.unsupported == ["length"]


@pytest.mark.parametrize(
    "text, act",
    [
        ("I already watched Nosferatu the Vampyre but I didn't like it.", "seen"),
        ("I didn't like it", "dislike"),
        ("that is ok, I think I would like the movies he worked on even if he didn't win an award", "drop"),
        ("I do not mind, but I want something short", "any"),
        ("Not really.", "no"),
        ("yes, she is good!", "yes"),
        ("Any other suggestions?", "more"),
        ("I like 90s movies actually", None),
        ("I would prefer drama movies.", None),
    ],
)
def test_acts(reader, text, act):
    assert reader.read(text).act == act


# ---- the dialogue --------------------------------------------------------------------


@pytest.fixture
def bot(catalog, reader):
    return Recommender(catalog, reader=reader)


def test_liked_films_get_recommendations_with_a_reason(bot):
    reply = bot.respond("I like Aguirre, the Wrath of God, Bad Lieutenant: Port of Call New Orleans, and The Enigma "
                        "of Kaspar Hauser. Can you recommend some movies?", "r1")
    assert reply.startswith("Those are all drama films directed by Werner Herzog, so you might like ")
    assert "Fitzcarraldo" in reply and "Grizzly Man" not in reply
    reply = bot.respond("I already watched Nosferatu the Vampyre but I didn't like it.", "r1")
    assert "Nosferatu" not in reply and "Fitzcarraldo" in reply and "Signs of Life" in reply


def test_a_new_preference_narrows_the_seed_recommendation(bot):
    bot.respond("I liked In Bruges and Three Billboards Outside Ebbing, Missouri. What would you recommend?", "r2")
    reply = bot.respond("I would prefer drama movies.", "r2")
    assert "The Banshees of Inisherin" in reply and "Seven Psychopaths" not in reply


def test_preferences_get_one_question_then_recommendations(bot, monkeypatch):
    monkeypatch.setattr(dialogue_module, "ASK_LIMIT", 3)
    assert bot.respond("Recommend me a drama movie", "r3") == wording.PERIOD_QUESTION
    reply = bot.respond("I like 90s movies actually", "r3")
    assert reply.startswith("Here are some 1990s drama films you might like: ")
    assert "Fight Club" in reply  # 1999, drama, rated highest


def test_dont_mind_and_length_note(bot, monkeypatch):
    monkeypatch.setattr(dialogue_module, "ASK_LIMIT", 2)
    bot.respond("Recommend me a cartoon to watch", "r4")
    reply = bot.respond("I do not mind, but I want something short, maximum 75 min length.", "r4")
    assert reply.startswith(wording.LENGTH_NOTE)
    assert "Cartoon" in reply


def test_seen_all_of_them_pivots_to_the_actor_most_of_the_directors_films_share(bot):
    # The course's dialogues (OLAT, Evaluation 4): recommend -> "watched all of them" -> an actor -> "yes".
    first = bot.respond("I like movies directed by Tim Burton from the 2000s, can you recommend me something?", "r5")
    assert first.startswith("Here are some 2000s films directed by Tim Burton")
    question = bot.respond("I already watched all of them", "r5")
    assert "Helena Bonham Carter" in question and "Tim Burton" in question and question.endswith("?")
    reply = bot.respond("yes, she is good!", "r5")
    assert "Harry Potter and the Order of the Phoenix" in reply
    assert "Fight Club" not in reply  # 1999: the 2000s still hold


def test_no_to_the_suggested_actor_brings_the_directors_other_films(bot):
    first = bot.respond("I like movies directed by Tim Burton from the 2000s, can you recommend me something?", "r5b")
    bot.respond("I already watched all of them", "r5b")
    reply = bot.respond("no, not really", "r5b")
    rest = [t for t in ("Big Fish", "Corpse Bride", "Sweeney Todd", "Charlie and the Chocolate Factory",
                        "Planet of the Apes") if t not in first]
    assert rest and all(title in reply for title in rest)
    # Seen those too: the actor is not offered twice, and nothing is left.
    again = bot.respond("I already watched all of them", "r5b")
    assert "Do you like" not in again


def test_seen_a_named_film_or_seen_without_a_shared_actor_just_goes_on(bot):
    bot.respond("Can you recommend some horror movies?", "r5c")
    reply = bot.respond("I already watched all of them", "r5c")
    assert "Do you like" not in reply and "might like" in reply


def test_other_films_of_a_named_person_drop_what_was_only_inferred(bot):
    # Evaluation 4: "Okay, I'd be interested in other movies Danny Glicker worked on as a costume designer".
    first = bot.respond("I enjoyed The Grand Budapest Hotel and Barry Lyndon. Can you recommend some movies?", "r6b")
    assert "Academy Award" in first and "A Clockwork Orange" not in first  # the shared award narrows the films
    reply = bot.respond("Okay, I'd be interested in other movies Milena Canonero worked on as a costume designer", "r6b")
    assert "A Clockwork Orange" in reply and "couldn't find" not in reply
    assert not any(title in reply for title in ("The Grand Budapest Hotel", "Barry Lyndon"))


def test_even_if_without_an_award_keeps_the_person(bot):
    bot.respond("I watched Star Wars and Ghandi and I really liked them, what other similar movies could I watch?", "r6")
    reply = bot.respond("that is ok, I think I would like the movies he worked on even if he didn't win an award", "r6")
    assert any(t in reply for t in ("Greystoke", "King David", "Alien"))


def test_two_genres_in_one_message_both_hold(bot):
    bot.respond("I'm in the mood for a funny animated movie", "g1")
    state = bot.rooms["g1"]
    assert {c.label for c in state.query.constraints} == {"comedy film", "animated film"}
    bot.respond("Actually I'd prefer horror films", "g1")
    assert [c.label for c in state.query.constraints if c.kind == "genre"] == ["horror film"]


def test_more_shows_new_films(bot):
    first = bot.respond("Can you recommend some horror movies?", "r7")
    more = bot.respond("Any other suggestions?", "r7")
    shown = [t for t in ("A Quiet Place", "It Follows", "The Conjuring", "Don't Breathe", "Old Horror",
                         "The Witch", "Get Out", "The Babadook") if t in first]
    assert more.startswith("Here are a few more") and not any(t in more for t in shown)


def test_nothing_matches_says_so_and_relaxes(bot):
    reply = bot.respond("Recommend me a horror movie starring Klaus Kinski", "r8")
    assert reply.startswith("I couldn't find any horror films starring Klaus Kinski")
    assert "Fitzcarraldo" in reply


def test_rooms_are_independent_and_factual_questions_pass_through(bot):
    bot.respond("Can you recommend some horror movies?", "a")
    assert bot.is_active("a") and not bot.is_active("b")
    assert bot.continues("Any other suggestions?", "a")
    assert not bot.continues("Who directed Fitzcarraldo?", "a")
    assert not bot.continues("Any other suggestions?", "b")


def test_dialogues_expire(catalog, reader):
    now = [1000.0]
    bot = Recommender(catalog, reader=reader, clock=lambda: now[0])
    bot.respond("Can you recommend some horror movies?", "x")
    now[0] += dialogue_module.ACTIVE_SECONDS + 1
    assert not bot.is_active("x")


def test_wants_recommendations(bot):
    assert bot.wants("Can you recommend a good thriller?")
    assert bot.wants("I enjoyed The Witch and Get Out. What else do you recommend?")
    assert bot.wants("I want to watch something with Helena Bonham Carter")
    assert not bot.wants("Recommend me a crime novel")
    assert not bot.wants("Who directed Fitzcarraldo?")


def test_respond_never_raises(bot, monkeypatch):
    def broken(text):
        raise RuntimeError("boom")

    monkeypatch.setattr(bot.reader, "read", broken)
    assert bot.respond("Recommend me something", "r9") == FALLBACK_REPLY


# ---- wording and the LLM checks ----------------------------------------------------


def test_describe_reads_naturally():
    query = Query([Constraint("genre", frozenset(["g"]), "horror film")], period=(2010, 2019))
    assert wording.describe(query) == "2010s horror films"
    query = Query([Constraint("director", frozenset(["w"]), "Wong Kar-wai"),
                   Constraint("writer", frozenset(["w"]), "Wong Kar-wai")], period=(2001, 2100))
    assert wording.describe(query) == "films directed and written by Wong Kar-wai from 2001 on"
    query = Query([Constraint("costume", frozenset(["c"]), "Milena Canonero"),
                   Constraint("award", frozenset(["a"]), "Academy Award for Best Costume Design")])
    assert wording.describe(query) == (
        "films with costumes by Milena Canonero that won or were nominated for the "
        "Academy Award for Best Costume Design"
    )


def test_lists_with_commas_in_titles():
    assert wording.join(["A", "B", "C"]) == "A, B and C"
    assert wording.join(["Greystoke: The Legend of Tarzan, Lord of the Apes", "King David"]) == (
        "Greystoke: The Legend of Tarzan, Lord of the Apes; and King David"
    )


@pytest.mark.parametrize(
    "text, ok",
    [
        ("Those are Werner Herzog dramas, so you might enjoy Fitzcarraldo and Signs of Life.", True),
        ("Those are Werner Herzog dramas, so you might enjoy Fitzcarraldo.", False),  # a title missing
        ("You might enjoy Fitzcarraldo (1982) and Signs of Life.", False),  # an invented year
        ("REASON: dramas. Fitzcarraldo and Signs of Life", False),  # the prompt leaked
    ],
)
def test_reworded_replies_are_checked(text, ok):
    assert phrasing.acceptable(text, "drama films directed by Werner Herzog", ["Fitzcarraldo", "Signs of Life"]) is ok


def test_a_reworded_reply_keeps_the_reason_where_the_template_gives_it():
    reason, titles = "drama films directed by Werner Herzog", ["Fitzcarraldo", "Signs of Life"]
    assert phrasing.reason_parts(reason) == [("drama",), ("werner", "herzog")]
    bare = "You might enjoy Fitzcarraldo and Signs of Life."
    assert phrasing.acceptable(bare, reason, titles)  # fine after feedback ("Then you might like ...")
    assert not phrasing.acceptable(bare, reason, titles, keep_reason=True)
    assert phrasing.acceptable("Since you like Herzog's dramas, try Fitzcarraldo and Signs of Life!", reason, titles, True)
    assert not phrasing.acceptable("Herzog made these: Fitzcarraldo and Signs of Life.", reason, titles, True)  # no genre
    # Years, countries and awards count too; a title doesn't stand in for the reason.
    assert phrasing.reason_parts("2000s thriller films from South Korea (no horror films)") == [
        ("2000s",), ("thriller",), ("south", "korea"), ("horror",)
    ]
    korean, films = "2000s thriller films from South Korea", ["Oldboy", "The Chaser"]
    assert phrasing.acceptable("Two Korean thrillers from the 2000s: Oldboy and The Chaser.", korean, films, True)
    assert not phrasing.acceptable("Two Korean thrillers from the 1990s: Oldboy and The Chaser.", korean, films, True)
    series = "films from the Star Wars series"
    assert not phrasing.acceptable("Try Star Wars: Episode V.", series, ["Star Wars: Episode V"], True)
    assert phrasing.acceptable("More from the Star Wars series: Star Wars: Episode V.", series, ["Star Wars: Episode V"], True)


class FakeLLM:
    on_gpu = True

    def __init__(self, act="other", text=""):
        self.act, self.text = act, text

    def score_labels(self, messages, labels):
        return {self.act: 0.9, **{label: 0.1 / len(labels) for label in labels if label != self.act}}

    def generate(self, messages, max_tokens=80):
        return self.text


def test_the_llm_labels_unclear_turns(catalog, reader):
    bot = Recommender(catalog, reader=reader, llm=FakeLLM(act="more"), llm_replies=False)
    first = bot.respond("Can you recommend some horror movies?", "l1")
    reply = bot.respond("hmm, go on", "l1")
    assert reply.startswith("Here are a few more") and reply != first


def test_a_reworded_reply_is_used_only_if_it_passes(catalog, reader):
    good = FakeLLM(text="Since you like Herzog's dramas, try Fitzcarraldo, Nosferatu the Vampyre and Signs of Life!")
    bot = Recommender(catalog, reader=reader, llm=good)
    reply = bot.respond("I like Aguirre, the Wrath of God and The Enigma of Kaspar Hauser. Recommend something?", "l2")
    assert reply == good.text
    bad = FakeLLM(text="Try Fitzcarraldo, a 1982 masterpiece!")
    bot = Recommender(catalog, reader=reader, llm=bad)
    reply = bot.respond("I like Aguirre, the Wrath of God and The Enigma of Kaspar Hauser. Recommend something?", "l3")
    assert reply.startswith("Those are all")


def test_is_recommendation_request_and_other_media():
    assert recsys.is_recommendation_request("Recommend me a cartoon")
    assert recsys.mentions_other_media("Recommend me a good book")
    assert not recsys.mentions_other_media("Recommend me a good movie")
