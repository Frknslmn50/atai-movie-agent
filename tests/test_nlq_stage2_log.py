"""Question shapes the Stage 2 evaluation log showed we missed
(docs/stage2_evaluation_logs.txt), on a small graph shaped like the real one.

- "What is the IMDb identifier of ...", "the distribution platforms of ..."
- "How many user tags does ... have?" (ddis:tag, plain strings)
- "What are the remakes of Yojimbo?": films *based on* Yojimbo, while
  Yojimbo itself is based on a novel, so the graph alone can't pick the
  direction; the words do.
"""

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS

from nlq.nlq import NlqEngine, answer, build_engine
from nlq.relations import DDIS_TAG

WD = "http://www.wikidata.org/entity/"
WDT = "http://www.wikidata.org/prop/direct/"


def _e(qid: str) -> URIRef:
    return URIRef(WD + qid)


def _p(pid: str) -> URIRef:
    return URIRef(WDT + pid)


@pytest.fixture(scope="module")
def engine() -> NlqEngine:
    g = Graph()
    film = _e("Q11424")
    g.add((film, RDFS.label, Literal("film")))
    for qid, title in [("Q1", "Yojimbo"), ("Q3", "A Fistful of Dollars"), ("Q4", "Django"),
                       ("Q5", "Pulp Fiction"), ("Q6", "The Favourite"), ("Q7", "Sergeant York")]:
        g.add((_e(qid), RDFS.label, Literal(title)))
        g.add((_e(qid), _p("P31"), film))
    for qid, label in [("Q2", "Red Harvest"), ("Q8", "Netflix"), ("Q9", "Warner Bros.")]:
        g.add((_e(qid), RDFS.label, Literal(label)))
    g.add((_p("P144"), RDFS.label, Literal("based on")))
    g.add((_e("Q1"), _p("P144"), _e("Q2")))  # Yojimbo is based on a novel
    g.add((_e("Q3"), _p("P144"), _e("Q1")))  # and two films on Yojimbo
    g.add((_e("Q4"), _p("P144"), _e("Q1")))
    for tag in ("clever", "neo_noir", "satire"):
        g.add((_e("Q5"), DDIS_TAG, Literal(tag, lang="en")))
    g.add((_e("Q6"), _p("P345"), Literal("tt5083738")))
    g.add((_e("Q7"), _p("P750"), _e("Q8")))
    g.add((_e("Q7"), _p("P750"), _e("Q9")))
    return build_engine(g)


@pytest.mark.parametrize(
    "question, reply",
    [
        ("What is the IMDb identifier of the movie 'The Favourite'?", "The IMDb ID of The Favourite is tt5083738."),
        ("What are the distribution platforms of 'Sergeant York'?",
         "The distributors of Sergeant York are Netflix and Warner Bros."),
        ("How many user tags does the movie 'Pulp Fiction' have?", "Pulp Fiction has 3 user tags."),
        ("What is Yojimbo based on?", "Yojimbo is based on Red Harvest."),
        ("Is A Fistful of Dollars based on Yojimbo?", "Yes, A Fistful of Dollars is based on Yojimbo."),
        ("How many films are based on Yojimbo?", "2 films are based on Yojimbo."),
    ],
)
def test_stage_2_log_questions(engine, question, reply):
    assert answer(engine, question, natural=True) == reply


@pytest.mark.parametrize(
    "question",
    [
        "What are the remakes of 'Yojimbo'?",
        "Which movies are remakes of Yojimbo?",
        "Which movies are based on 'Yojimbo'?",
        "Which films were adapted from Yojimbo?",
    ],
)
def test_remakes_are_the_films_based_on_it(engine, question):
    reply = answer(engine, question, natural=True)
    assert reply.endswith(" are based on Yojimbo.")
    assert "A Fistful of Dollars" in reply and "Django" in reply and "Red Harvest" not in reply


def test_tags_are_listed(engine):
    reply = answer(engine, "What are the tags of Pulp Fiction?", natural=True)
    assert reply.startswith("The user tags of Pulp Fiction are ")
    assert all(tag in reply for tag in ("clever", "neo_noir", "satire"))


def test_typos_and_chat_still_find_the_answer(engine):
    assert answer(engine, "Whta is Yojimbo based on? thanks", natural=True) == "Yojimbo is based on Red Harvest."
