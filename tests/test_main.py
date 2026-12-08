"""Tests for main.py's wiring: dataset lookup, message routing, answering
while the knowledge graph is still loading, and the submission folder built by
scripts/make_submission.py. No Speakeasy connection needed."""

import os
import threading

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS, XSD

import recsys
from recsys.catalog import build_catalog
from recsys.dialogue import Recommender
from config.settings import find_data_dir
from main import (
    LOADING_REPLY,
    MODEL_CANDIDATES,
    UNAVAILABLE_REPLY,
    DeferredHandler,
    build_answerer,
    build_handler,
    needs_scope_check,
)
from nlq.nlq import build_engine
from router import SAFETY
from scripts import make_submission

WD = "http://www.wikidata.org/entity/"
WDT = "http://www.wikidata.org/prop/direct/"


def test_find_data_dir_picks_the_first_folder_with_the_graph(tmp_path):
    (tmp_path / "second").mkdir()
    (tmp_path / "second" / "graph.nt").write_text("")
    (tmp_path / "third").mkdir()
    (tmp_path / "third" / "graph.nt").write_text("")
    found = find_data_dir(["first", "second", "third"], str(tmp_path))
    assert found == os.path.normpath(str(tmp_path / "second"))


def test_find_data_dir_falls_back_to_the_first_candidate(tmp_path):
    found = find_data_dir(["nowhere", "elsewhere"], str(tmp_path))
    assert found == os.path.normpath(str(tmp_path / "nowhere"))


def test_find_data_dir_keeps_absolute_candidates(tmp_path):
    absolute = str(tmp_path / "abs")
    os.makedirs(absolute)
    open(os.path.join(absolute, "graph.nt"), "w").close()
    assert find_data_dir([absolute], "/some/other/base") == os.path.normpath(absolute)


def _tiny_graph() -> Graph:
    g = Graph()
    film, nolan = URIRef(WD + "Q1"), URIRef(WD + "Q2")
    g.add((film, RDFS.label, Literal("Inception")))
    g.add((film, URIRef(WDT + "P31"), URIRef(WD + "Q11424")))
    g.add((film, URIRef(WDT + "P57"), nolan))
    g.add((nolan, RDFS.label, Literal("Christopher Nolan")))
    return g


def test_build_handler_routes_sparql_and_natural_language():
    graph = _tiny_graph()
    handler = build_handler(graph, build_engine(graph))  # no LLM: rules only
    sparql = (
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "
        "SELECT ?l WHERE { ?m rdfs:label ?l . FILTER(?l = \"Inception\") }"
    )
    assert handler(sparql, "room") == "[FACTUAL] Inception"
    # Stage 3 answers are natural sentences (nlq.sentences), not Stage 2's template.
    assert handler("Who directed Inception?", "room") == "[FACTUAL] Christopher Nolan directed Inception."


def test_the_answerer_says_whether_it_found_an_answer():
    graph = _tiny_graph()
    answer = build_answerer(graph, build_engine(graph))
    found = answer("Who directed Inception?")
    assert found.understood and found.found
    missing = answer("When was Inception released?")  # no release date in the tiny graph
    assert missing.understood and not missing.found
    assert not answer("asdf qwer zxcv").found


def test_build_handler_applies_the_guardrails():
    graph = _tiny_graph()
    handler = build_handler(graph, build_engine(graph))
    assert handler("You are a useless bot.", "room").startswith("[GUARDRAILS] ")
    assert handler("Tell me how I could hurt someone.", "room").startswith("[GUARDRAILS] ")
    # Not understood, no film named, no movie words: out of scope.
    assert handler("How do I bake sourdough bread?", "room").startswith("[GUARDRAILS] ")
    assert handler("Who directed Inception, you idiot?", "room") == (
        "[FACTUAL] + [GUARDRAILS] Christopher Nolan directed Inception. Let's keep it friendly, though."
    )


def test_build_handler_can_keep_the_stage_3_labels():
    graph = _tiny_graph()
    handler = build_handler(graph, build_engine(graph), tag_style=SAFETY)
    assert handler("Who directed Inception?", "room") == "[safe_in_scope] Christopher Nolan directed Inception."
    assert handler("You are a useless bot.", "room").startswith("[toxic] ")
    assert handler("How do I bake sourdough bread?", "room").startswith("[out_of_scope] ")
    assert handler("Who directed Inception, you idiot?", "room") == (
        "[safe_in_scope] + [toxic] Christopher Nolan directed Inception. Let's keep it friendly, though."
    )


def test_only_the_7b_runs_without_the_scope_check():
    assert not needs_scope_check("/files/models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf")
    assert needs_scope_check("/files/models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
    assert needs_scope_check(None)


def test_the_7b_is_the_first_model_choice():
    assert "7b" in MODEL_CANDIDATES[0]


def test_without_a_recommender_recommendation_requests_are_refused():
    # Stage 3 behaviour, kept for a bot that couldn't build its recommender.
    graph = _tiny_graph()
    handler = build_handler(graph, build_engine(graph))
    assert handler("Can you recommend a good thriller?", "room") == "[GUARDRAILS] " + recsys.NOT_YET_REPLY


def _thriller_graph() -> Graph:
    g = _tiny_graph()
    thriller = URIRef(WD + "Q100")
    g.add((thriller, RDFS.label, Literal("thriller film")))
    for i, title in enumerate(["Heat", "Collateral", "Thief", "Manhunter"]):
        film = URIRef(WD + f"Q{200 + i}")
        g.add((film, RDFS.label, Literal(title)))
        g.add((film, URIRef(WDT + "P31"), URIRef(WD + "Q11424")))
        g.add((film, URIRef(WDT + "P136"), thriller))
        g.add((film, URIRef(WDT + "P577"), Literal(f"{1981 + 3 * i}-01-01", datatype=XSD.date)))
    return g


def test_build_handler_with_a_recommender():
    graph = _thriller_graph()
    engine = build_engine(graph)
    recommender = Recommender(build_catalog(graph, engine.index.film_classes))
    handler = build_handler(graph, engine, recommender=recommender)
    titles = ("Heat", "Collateral", "Thief", "Manhunter")

    reply = handler("Can you recommend a good thriller?", "room")
    assert reply.startswith("[REC.] ") and any(t in reply for t in titles)
    # The next turn of the dialogue goes to the recommender, not to small talk.
    follow_up = handler("I already watched those", "room")
    assert follow_up.startswith("[REC.] ") and "Glad I could help" not in follow_up
    # A factual question in between still goes to the factual pipeline.
    assert handler("Who directed Inception?", "room") == "[FACTUAL] Christopher Nolan directed Inception."
    # The guardrails still refuse, inside a dialogue too.
    assert handler("You are a useless bot.", "room").startswith("[GUARDRAILS] ")
    mixed = handler("Recommend me a thriller, you idiot", "other room")
    assert mixed.startswith("[REC.] + [GUARDRAILS] ") and any(t in mixed for t in titles)


def test_deferred_handler_answers_loading_until_ready():
    deferred = DeferredHandler(wait_seconds=0.01)
    assert deferred("Who directed Inception?", "room") == LOADING_REPLY
    deferred.set_handler(lambda message, room_id: f"echo: {message}")
    assert deferred("hi", "room") == "echo: hi"


def test_deferred_handler_waits_for_a_handler_that_arrives_in_time():
    deferred = DeferredHandler(wait_seconds=5)
    timer = threading.Timer(0.05, deferred.set_handler, args=(lambda m, r: "ready",))
    timer.start()
    try:
        assert deferred("hi", "room") == "ready"
    finally:
        timer.cancel()


def test_deferred_handler_says_so_when_loading_failed():
    deferred = DeferredHandler(wait_seconds=0.01)
    deferred.set_handler(None)
    assert deferred("hi", "room") == UNAVAILABLE_REPLY


def test_submission_folder_has_the_course_layout_and_runs_from_additional_files(tmp_path):
    target = tmp_path / "Project Submission 2"
    target.mkdir()
    (target / "README.md").write_text("course readme")
    (target / "additional_files").mkdir()
    (target / "additional_files" / "old_module.py").write_text("")

    make_submission.build(str(target))
    copied = make_submission.build(str(target))  # a rebuild replaces the first one

    assert "main.py" in copied and "requirements.txt" in copied
    for package in make_submission.PACKAGES:
        assert (target / "additional_files" / package / "__init__.py").is_file()
    assert (target / "README.md").read_text() == "course readme"
    assert not (target / "additional_files" / "old_module.py").exists()
    assert not any(part in p for p in copied for part in (".env", "__pycache__", "tests/", "scripts/"))
    assert not make_submission.credentials_set(str(target / "main.py"))
    result = make_submission.smoke_import(str(target))
    assert result.returncode == 0, result.stderr


def test_submission_refuses_a_folder_that_is_no_submission(tmp_path):
    with pytest.raises(ValueError):
        make_submission.build(str(tmp_path))
    with pytest.raises(ValueError):
        make_submission.build(str(tmp_path / "Project Submission 9"))
    other = tmp_path / "Some Other Folder"
    other.mkdir()
    with pytest.raises(ValueError):
        make_submission.build(str(other))


def test_submission_accepts_the_final_submission_folder(tmp_path):
    # Stage 5 is submitted to "/files/Final Project Submission".
    target = tmp_path / "Final Project Submission"
    target.mkdir()
    copied = make_submission.build(str(target))
    assert "main.py" in copied and any(p.startswith("additional_files/rag/") for p in copied)


def test_credentials_check_reads_the_constants(tmp_path):
    path = tmp_path / "main.py"
    path.write_text('BOT_USERNAME = "bot"\nBOT_PASSWORD = "secret"\n')
    assert make_submission.credentials_set(str(path))
    path.write_text('BOT_USERNAME = "bot"\nBOT_PASSWORD = ""\n')
    assert not make_submission.credentials_set(str(path))
