"""Clean-up of typed questions (nlq/spelling.py), from the Stage 2 evaluation
log ("W4hich movie directed by 'Pedro AlmodÃ³var' ...") and live tests."""

import pytest

from nlq.spelling import (
    fix_cue_typos,
    fix_question_word,
    repair_mojibake,
    strip_chat,
    tidy_question,
)


@pytest.mark.parametrize(
    "garbled, fixed",
    [
        ("Pedro AlmodÃ³var", "Pedro Almodóvar"),
        ("AmÃ©lie", "Amélie"),
        ("Schindlerâ€™s List", "Schindler’s List"),
    ],
)
def test_garbled_accents_are_repaired(garbled, fixed):
    assert repair_mojibake(garbled) == fixed


@pytest.mark.parametrize("text", ["Amélie", "Ça commence", "Ångström", "plain text", "Æon Flux"])
def test_correct_text_is_left_alone(text):
    assert repair_mojibake(text) == text


@pytest.mark.parametrize(
    "typed, fixed",
    [
        ("W4hich movie is best?", "Which movie is best?"),
        ("Whcih films did Nolan direct?", "Which films did Nolan direct?"),
        ("Wich film won?", "Which film won?"),
        ("whta is the genre of Alien?", "what is the genre of Alien?"),
        ("WHO DIRECTED JAWS", "WHO DIRECTED JAWS"),
    ],
)
def test_question_word_typos(typed, fixed):
    assert fix_question_word(typed) == fixed


@pytest.mark.parametrize("text", ["That film was great", "Then who directed it?", "Heat director?", "Her cast?"])
def test_real_first_words_stay(text):
    assert fix_question_word(text) == text


@pytest.mark.parametrize(
    "typed, fixed",
    [
        ("who dirceted the shawshank redemtion", "who directed the shawshank redemtion"),
        ("Who stared in Inception?", "Who starred in Inception?"),
        ("When was Alien relased?", "When was Alien released?"),
        ("Who is the directer of Heat?", "Who is the director of Heat?"),
        ("WHO DIRCETED JAWS", "WHO DIRECTED JAWS"),
        ("Which horor films did John Carpenter direct?", "Which horror films did John Carpenter direct?"),
        ("Which comdey films came out in 1999?", "Which comedy films came out in 1999?"),
        ("Is Alien a thriler?", "Is Alien a thriller?"),
        ("Which documentries are about war?", "Which documentaries are about war?"),
    ],
)
def test_relation_word_typos(typed, fixed):
    assert fix_cue_typos(typed) == fixed


@pytest.mark.parametrize(
    "text",
    [
        "Who directed Stared Down?",  # capitalised: likely a title word
        "When was it dated?",  # short words have too many real neighbours
        "Which movies did Nolan direct?",
        "Who wrote the screenplay?",
        "Which eastern european films won awards?",  # one letter from "western": not a genre typo
        "Who directed Horror Express?",
        "What are the best horrors?",
        "Who starred in the movie Hours?",
    ],
)
def test_other_words_stay(text):
    assert fix_cue_typos(text) == text


@pytest.mark.parametrize(
    "typed, cleaned",
    [
        ("titanic director pls", "titanic director"),
        ("Who directed Titanic? thanks", "Who directed Titanic?"),
        ("Hey, quick question: who directed Casablanca?", "who directed Casablanca?"),
        ("hey what year did the lion king come out", "what year did the lion king come out"),
        ("Who produced Parasite, anyone know?", "Who produced Parasite?"),
        ("Hello there! Who directed Heat please?", "Who directed Heat?"),
        ("Hi", "Hi"),  # nothing left after stripping: keep the original
    ],
)
def test_chat_around_the_question_is_dropped(typed, cleaned):
    assert strip_chat(typed) == cleaned


def test_titles_with_chat_words_inside_stay():
    assert strip_chat("Who directed Hello, Dolly!?") == "Who directed Hello, Dolly!?"
    assert strip_chat("Who starred in Thank You for Smoking?") == "Who starred in Thank You for Smoking?"


def test_the_stage_2_evaluation_question():
    assert tidy_question("W4hich movie directed by 'Pedro AlmodÃ³var' has the highest user rating?") == (
        "Which movie directed by 'Pedro Almodóvar' has the highest user rating?"
    )
