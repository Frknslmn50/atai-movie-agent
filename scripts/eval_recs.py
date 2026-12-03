"""Replay the Stage 4 example dialogues on the real graph and check every recommendation.

Run from the repo root:

    python -m scripts.eval_recs            # rules and templates only
    python -m scripts.eval_recs --llm      # with the guardrail model (GPU build: it also rewords)

Each dialogue comes from the OLAT task page (2026-11-18), follows its
pattern, or is one of the questions of Evaluation 4 (2026-12-02). After each bot turn, every film the bot just recommended is checked
against the turn's gold answer set with an ASK query on the graph, written
independently of recsys/ ("any drama movie from the 90s" -> genre drama
film, P136/P279*, released 1990-1999). A turn that asks a question instead
of recommending has no gold set.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

from rdflib import URIRef

PREFIX = (
    "PREFIX wdt: <http://www.wikidata.org/prop/direct/> "
    "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "
)


def label_is(var: str, text: str) -> str:
    return f'{var} rdfs:label ?{var[1:]}_l . FILTER(STR(?{var[1:]}_l) = "{text}")'


def genre(name: str) -> str:
    return f"?film wdt:P136/wdt:P279* ?g . {label_is('?g', name)}"


def years(lo: int, hi: int) -> str:
    return f"?film wdt:P577 ?date . FILTER(YEAR(?date) >= {lo} && YEAR(?date) <= {hi})"


def credit(prop: str, name: str) -> str:
    return f"?film wdt:{prop} ?who . {label_is('?who', name)}"


GOLD = {
    "canonero_award": credit("P2515", "Milena Canonero")
    + " { ?film wdt:P166 ?award } UNION { ?film wdt:P1411 ?award } "
    + label_is("?award", "Academy Award for Best Costume Design"),
    "horror_2010s": genre("horror film") + " " + years(2010, 2019),
    "park_chan_wook": credit("P57", "Park Chan-wook"),
    "drama_90s": genre("drama film") + " " + years(1990, 1999),
    "animated": genre("animated film"),
    "burton_2000s": credit("P57", "Tim Burton") + " " + years(2000, 2009),
    "bonham_carter_2000s": credit("P161", "Helena Bonham Carter") + " " + years(2000, 2009),
    "mollo": credit("P2515", "John Mollo"),
    "herzog": credit("P57", "Werner Herzog"),
    "herzog_drama": credit("P57", "Werner Herzog") + " " + genre("drama film"),
    "wong_kar_wai": credit("P57", "Wong Kar-wai"),
    "wong_kar_wai_drama": credit("P57", "Wong Kar-wai") + " " + genre("drama film"),
    "mcdonagh": credit("P57", "Martin McDonagh"),
    "korean_thriller_2000s": genre("thriller film") + " ?film wdt:P495 ?c . " + label_is("?c", "South Korea")
    + " " + years(2000, 2009),
    "bonham_carter_no_horror": credit("P161", "Helena Bonham Carter")
    + " FILTER NOT EXISTS { ?film wdt:P136/wdt:P279* ?h . ?h rdfs:label ?hl . FILTER(STR(?hl) = \"horror film\") }",
    # The questions of Evaluation 4 (2026-12-02, three rounds), by their main criterion.
    "wright": credit("P57", "Edgar Wright"),
    "wright_or_writer": "{ " + credit("P57", "Edgar Wright") + " } UNION { " + credit("P58", "Edgar Wright") + " }",
    "vinterberg": credit("P57", "Thomas Vinterberg"),
    "koreeda": credit("P57", "Hirokazu Koreeda"),
    "koreeda_90s": credit("P57", "Hirokazu Koreeda") + " " + years(1990, 1999),
    "aronofsky": credit("P57", "Darren Aronofsky"),
    "linklater": credit("P57", "Richard Linklater"),
    "glicker": credit("P2515", "Danny Glicker"),
    "sirk_50s": credit("P57", "Douglas Sirk") + " " + years(1950, 1959),
    "hudson_50s": credit("P161", "Rock Hudson") + " " + years(1950, 1959),
    "akin": credit("P57", "Fatih Akin"),
    "dalton": credit("P2515", "Phyllis Dalton"),
    "santaolalla_2000s": credit("P86", "Gustavo Santaolalla") + " " + years(2000, 2009),
    "bernal_2000s": credit("P161", "Gael García Bernal") + " " + years(2000, 2009),
    "western_eastwood": genre("Western film") + " " + credit("P161", "Clint Eastwood"),
}

# (user turn, gold set of the films the bot recommends in reply, or None for a question)
DIALOGUES: list[list[tuple[str, str | None]]] = [
    [("I enjoyed The Grand Budapest Hotel, Marie Antoinette, and Barry Lyndon. Can you recommend some movies to me?",
      "canonero_award")],
    [("I like The Witch, The Babadook, and Get Out. Can you recommend some movies?", "horror_2010s")],
    [("I enjoyed The Handmaiden and Decision to Leave. What else do you recommend?", "park_chan_wook")],
    [("Recommend me a drama movie", None), ("I like 90s movies actually", "drama_90s")],
    [("Recommend me a cartoon to watch", None),
     ("I do not mind, but I want something short, maximum 75 min length because I don't have all evening.",
      "animated")],
    [("I like movies directed by Tim Burton from the 2000s, can you recommend me something to watch?", "burton_2000s"),
     ("I already watched all of them", None), ("yes, she is good!", "bonham_carter_2000s")],
    [("I watched Star Wars and Ghandi and I really liked them, what other similar movies could I watch?", "mollo"),
     ("that is ok, I think I would like the movies he worked on even if he didn't win an award", "mollo")],
    [("I like Aguirre, the Wrath of God, Bad Lieutenant: Port of Call New Orleans, and The Enigma of Kaspar Hauser. "
      "Can you recommend some movies?", "herzog_drama"),
     ("I already watched Nosferatu the Vampyre but I didn't like it.", "herzog_drama")],
    [("I like Ashes of Time, Fallen Angels, and The Grandmaster. Can you recommend some movies?", "wong_kar_wai"),
     ("I would prefer drama movies.", "wong_kar_wai_drama")],
    [("I liked In Bruges and Three Billboards Outside Ebbing, Missouri. What other movies would you recommend?",
      "mcdonagh")],
    [("Recommend me some Korean thrillers from the 2000s", "korean_thriller_2000s")],
    [("I want to watch something with Helena Bonham Carter but no horror please", "bonham_carter_no_horror")],
    # Evaluation 4, round 1.
    [("Given that I like Scott Pilgrim vs. the World, Baby Driver, and Hot Fuzz, can you recommend some movies?",
      "wright_or_writer")],
    [("What should I watch next if I enjoyed The Commune, Submarino, and The Celebration?", "vinterberg")],
    [("I like Nobody Knows, Shoplifters, and Like Father, Like Son. Can you recommend some movies?", "koreeda"),
     ("I prefer 90s movies actually.", "koreeda_90s")],
    # Round 2.
    [("Given that I like The Fountain, The Wrestler, and Pi, can you recommend some movies?", "aronofsky")],
    [("I really enjoyed Before Midnight, Before Sunset, and Boyhood. What other movies would you recommend based "
      "on my taste?", "linklater")],
    [("I watched Milk and Up in the Air and I really liked them, what other similar movies could I watch?", "glicker"),
     ("Okay, I'd be interested in other movies Danny Glicker worked on as a costume designer", "glicker")],
    [("I like movies directed by Douglas Sirk from the 1950s, can you recommend me something to watch?", "sirk_50s"),
     ("I already watched all of them.", None), ("yes, he is good!", "hudson_50s")],
    # Round 3.
    [("I'm a fan of The Edge of Heaven, Goodbye Berlin, and Soul Kitchen. Could you suggest some similar films I "
      "might enjoy?", "akin")],
    [("I watched The Princess Bride and Much Ado About Nothing and I really liked them, what other similar movies "
      "could I watch?", "dalton"),
     ("that is ok, I think I would like the movies she worked on even if they are not romantic comedies.", "dalton")],
    [("I like movies scored by Gustavo Santaolalla from the 2000s, can you recommend me something to watch?",
      "santaolalla_2000s"),
     ("I already watched all of them.", None), ("yes, he is good!", "bernal_2000s")],
    [("Recommend me a western movie.", None),
     ("Actually, I'd prefer something starring Clint Eastwood.", "western_eastwood")],
]


def in_gold(graph, film: URIRef, gold: str) -> bool:
    query = f"{PREFIX} ASK {{ VALUES ?film {{ <{film}> }} {GOLD[gold]} }}"
    return bool(graph.query(query).askAnswer)


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay and check the Stage 4 example dialogues.")
    parser.add_argument("--llm", action="store_true", help="load the guardrail model (labels unclear turns, rewords)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    sys.stdout.reconfigure(encoding="utf-8")

    from config.settings import Settings
    from kg.graph import load_graph
    from main import default_data_dir, default_model_path
    from nlq.entities import build_film_classes
    from recsys.catalog import build_catalog
    from recsys.dialogue import Recommender

    data_dir = os.getenv("DATA_DIR") or default_data_dir()
    started = time.time()
    graph = load_graph(Settings("", "", "", data_dir))
    catalog = build_catalog(graph, build_film_classes(graph), data_dir)
    llm = None
    if args.llm:
        from guardrails import LABELS, build_messages
        from llm import load_label_scorer

        llm = load_label_scorer(default_model_path(), LABELS, warm_up_messages=build_messages("Hi"))
    recommender = Recommender(catalog, llm=llm)
    print(f"Loaded in {time.time() - started:.0f}s: {len(catalog)} films; "
          f"LLM {'on ' + ('GPU' if llm.on_gpu else 'CPU') if llm else 'off'}\n")

    checked = correct = 0
    slow = []
    for number, dialogue in enumerate(DIALOGUES, 1):
        room = f"eval-{number}"
        print(f"--- dialogue {number}")
        for text, gold in dialogue:
            turn_started = time.perf_counter()
            reply = recommender.respond(text, room)
            seconds = time.perf_counter() - turn_started
            if seconds > 3:
                slow.append((seconds, text))
            state = recommender.rooms.get(room)
            shown = list(state.last) if state is not None else []
            print(f"  U: {text}\n  B: {reply}  ({seconds:.2f}s)")
            if gold is None:
                continue
            if not shown:
                print(f"     MISS: no film recommended (gold: {gold})")
                checked += 1
                continue
            for film in shown:
                ok = in_gold(graph, film, gold)
                checked += 1
                correct += ok
                if not ok:
                    print(f"     MISS: {catalog.films[film].label} is not in {gold}")
        print()
    print(f"== {correct}/{checked} recommended films are in their gold set")
    if slow:
        print("slow turns: " + "; ".join(f"{s:.1f}s {t[:40]!r}" for s, t in slow))
    return 0 if correct == checked else 1


if __name__ == "__main__":
    sys.exit(main())
