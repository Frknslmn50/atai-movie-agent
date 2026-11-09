"""Question parser: natural-language question -> structured `Intent`.

Pipeline:
1. Mask entity mentions that must not be split by cue matching (quoted
   strings; capitalised n-grams that exactly match a graph label, so the
   "Star" in "Star Wars" is not read as the *star in* relation).
2. Scan for relation cues and modifiers (`nlq.relations.Lexicon`). The text
   between them are "segments" that contain the entity mentions.
3. Pair each relation cue with its entity mention, link mentions to graph
   entities (fuzzy, typo tolerant) and decide each relation's direction from
   the graph itself: "who directed X" and "what did X direct" both resolve by
   checking whether the linked entity is the subject or the object of the
   property.
4. Assemble a `Lookup`, `Search` or `Ask` intent.
"""

import re
from dataclasses import dataclass

from rdflib import Graph, URIRef

from nlq.entities import EntityIndex, is_film, link_entity, rank_candidates
from nlq.intents import Ask, Constraint, Hop, Intent, Lookup, Search, ValueFilter
from nlq.genres import P_GENRE
from nlq.relations import (
    DDIS_RATING,
    FILM_PROPS,
    FLIPPED_OP,
    P_DATE,
    InverseCue,
    Lexicon,
    ObjectCue,
    WeakCue,
    _p,
)

FILLERS = frozenset(
    """
    who whom whose what which when where how many much is are was were be been
    did do does done has have had having the a an of in on at by for to from
    that this those these there me tell give list name show find get please
    also and or with about it its his her their s as are can could would
    movie movies film films one ones all every any some other than
    i you we they he she
    receive receives received receiving
    belong belongs belonging genre genres
    feature features originally
    both total overall altogether official money
    pls plz
    """.split()
)
_YES_NO_STARTERS = frozenset(
    "is are was were did does do has have had can could".split()
)
_SMALL_WORDS = frozenset("of the and in a an on at for to de la le vs and".split())
_QUESTION_WORDS = frozenset("who whom whose what which when where how why".split())
_GENRE_NOUNS = frozenset("film films movie movies genre".split())
_TITLE_LEADERS = frozenset("the a an there it her his one this".split())
_TITLE_TRAILERS = frozenset("list her him it me you us them one".split())

_QUOTE_RE = re.compile(r"[\"“”]([^\"“”]+)[\"“”]|(?<!\w)['‘]([^'‘’]+)['’](?!\w)")
_EDGE_PUNCT = " \t\n?!.,;:\"“”()[]"

# Property priority for inferring what an unlabeled entity ("comedy films")
# means as a constraint on films.
_LINK_PROPS = [_p(n) for n in "P136 P495 P364 P57 P58 P161 P162 P86 P272 P750 P840 P915 P921".split()]
_P_DIRECTOR = _p("P57")
_P_CAST = _p("P161")
_DATE_PROPS = {_p("P569"), _p("P570")}
_PLACE_PROPS = {_p("P19"), _p("P20")}
_NO_LINK = URIRef("urn:atai:no-link")
# "not released after X" means released on or before X.
_NEGATED_OP = FLIPPED_OP
_DATE_QUESTION_RE = re.compile(r"^\W*when\b|\b(?:what|which) (?:year|date)\b")


def _mask(
    question: str,
    index: EntityIndex,
    graph: Graph,
    reserved: frozenset[str] = frozenset(),
    any_case: Lexicon | None = None,
) -> tuple[str, dict[str, str]]:
    """Replace quoted strings and exact-match capitalised titles by placeholders.

    `reserved` are bare genre words: a capitalised film title equal to one
    ("Who directed Drama?") stays a title instead of becoming a genre.
    With a lexicon in `any_case`, lowercase titles ("the producers") are
    protected too, except phrases it reads as one genre or cue ("science fiction").
    """
    protected: dict[str, str] = {}

    def quote(m: re.Match) -> str:
        token = f"qzent{len(protected)}z"
        protected[token] = m.group(1) or m.group(2)
        return f" {token} "

    text = _QUOTE_RE.sub(quote, question)
    tokens = text.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        replaced = False
        first = tokens[i].strip(_EDGE_PUNCT)
        starts_title = (
            any_case is not None or first[:1].isupper() or first[:1].isdigit()
        ) and first.lower() not in _QUESTION_WORDS
        if starts_title:
            for j in range(min(len(tokens), i + 8), i + 1, -1):
                span = [t.strip(_EDGE_PUNCT) for t in tokens[i:j]]
                inner_ok = any_case is not None or all(
                    w[:1].isupper() or w[:1].isdigit() or w.lower() in _SMALL_WORDS
                    for w in span
                )
                last_small = span[-1].lower() in _SMALL_WORDS
                phrase = " ".join(span)
                if inner_ok and not last_small and index.has_exact(phrase):
                    if any_case is not None and any(
                        s.start == 0 and s.end >= len(phrase) for s in any_case.scan(phrase.lower())
                    ):
                        continue
                    token = f"qzent{len(protected)}z"
                    protected[token] = phrase
                    trailing = tokens[j - 1][len(tokens[j - 1].rstrip(_EDGE_PUNCT)) :]
                    out.append(token + trailing)
                    i = j
                    replaced = True
                    break
        next_word = tokens[i + 1].strip(_EDGE_PUNCT).lower() if i + 1 < len(tokens) else ""
        if (
            not replaced
            and i > 0
            and first[:1].isupper()
            and (first.lower() in FILLERS or first.lower() in reserved)
            and next_word not in _GENRE_NOUNS  # "Western films": a genre, not the title
            and _is_film(index, graph, first)
        ):
            # Filler-like title in mid-sentence ("Who directed Her?").
            token = f"qzent{len(protected)}z"
            protected[token] = first
            out.append(token + tokens[i][len(tokens[i].rstrip(_EDGE_PUNCT)) :])
            i += 1
            replaced = True
        if not replaced:
            out.append(tokens[i])
            i += 1
    return " ".join(out), protected


def _clean_tokens(segment: str) -> list[str]:
    tokens = []
    for raw in segment.split():
        tok = raw.strip(_EDGE_PUNCT)
        if tok.lower().endswith(("'s", "’s")):
            tok = tok[:-2]
        if tok:
            tokens.append(tok)
    return tokens


def _singular_variants(span: str) -> list[str]:
    head, _, last = span.rpartition(" ")
    variants = []
    if last.endswith("ies"):
        variants.append(last[:-3] + "y")
    if last.endswith("es"):
        variants.append(last[:-2])
    if last.endswith("s"):
        variants.append(last[:-1])
    return [f"{head} {v}".strip() for v in variants]


def _is_film(index: EntityIndex, graph: Graph, span: str) -> bool:
    return any(is_film(graph, c, index.film_classes) for c in index.candidates(span))


def extract_mention(
    segment: str, index: EntityIndex, protected: dict[str, str] | None = None
) -> str | None:
    """The entity mention inside `segment`, or None if it is only filler words.

    Prefers the longest sub-span (with only filler words trimmed off its
    edges) that exactly matches a graph label. A span made only of filler
    words ("movies") is never a mention here; filler-like titles such as
    "Her" are protected earlier, in `_mask`. Otherwise returns the trimmed
    text so the caller can fuzzy-match it (typos).
    """
    raw_tokens = _clean_tokens(segment)
    protected = protected or {}
    tokens = [protected.get(t, t) for t in raw_tokens]  # masked titles back
    n = len(tokens)
    is_filler = [t.lower() in FILLERS for t in raw_tokens]
    prefix_ok = [all(is_filler[:i]) for i in range(n + 1)]
    suffix_ok = [all(is_filler[j:]) for j in range(n + 1)]

    for i in range(n):
        if not prefix_ok[i]:
            break
        for j in range(n, i, -1):
            if not suffix_ok[j]:
                continue
            span = " ".join(tokens[i:j])
            if not all(is_filler[i:j]):
                if index.has_exact(span):
                    return span
                if any(index.has_exact(v) for v in _singular_variants(span)):
                    return span

    content = [k for k, f in enumerate(is_filler) if not f]
    if not content:
        return None
    start, end = content[0], content[-1] + 1
    if start > 0 and tokens[start - 1].lower() in _TITLE_LEADERS:
        start -= 1
    if end < n and tokens[end].lower() in _TITLE_TRAILERS:
        end += 1
    return " ".join(tokens[start:end])


def _split_names(segment: str, index: EntityIndex, protected: dict[str, str]) -> list[str]:
    """"Christian Bale and Michael Caine": one part per name, but only when
    each part names an entity exactly and the whole is no title ("Bonnie and Clyde")."""
    parts = re.split(r"\s+(?:and|&)\s+", segment)
    if len(parts) < 2:
        return [segment]
    whole = extract_mention(segment, index, protected)
    if whole and index.has_exact(whole):
        return [segment]
    mentions = [extract_mention(part, index, protected) for part in parts]
    return parts if all(m and index.has_exact(m) for m in mentions) else [segment]


def _link(
    surface: str, index: EntityIndex, graph: Graph, hints: set[URIRef]
) -> URIRef | None:
    """Link a mention (trying singular variants) to an entity."""
    attempts = [surface] + _singular_variants(surface)
    for attempt in attempts:
        if index.has_exact(attempt):
            return link_entity(attempt, index, graph, hints)
    return link_entity(surface, index, graph, hints)


@dataclass
class _Group:
    cues: list[tuple[URIRef, ...]]
    mention: str | None
    other: str | None
    negated: bool
    after: bool = False  # the mention follows the cue ("based on Yojimbo")


def _build_groups(
    items: list[tuple], index: EntityIndex, protected: dict[str, str], yes_no: bool
) -> tuple[list[_Group], list[tuple[str, bool]], list[tuple[URIRef, bool]]]:
    """Pair relation cues with mentions.

    Returns (groups, cue-less mentions, genre phrases). Each genre phrase
    carries whether a negation word ("not", "without"...) came just before it.
    """
    tokens: list[tuple] = []
    for item in items:
        if item[0] == "S":
            for part in _split_names(item[1], index, protected):
                mention = extract_mention(part, index, protected)
                if mention:
                    tokens.append(("S", mention))
        else:
            if item[0] == "C" and tokens and tokens[-1] == item:
                continue  # "wrote the screenplay": one relation, two cue words
            tokens.append(item)

    groups: list[_Group] = []
    loose: list[tuple[str, bool]] = []
    genres: list[tuple[URIRef, bool]] = []
    pending: list[tuple[str, bool]] = []
    neg = False
    i = 0
    while i < len(tokens):
        kind = tokens[i][0]
        if kind == "N":
            neg = True
            i += 1
        elif kind == "G":
            genres.append((tokens[i][1], neg))
            neg = False
            i += 1
        elif kind == "C":
            cues = [tokens[i][1]]
            j = i + 1
            while j < len(tokens) and tokens[j][0] == "C":
                if pending and j + 1 < len(tokens) and tokens[j + 1][0] == "S":
                    break
                cues.append(tokens[j][1])
                j += 1
            mention = other = None
            mention_neg = after = False
            if j < len(tokens) and tokens[j][0] == "S":
                mention = tokens[j][1]
                after = True
                j += 1
                if yes_no and pending:
                    other = pending.pop()[0]
            elif pending:
                mention, mention_neg = pending.pop()
            elif groups and neg:
                mention = groups[-1].mention
            if mention:
                groups.append(_Group(cues, mention, other, neg or mention_neg, after))
            neg = False
            i = j
        else:
            pending.append((tokens[i][1], neg))
            neg = False
            i += 1
    loose.extend(pending)
    return groups, loose, genres


def _resolve_hops(
    graph: Graph, entity: URIRef, cues: list[tuple[URIRef, ...]], repair: bool = True
):
    """Pick a concrete property and direction per cue by looking at the graph.

    Without `repair` a relation with no data stays as asked (a when-question
    must not turn into a list of films)."""
    frontier = {entity}
    hops: list[Hop] = []
    for pos, alternatives in enumerate(reversed(cues)):
        chosen = None
        for prop in alternatives:
            nxt = {o for node in frontier for o in graph.objects(node, prop)}
            if nxt:
                chosen, frontier = Hop(prop), nxt
                break
        if chosen is None and pos == 0:
            for prop in alternatives:
                if next(graph.subjects(prop, entity), None) is not None:
                    chosen = Hop(prop, inverse=True)
                    break
        if chosen is None:
            # The cue's relation has no data for this entity ("produced in
            # the United States": a country is no producer). Ask the graph
            # what the entity is a value of instead (country of origin).
            repaired = _infer_constraint_prop(graph, entity) if pos == 0 and repair else None
            if repaired is not None and not _may_repair(alternatives, repaired):
                # Keep the relation asked. The repair offered another film
                # role only because the entity holds one elsewhere, so it is a
                # person and stays the object ("films Greta Gerwig produced":
                # none); a value relation keeps the film as its subject.
                person = alternatives[0] in _ROLE_PROPS and repaired in _ROLE_PROPS
                hops.append(Hop(alternatives[0], inverse=person))
                break
            hops.append(Hop(repaired, inverse=True) if repaired else Hop(alternatives[0]))
            break
        hops.append(chosen)
    return hops


def _forced_hop(group: _Group) -> Hop | None:
    """The hop for a cue whose direction the words decide, not the graph
    (`ObjectCue`, `InverseCue`); None for every other cue."""
    if len(group.cues) != 1:
        return None
    cue = group.cues[0]
    if isinstance(cue, InverseCue):
        return Hop(cue[0], inverse=True)
    if isinstance(cue, ObjectCue):
        return Hop(cue[0], inverse=group.after)
    return None


# Relations whose values are dates, numbers or IDs, and a person's own
# relations (spouse, parents, birthplace...): an entity without one simply
# has no such value, and no other relation means the same ("the rating of The
# Godfather" must not become "films based on The Godfather", "who is Taylor
# Swift married to" not "films Taylor Swift starred in").
_VALUE_PROPS = {
    _p(n) for n in "P577 P2142 P345 P569 P570 P1657 P26 P22 P25 P40 P19 P20 P106 P21 P69".split()
} | {DDIS_RATING}
# A person's roles on a film: asking for one never means another ("How many
# films did Greta Gerwig produce?" must not answer how many she starred in).
_ROLE_PROPS = {_p(n) for n in "P57 P58 P161 P162 P86 P344 P1040".split()}


def _may_repair(asked: tuple[URIRef, ...], repaired: URIRef) -> bool:
    """Whether the asked relation may be replaced by `repaired` (see `_resolve_hops`)."""
    if any(prop in _VALUE_PROPS for prop in asked):
        return False
    return not (any(prop in _ROLE_PROPS for prop in asked) and repaired in _ROLE_PROPS)


def _find_film(surface: str, index: EntityIndex, graph: Graph) -> URIRef | None:
    """The film a mention names (exact or fuzzy), or None if it names no film."""
    found = index.candidates(surface) or index.fuzzy_candidates(surface)
    films = [c for c in found if is_film(graph, c, index.film_classes)]
    return rank_candidates(graph, films, set(), index.film_classes)[0] if films else None


def _link_generic(
    surface: str, index: EntityIndex, graph: Graph
) -> tuple[URIRef, URIRef] | None:
    """Link a cue-less mention ("comedies") to (entity, film property).

    Tries singular and "<x> film" variants; keeps the first candidate that
    some film property actually points at.
    """
    attempts = [surface] + _singular_variants(surface)
    attempts += [f"{a} film" for a in list(attempts)]
    for attempt in attempts:
        for entity in index.candidates(attempt):
            prop = _infer_constraint_prop(graph, entity)
            if prop is not None:
                return entity, prop
    return None


def _infer_constraint_prop(graph: Graph, entity: URIRef) -> URIRef | None:
    """For a cue-less mention ("comedy films"): which film property points at it?"""
    counts = {prop: sum(1 for _ in graph.subjects(prop, entity)) for prop in _LINK_PROPS}
    directed, acted = counts[_P_DIRECTOR], counts[_P_CAST]
    if directed or acted:
        # A person: "Spielberg movies" means films he directed (he also
        # produced more films than he directed), "Tom Hanks films" the ones
        # he acted in.
        if directed >= 3 and directed >= acted:
            return _P_DIRECTOR
        return _P_CAST if acted >= directed else _P_DIRECTOR
    best = max(counts, key=counts.get)
    return best if counts[best] else None


_DATE_VERBS_AT_END = re.compile(
    r"(?:\b(?:was|were|is|are|made|released|came|come|out|produced|filmed|shot|"
    r"premiered|published)\s*)+$"
)


def _absorb_year_context(items: list[tuple]) -> None:
    """Turn "released in 1999" / "were made in the 1930s" into a plain filter.

    The year phrase itself becomes a release-date filter, so the words that
    only introduce it must not become anything else: trailing date verbs
    just before it are removed, and a release-date cue ("released",
    "came out") directly before it is dropped instead of being paired with
    some unrelated entity mention.
    """
    if not items or items[-1][0] != "S":
        return
    text = _DATE_VERBS_AT_END.sub("", items[-1][1].rstrip())
    items[-1] = ("S", text)
    only_fillers = all(t.lower() in FILLERS for t in _clean_tokens(text))
    previous = items[-2] if len(items) >= 2 else None
    date_like = previous is not None and previous[0] == "C" and (
        previous[1] == (P_DATE,) or isinstance(previous[1], WeakCue)  # "made in 1999"
    )
    if only_fillers and date_like:
        del items[-2:]


def _negates_year(items: list[tuple]) -> bool:
    """Drop a "not" that negates the year filter right after it ("not
    released in the 2000s"); True if there was one."""
    k = len(items) - 1
    while k >= 0 and items[k][0] == "S" and all(
        t.lower() in FILLERS for t in _clean_tokens(items[k][1])
    ):
        k -= 1
    if k >= 0 and items[k] == ("N",):
        del items[k]
        return True
    return False


def parse_question(
    question: str, graph: Graph, index: EntityIndex, lexicon: Lexicon, any_case: bool = False
) -> Intent | None:
    """Parse `question` into an intent, or None if it can't be understood.

    `any_case` also treats lowercase titles as titles (see `_mask`).
    """
    if not any(c.islower() for c in question):
        question = question.lower()
    masked, protected = _mask(
        question, index, graph, lexicon.genre_words, lexicon if any_case else None
    )
    low = masked.lower()
    spans = lexicon.scan(low)

    items: list[tuple] = []
    count = False
    sort = None
    limit = None
    years: list[tuple[str, int]] = []
    not_years: list[list[tuple[str, int]]] = []
    filters: list[ValueFilter] = []
    pos = 0
    for span in spans:
        items.append(("S", low[pos : span.start]))
        pos = span.end
        if span.kind == "cue":
            items.append(("C", span.payload))
        elif span.kind == "neg":
            items.append(("N",))
        elif span.kind == "genre":
            items.append(("G", span.payload))
        elif span.kind == "count":
            count = True
        elif span.kind == "sort":
            sort = span.payload[:2]  # (property, ASC/DESC)
            if span.payload[2]:  # "top 3 rated" carries its own limit
                limit = span.payload[2]
        elif span.kind == "limit":
            limit = span.payload
        elif span.kind == "year":
            _absorb_year_context(items)
            if _negates_year(items):
                not_years.append(list(span.payload))
            else:
                years.extend(span.payload)
        elif span.kind == "date":
            _absorb_year_context(items)
            payload = span.payload
            if _negates_year(items):
                if len(payload) != 1:
                    return None  # "not released in March 2027": no single filter says that
                payload = [(_NEGATED_OP[payload[0][0]], payload[0][1])]
            filters.extend(ValueFilter(P_DATE, op, day, "date") for op, day in payload)
        elif span.kind == "threshold":
            prop, op, value = span.payload  # a negation in front is already applied
            filters.append(ValueFilter(prop, op, value, "number"))
    items.append(("S", low[pos:]))
    if any(i[0] == "C" and not isinstance(i[1], WeakCue) for i in items):
        # A weak cue ("made") is only filler next to a stronger relation word.
        items = [i for i in items if not (i[0] == "C" and isinstance(i[1], WeakCue))]

    first_word = low.split()[0] if low.split() else ""
    yes_no = first_word in _YES_NO_STARTERS
    groups, loose, genres = _build_groups(items, index, protected, yes_no)
    if yes_no and not groups:
        ask = _ask_without_cue(graph, index, loose, genres)
        if ask is not None:
            return ask

    resolved: list[tuple[URIRef, list[Hop], bool]] = []
    for group in groups:
        hints = set(_fit_question_word(group.cues, low)[-1])
        entity = _link(group.mention, index, graph, hints)
        if entity is None:
            return None
        if yes_no and group.other and len(group.cues) == 1:
            other = _link(group.other, index, graph, hints)
            if other is not None:
                return _ask(graph, entity, other, group.cues[0])
        cues = _fit_question_word(group.cues, low)
        forced = _forced_hop(group)
        if forced is not None:
            hops = [forced]
        else:
            hops = _resolve_hops(graph, entity, cues, repair=not _DATE_QUESTION_RE.search(low))
        resolved.append((entity, hops, group.negated))

    constraints: list[Constraint] = [
        Constraint(P_GENRE, genre, negated) for genre, negated in genres
    ]
    exclude: list[URIRef] = []
    for surface, negated in loose:
        film = _find_film(surface, index, graph) if negated else None
        if film is not None:
            exclude.append(film)  # "except Rushmore", "other than Lolita"
            continue
        found = _link_generic(surface, index, graph)
        if found is None:
            return None
        constraints.append(Constraint(found[1], found[0], negated))

    modifiers = bool(count or sort or limit or years or not_years or filters)
    single_lookup = (
        len(resolved) == 1
        and not constraints
        and not exclude
        and not resolved[0][2]
        and not any(h.inverse for h in resolved[0][1])
        and not sort
        and not years
        and not not_years
        and not filters
        and not (count and resolved[0][1][0].inverse)
    )
    if single_lookup:
        entity, hops, _ = resolved[0]
        return Lookup(entity, hops, count=count)  # hops are entity-first

    for entity, hops, negated in resolved:
        if len(hops) != 1 or not hops[0].inverse:
            return None  # chained / subject-side relations only make sense alone
        constraints.append(Constraint(hops[0].prop, entity, negated))
    if not constraints and not modifiers:
        return None

    film_only = (
        bool(sort or count or years or not_years or filters)
        or any(c.prop in FILM_PROPS for c in constraints)
        or bool(re.search(r"\b(movie|film)s?\b", low))
    )
    if sort and limit is None:
        limit = 1
    return Search(constraints, film_only, count, sort, limit, years, exclude, not_years, filters)


def _fit_question_word(cues: list[tuple[URIRef, ...]], low: str) -> list[tuple[URIRef, ...]]:
    """"When ..." keeps the date alternatives of the answer relation, "Where ..."
    the place ones ("born" is a birthplace or a date of birth)."""
    keep = _DATE_PROPS if low.startswith("when") else _PLACE_PROPS if low.startswith("where") else None
    fitting = tuple(p for p in cues[0] if keep and p in keep)
    return [fitting] + cues[1:] if fitting else cues


def _ask_without_cue(
    graph: Graph, index: EntityIndex, loose: list[tuple[str, bool]], genres: list
) -> Ask | None:
    """Yes/no questions without a relation word: "Is Inception a comedy?" (a
    genre phrase), "Was Michael Caine in Inception?" (two names, any relation)."""
    if len(loose) != 1 or loose[0][1]:
        return None
    if len(genres) == 1 and not genres[0][1]:
        film = _find_film(loose[0][0], index, graph)
        return Ask(film, P_GENRE, genres[0][0]) if film is not None else None
    words = loose[0][0].split()
    for k in range(1, len(words) - 1):
        left, right = " ".join(words[:k]), " ".join(words[k + 1 :])
        if words[k].lower() in FILLERS and index.has_exact(left) and index.has_exact(right):
            a, b = link_entity(left, index, graph), link_entity(right, index, graph)
            for s, o in ((a, b), (b, a)):
                prop = next(graph.predicates(s, o), None)
                if prop is not None:
                    return Ask(s, prop, o)
            return Ask(a, _NO_LINK, b)
    return None


def _ask(graph: Graph, a: URIRef, b: URIRef, alternatives: tuple[URIRef, ...]) -> Ask:
    """Yes/no: test both orientations; default to (a prop b) if none holds."""
    for prop in alternatives:
        if (a, prop, b) in graph:
            return Ask(a, prop, b)
        if (b, prop, a) in graph:
            return Ask(b, prop, a)
    return Ask(a, alternatives[0], b)
