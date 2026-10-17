"""Question parser: natural-language question -> structured `Intent`.

Pipeline:
1. Mask entity mentions that must not be split by cue matching (quoted
   strings; capitalised n-grams that exactly match a graph label, so the
   "Star" in "Star Wars" is not read as the *star in* relation). The lenient
   pass (`lowercase_titles=True`) also masks lowercase film titles that
   contain cue or filler words ("who directed the sound of music").
2. Scan for relation cues and modifiers (`nlq.relations.Lexicon`). The text
   between them are "segments" that contain the entity mentions.
3. Pair each relation cue with its entity mention, link mentions to graph
   entities (fuzzy, typo tolerant) and decide each relation's direction from
   the graph itself: "who directed X" and "what did X direct" both resolve by
   checking whether the linked entity is the subject or the object of the
   property. "When"/"where" questions keep only the date/place alternatives
   of a cue ("When was X born?" asks for the date of birth).
4. Assemble a `Lookup`, `Search` or `Ask` intent. Entities that share the
   linked entity's exact label and type (remakes such as the four "A Star Is
   Born" films) are answered together, as a label-based SPARQL query would,
   unless a year picks one of them ("the 2021 film Dune"). Yes/no questions
   become ASK queries ("Is Christopher Nolan a director?").
"""

import re
from dataclasses import dataclass

from rdflib import Graph, URIRef
from rdflib.namespace import RDFS

from nlq.entities import INSTANCE_OF, EntityIndex, is_film, link_entity, normalize
from nlq.intents import NO_SUCH_PROPERTY, Ask, Constraint, Hop, Intent, Lookup, Search
from nlq.relations import (
    DATE_PROPS,
    DDIS_RATING,
    FILM_PROPS,
    P_BIRTH_DATE,
    P_BIRTH_PLACE,
    P_BOX_OFFICE,
    P_DATE,
    P_DEATH_DATE,
    P_DEATH_PLACE,
    P_DIRECTOR,
    P_ORIGIN,
    P_PRODUCER,
    PLACE_PROPS,
    UNION_CUES,
    Lexicon,
    Span,
    number_in,
    wdt,
)

FILLERS = frozenset(
    """
    who whom whose what which when where how many much is are was were be been
    did do does done has have had having the a an of in on at by for to from
    that this those these there me tell give list name show find get please
    also and or nor but with about it its his her their s as can could would
    movie movies film films one ones all every any some other than both together
    i you we they he she him them himself herself itself themselves
    got gets called named titled entitled
    someone anyone anything something actually originally initially exactly know
    total overall altogether so far ever currently already
    belong belongs belonging money
    official main full entire whole complete worldwide principal lead leading
    primary major key actual real specific general various different several
    original involved spoken shown used available
    cinema cinemas theater theaters theatre theatres
    """.split()
)
# A pronoun standing for the name mentioned before: "films by X not written
# by him", "films X directed that he also wrote". Not a final "her", which
# is also a film title ("Did Joaquin Phoenix star in her?").
_PRONOUN_RE = re.compile(r"\bby\s+(?:him|her)\b|\b(?:he|she)\s+\w")
# Relation cues phrased as verbs ("made", "directed"); the others are nouns.
_VERB_CUE_RE = re.compile(
    r"^(?:made|make|makes|produc(?:e|es|ed|ing)|direct(?:s|ed|ing)?"
    r"|wr(?:ite|ites|ote|itten|iting)|star(?:s|red|ring)?|releas(?:e|es|ed|ing)"
    r"|compos(?:e|es|ed|ing)|edit(?:s|ed|ing)?|distribut(?:e|es|ed|ing)|shot|won|wins?"
    r"|receiv(?:e|es|ed|ing)|appear(?:s|ed|ing)?|play(?:s|ed|ing)?|act(?:s|ed|ing)?"
    r"|featur(?:e|es|ed|ing)|voiced?|earn(?:s|ed)?|gross(?:es|ed)?)\b"
)
# A question or request; chit-chat ("I love movies") never becomes a search.
_ASKING_RE = re.compile(
    r"^\W*(?:who|whom|whose|what|which|when|where|how|why|list|name|show|give|tell|find"
    r"|search|is|are|was|were|did|does|do|has|have|had|can|could|in|from"
    r"|i\s+(?:want|need|would\s+like)|i['’]d\s+like|looking\s+for)\b|\?\W*$"
)
# "Movies by Spike Jonze": a search without a question word.
_FILMS_BY_RE = re.compile(
    r"\b(?:movie|film)s?\s+(?:by|with|from|about|starring|featuring|directed|written"
    r"|produced|released|set|made|of|in|that|which|where)\b"
)
_YES_NO_STARTERS = frozenset(
    "is are was were did does do has have had can could".split()
)
# "Can you list ...", "Do you know the director of X?": requests, not yes/no.
_REQUEST_RE = re.compile(
    r"^\W*(?:can|could|would|will|do|does|did|have|has)\s+(?:you|u|anyone|someone|somebody)\b"
)
# "Is it true that X directed Y?": a yes/no question about the rest.
_CLAIM_RE = re.compile(
    r"^\W*(?:is\s+it\s+(?:true|correct|right|the\s+case)|(?:can|could)\s+you\s+(?:confirm|check|verify)"
    r"|tell\s+me|i\s+(?:wonder|want\s+to\s+know))\s+(?:that|if|whether)\b\W*",
    re.IGNORECASE,
)
# "Are there any comedies directed by X?": the first name is not one side of the relation.
_EXISTENTIAL_RE = re.compile(r"^\W*(?:is|are|was|were)\s+there\b")
# Negation words that leave out named films ("except Lost in Translation").
_EXCLUSION_RE = re.compile(r"except|excluding|other than|apart from|aside from|besides|without")
_FILM_WORD_RE = re.compile(r"\b(?:movie|film)s?\b")
# A mention that describes films rather than naming the relation's entity:
# "a film with X", "direct with X", "any Spielberg films", "a comedy".
_FILMS_WITH_RE = re.compile(r"\b(?:movie|film)s?\s+with\b|^\W*with\b")
_TRAILING_FILMS_RE = re.compile(r"\w\W+(?:movie|film)s?\W*$")
_SOME_RE = re.compile(r"^\W*(?:any|a|an|some)\s")
# Cues whose values are films: a cue before them asks about that film
# ("Who directed the sequel to Toy Story?").
P_FOLLOWS, P_FOLLOWED_BY = wdt("P155"), wdt("P156")
_FILM_VALUED = {P_FOLLOWS, P_FOLLOWED_BY}
# Cues for the film after / before the named one (see _sequel_direction);
# "followed" is "Which film followed X?", "followed by" its passive.
_NEXT_FILM_RE = re.compile(
    r"(?:a |the )?(?:sequels?|follow-?ups?)(?: (?:to|of))?|next (?:film|movie)|follows?|followed"
    r"|came after|comes after|preceded by"
)
_PREVIOUS_FILM_RE = re.compile(
    r"(?:a |the )?prequels?(?: (?:to|of))?|previous (?:film|movie)|followed by|preceded"
    r"|came before|comes before"
)
_SMALL_WORDS = frozenset("of the and in a an on at for to de la le vs".split())
_QUESTION_WORDS = frozenset("who whom whose what which when where how why".split())

# Filler words that also start or end titles ("There Will Be Blood", "It
# Follows", "Schindler's List"): kept around an otherwise unmatched mention so
# that fuzzy matching sees them.
_TITLE_LEADERS = frozenset("the a an there it her his one all some this that".split())
_TITLE_TRAILERS = frozenset("list her him it me you us them one".split())

# Type nouns right after "what"/"which" only frame the question ("What year
# was X released?", "Which company distributed X?"), unless they belong to a
# relation phrase ("Which company produced X?").
_WH_NOUN_RE = re.compile(
    r"\b(what|which)\s+(?:years?|dates?|days?|months?|persons?|people|man|men|woman|women"
    r"|compan(?:y|ies)(?!\s+(?:that\s+)?(?:produced|made)))\b"
)

# Longest title masked as one ("The Chronicles of Narnia: The Lion, the
# Witch and the Wardrobe" has 11 words).
MAX_TITLE_WORDS = 12

_QUOTE_RE = re.compile(r"[\"“”]([^\"“”]+)[\"“”]|(?<!\w)['‘]([^'‘’]+)['’](?!\w)")
_PLACEHOLDER_RE = re.compile(r"qzent\d+z")
_EDGE_PUNCT = " \t\n?!.,;:\"“”()[]"
_CONJUNCTION_RE = re.compile(r"\b(?:and|or|but)\b|&")
_AND_RE = re.compile(r"\band\b|&")
_OF_RE = re.compile(r"\bof\b|['’]s\b")

# "When ..." / "... born when?" asks for a date, "Where ..." for a place,
# "Who ..." / "Which company ..." for a person or company, "How much ..."
# for an amount.
_DATE_FOCUS_RE = re.compile(
    r"^\W*when\b|\bwhen\W*$|\b(?:what|which)\s+(?:year|date|day|month|decade)\b"
    r"|\bhow\s+long\s+ago\b"
)
_PLACE_FOCUS_RE = re.compile(
    r"^\W*where\b|\bwhere\W*$|\b(?:what|which)\s+(?:place|city|town|location|state)\b"
)
_PERSON_FOCUS_RE = re.compile(
    r"^\W*(?:who|(?:which|what)\s+(?:compan(?:y|ies)|studios?|distributors?|persons?|people"
    r"|man|men|woman|women))\b"
)
_AMOUNT_FOCUS_RE = re.compile(r"^\W*how\s+much\b")
_MANNER_FOCUS_RE = re.compile(r"^\W*how\b(?!\s+(?:many|much|old|long|tall|often))")

# One-way relations: when the entity lacks the property, the reverse
# direction answers another question ("the father of X" is not "X's children").
_NO_REVERSE = {wdt("P22"), wdt("P25"), wdt("P40")}

# A cue whose properties don't fit the question word: what to ask instead
# ("What year was X born in?" -> date of birth), or NO_SUCH_PROPERTY when the
# graph has nothing of that type ("Where was X released?").
_FOCUS_SWAPS = {
    ("date", P_BIRTH_PLACE): P_BIRTH_DATE,
    ("date", P_DEATH_PLACE): P_DEATH_DATE,
    ("place", P_BIRTH_DATE): P_BIRTH_PLACE,
    ("place", P_DEATH_DATE): P_DEATH_PLACE,
    ("place", P_DATE): NO_SUCH_PROPERTY,
    ("place", P_PRODUCER): P_ORIGIN,
    ("place", wdt("P272")): P_ORIGIN,
    ("person", P_DATE): wdt("P750"),  # "Who released Titanic?" -> distributor
    ("manner", P_DEATH_PLACE): wdt("P1196"),  # "How did X die?" -> manner of death
    ("manner", P_DEATH_DATE): wdt("P509"),  # ... and cause of death
    ("amount", P_DIRECTOR): P_BOX_OFFICE,  # "How much did X make?"
    ("amount", wdt("P272")): P_BOX_OFFICE,
    ("amount", P_PRODUCER): P_BOX_OFFICE,
}

# Property priority for inferring what a cue-less mention ("comedy films",
# "films by Wes Anderson") means as a constraint on films.
_LINK_PROPS = [
    wdt(n)
    for n in "P136 P495 P364 P57 P58 P161 P162 P86 P272 P750 P840 P915 P921 P166 P1411".split()
]
_GENRE_SYNONYMS = {
    "sci fi": "science fiction", "scifi": "science fiction", "rom com": "romantic comedy",
    "romcom": "romantic comedy", "doc": "documentary", "docs": "documentary",
}
# Everyday names of award classes ("Did Inception win an Oscar?"): awards
# such as "Academy Award for Best Sound" are instances of "Academy Awards".
_AWARD_PROPS = {wdt("P166"), wdt("P1411")}
_AWARD_ALIASES = {
    "oscar": "academy awards", "oscars": "academy awards", "academy award": "academy awards",
    "golden globe": "golden globe awards", "golden globes": "golden globe awards",
    "golden globe award": "golden globe awards",
    "bafta": "british academy film awards", "baftas": "british academy film awards",
    "bafta award": "british academy film awards", "bafta awards": "british academy film awards",
    "razzie": "golden raspberry awards", "razzies": "golden raspberry awards",
    "cesar": "cesar award", "cesars": "cesar award", "cesar awards": "cesar award",
    "goya": "goya awards", "goyas": "goya awards", "goya award": "goya awards",
    "saturn award": "saturn awards",
}

# Number spellings in titles: "Toy Story Two" -> "Toy Story 2", "Part 2" -> "Part II".
_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_ROMAN = {"2": "ii", "3": "iii", "4": "iv", "5": "v", "6": "vi", "7": "vii", "8": "viii", "9": "ix", "10": "x"}
_NUMBER_TABLES = [
    _NUMBER_WORDS,
    _ROMAN,
    {roman: digit for digit, roman in _ROMAN.items()},
    {word: _ROMAN[digit] for word, digit in _NUMBER_WORDS.items() if digit in _ROMAN},
]


def normalize_case(question: str) -> str:
    """Lowercase questions written in ALL CAPS or Title Case.

    Capitalisation is how titles are recognised, so "WHO IS THE DIRECTOR OF
    INCEPTION" would otherwise read "THE DIRECTOR" as a title. Lowercase
    questions are handled by the lowercase-title logic instead.
    """
    words = [w for w in re.findall(r"[^\W\d_]+", question) if len(w) > 1]
    if not words:
        return question
    if not any(c.islower() for c in question):
        return question.lower()
    # Title Case: every word but small ones ("of", "the") is capitalised --
    # unlike a normal question with names in it ("Did George Lucas direct ...").
    content = [w for w in words if w.lower() not in _SMALL_WORDS]
    if len(content) >= 4 and all(w[0].isupper() for w in content):
        return question.lower()
    return question


def _mask(
    question: str,
    index: EntityIndex,
    graph: Graph,
    lexicon: Lexicon,
    lowercase_titles: bool = False,
) -> tuple[str, dict[str, str]]:
    """Replace quoted strings and recognised titles by placeholders."""
    protected: dict[str, str] = {}

    def protect(text: str) -> str:
        token = f"qzent{len(protected)}z"
        protected[token] = text
        return token

    text = _QUOTE_RE.sub(lambda m: f" {protect(m.group(1) or m.group(2))} ", question)
    tokens = text.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        j = _title_end(tokens, i, index, graph, lexicon, lowercase_titles)
        if j is None:
            out.append(tokens[i])
            i += 1
            continue
        span = [t.strip(_EDGE_PUNCT) for t in tokens[i:j]]
        trailing = tokens[j - 1][len(tokens[j - 1].rstrip(_EDGE_PUNCT)) :]
        out.append(protect(" ".join(span)) + trailing)
        i = j
    return " ".join(out), protected


def _title_end(
    tokens: list[str],
    i: int,
    index: EntityIndex,
    graph: Graph,
    lexicon: Lexicon,
    lowercase_titles: bool,
) -> int | None:
    """End (exclusive) of a title starting at `tokens[i]` to protect, if any.

    Titles may start with a question word ("Where the Wild Things Are"),
    just not at the start of the question, and have up to MAX_TITLE_WORDS.
    """
    first = tokens[i].strip(_EDGE_PUNCT)
    if not first or _PLACEHOLDER_RE.fullmatch(first):
        return None
    if i == 0 and first.lower() in _QUESTION_WORDS:
        return None
    if first[:1].isupper() or first[:1].isdigit():
        for j in range(min(len(tokens), i + MAX_TITLE_WORDS), i + 1, -1):
            span = [t.strip(_EDGE_PUNCT) for t in tokens[i:j]]
            inner_ok = all(
                w[:1].isupper() or w[:1].isdigit() or w.lower() in _SMALL_WORDS
                for w in span
            )
            last_small = span[-1].lower() in _SMALL_WORDS
            if inner_ok and not last_small and index.has_exact(" ".join(span)):
                return j
        # One capitalised word on its own mid-sentence that would otherwise be
        # read as a filler or a relation cue ("Who directed Her?"). Not when a
        # capitalised neighbour suggests a longer (misspelled) title.
        if (
            i > 0
            and first[:1].isupper()
            and _standalone(tokens, i)
            and _needs_protection(first, lexicon)
            and _is_film_exactly(index, graph, first)
        ):
            return i + 1
    if lowercase_titles:
        for j in range(min(len(tokens), i + MAX_TITLE_WORDS), i, -1):
            span = [t.strip(_EDGE_PUNCT) for t in tokens[i:j]]
            if any(not w or _PLACEHOLDER_RE.fullmatch(w) for w in span):
                continue
            title = " ".join(span)
            if (
                _needs_protection(title, lexicon)
                and not lexicon.is_cue(title.lower())
                and _is_film_title(index, graph, title)
            ):
                return j
    return None


def _standalone(tokens: list[str], i: int) -> bool:
    """No capitalised/numeric neighbour that could continue a title."""
    nxt = tokens[i + 1].strip(_EDGE_PUNCT) if i + 1 < len(tokens) else ""
    prev = tokens[i - 1].strip(_EDGE_PUNCT) if i > 1 else ""  # tokens[0] starts the sentence
    return not (nxt[:1].isupper() or nxt[:1].isdigit() or prev[:1].isupper())


def _needs_protection(text: str, lexicon: Lexicon) -> bool:
    """Would cue/year matching or filler trimming break `text` apart?"""
    low = text.lower()
    return (
        any(w in FILLERS for w in low.split())
        or bool(lexicon.scan(low))
        or bool(re.fullmatch(r"\d{4}", low))  # "1917" would read as a year
    )


def _is_film_title(index: EntityIndex, graph: Graph, title: str) -> bool:
    return any(is_film(graph, c) for c in index.candidates(title))


def _is_film_exactly(index: EntityIndex, graph: Graph, word: str) -> bool:
    """A film labelled exactly `word` ("Her"), not just "The `word`"."""
    key = normalize(word)
    return any(
        is_film(graph, c) and any(normalize(label) == key for label in graph.objects(c, RDFS.label))
        for c in index.candidates(word)
    )


def _segments(text: str, lexicon: Lexicon) -> list[str]:
    """The text between recognised cues and modifiers."""
    segments, pos = [], 0
    for span in lexicon.scan(text):
        segments.append(text[pos : span.start])
        pos = span.end
    segments.append(text[pos:])
    return segments


def prefers_lowercase_titles(
    question: str, index: EntityIndex, graph: Graph, lexicon: Lexicon
) -> bool:
    """Does the question name a lowercase film title with a relation cue in
    it ("who directed the sound of music")? Then the lenient parse, which
    keeps that title whole, should be tried first. Only when the title is the
    whole mention, not part of one ("the actress emma stone")."""
    question = normalize_case(question)
    _, strict = _mask(question, index, graph, lexicon)
    masked, lenient = _mask(question, index, graph, lexicon, lowercase_titles=True)
    extra = {token: title for token, title in lenient.items() if title not in strict.values()}
    for segment in _segments(masked.lower(), lexicon):
        words = [w for w, _ in _token_pairs(segment) if w.lower() not in FILLERS]
        if len(words) == 1 and words[0] in extra:
            title = extra[words[0]]
            if len(title.split()) >= 2 and any(s.kind == "cue" for s in lexicon.scan(title.lower())):
                return True
    return False


def _token_pairs(segment: str) -> list[tuple[str, str]]:
    """(token without a possessive "'s", token as written) for each word."""
    pairs = []
    for raw in segment.split():
        tok = raw.strip(_EDGE_PUNCT)
        bare = tok[:-2] if tok.lower().endswith(("'s", "’s")) else tok
        if bare:
            pairs.append((bare, tok))
    return pairs


def _film_variant(span: str) -> list[str]:
    """"horror movie" -> "horror film": genres are labelled "<x> film"."""
    changed = re.sub(r"\b(movie)(s?)\b", r"film\2", span, flags=re.IGNORECASE)
    return [changed] if changed != span else []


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


def _number_variants(span: str) -> list[str]:
    words = span.split()
    variants = []
    for table in _NUMBER_TABLES:
        changed = [table.get(w.lower(), w) for w in words]
        if changed != words:
            variants.append(" ".join(changed))
    return variants


def _exact_mention(
    pairs: list[tuple[str, str]], index: EntityIndex, protected: dict[str, str]
) -> str | None:
    """Longest sub-span (only filler words trimmed off its edges) that exactly
    matches a graph label, with or without possessive "'s" ("what's eating
    gilbert grape", "Inception's director"). Never a span of filler words only
    ("movies"); filler-like titles such as "Her" are protected in `_mask`."""
    tokens = [protected.get(bare, bare) for bare, _ in pairs]  # masked titles back
    written = [protected.get(tok, tok) for _, tok in pairs]
    n = len(tokens)
    is_filler = [bare.lower() in FILLERS for bare, _ in pairs]
    prefix_ok = [all(is_filler[:i]) for i in range(n + 1)]
    suffix_ok = [all(is_filler[j:]) for j in range(n + 1)]
    for i in range(n):
        if not prefix_ok[i]:
            break
        for j in range(n, i, -1):
            if not suffix_ok[j] or all(is_filler[i:j]):
                continue
            for span in (" ".join(tokens[i:j]), " ".join(written[i:j])):
                if (
                    index.has_exact(span)
                    or any(
                        index.has_exact(v) for v in _singular_variants(span) + _film_variant(span)
                    )
                    or normalize(span) in _AWARD_ALIASES  # "golden globes"
                ):
                    return span
    return None


def _content_mention(pairs: list[tuple[str, str]], protected: dict[str, str]) -> str | None:
    """The non-filler stretch of the segment, for fuzzy matching (typos),
    keeping up to two title-like filler words at its edges ("there will be
    bloood", "schindlers list"). None if it is only filler words."""
    tokens = [protected.get(bare, bare) for bare, _ in pairs]
    written = [protected.get(tok, tok) for _, tok in pairs]
    n = len(tokens)
    content = [k for k, (bare, _) in enumerate(pairs) if bare.lower() not in FILLERS]
    if not content:
        return None
    start, end = content[0], content[-1] + 1
    while start > 0 and content[0] - start < 2 and tokens[start - 1].lower() in _TITLE_LEADERS:
        start -= 1
    while end < n and end - content[-1] - 1 < 2 and tokens[end].lower() in _TITLE_TRAILERS:
        end += 1
    # Keep "'s" inside a title, but not on its last word ("Inceptoin's").
    return " ".join(written[start : end - 1] + tokens[end - 1 : end])


def _segment_mentions(segment: str, index: EntityIndex, protected: dict[str, str]) -> list[str]:
    """All entity mentions in one segment, in order: an exact label if there
    is one, else the content words for fuzzy matching (`_content_mention`).

    Usually one. A segment that holds masked names next to other entities is
    split ("comedy films did <Woody Allen>", "<Christian Bale> and <Michael
    Caine>"), but only when every other part is itself an exact label or only
    filler words: "<The Godfather> part 2" stays whole for fuzzy matching.
    Two exact labels may also be split at a filler word ("which oscars did
    inception", "is inception a science fiction film").
    """
    pairs = _token_pairs(segment)
    whole = _exact_mention(pairs, index, protected)
    if whole is not None:  # one label covers it ("<The Lord of the Rings> the fellowship of the ring")
        return [whole]
    placeholders = [k for k, (bare, _) in enumerate(pairs) if bare in protected]
    parts = None
    if placeholders:
        parts = _split_at(pairs, placeholders)
    elif len(pairs) > 2:
        parts = _split_two(pairs, index, protected)
    if parts is not None:
        mentions = []
        for part in parts:
            if len(part) == 1 and part[0][0] in protected:
                mentions.append(protected[part[0][0]])
                continue
            if all(bare.lower() in FILLERS for bare, _ in part):
                continue
            exact = _exact_mention(part, index, protected)
            if exact is None:
                content = " ".join(bare for bare, _ in part if bare.lower() not in FILLERS)
                exact = content if content and index.has_exact(f"{content} film") else None
            if exact is None or _is_number(exact):  # "<Toy Story> three" is a sequel
                break
            mentions.append(exact)
        else:
            return mentions
    single = _content_mention(pairs, protected)
    return [single] if single else []


def _is_number(text: str) -> bool:
    word = text.lower()
    return word.isdigit() or word in _NUMBER_WORDS or word in _ROMAN.values()


def _split_at(pairs: list[tuple[str, str]], placeholders: list[int]) -> list[list[tuple[str, str]]]:
    parts, start = [], 0
    for k in placeholders:
        if pairs[start:k]:
            parts.append(pairs[start:k])
        parts.append([pairs[k]])
        start = k + 1
    if pairs[start:]:
        parts.append(pairs[start:])
    return parts


def _split_two(
    pairs: list[tuple[str, str]], index: EntityIndex, protected: dict[str, str]
) -> list[list[tuple[str, str]]] | None:
    """Split at a filler word into two exactly-matching mentions, if possible.
    The second may be a genre named without "film" ("is barbie a comedy")."""
    for k in range(1, len(pairs) - 1):
        if pairs[k][0].lower() not in FILLERS:
            continue
        left, right = pairs[:k], pairs[k + 1 :]
        content = " ".join(bare for bare, _ in right if bare.lower() not in FILLERS)
        if _exact_mention(left, index, protected) and (
            _exact_mention(right, index, protected) or index.has_exact(f"{content} film")
        ):
            return [left, right]
    return None


def _fits_forward(graph: Graph, entity: URIRef, hints: set[URIRef]) -> bool:
    return any(next(graph.objects(entity, prop), None) is not None for prop in hints)


def _award_alias(surface: str) -> str | None:
    """The award class an everyday name means ("an Oscar" -> "academy awards")."""
    return _AWARD_ALIASES.get(re.sub(r"^(?:the|a|an|any|some)\s+", "", normalize(surface)))


def _names_award(low: str, span: Span, index: EntityIndex) -> bool:
    """Is an "award" cue part of an award's name ("an Academy Award", "the
    Golden Globe Award for Best Actor") rather than the relation?"""
    word = low[span.start : span.end]
    if not re.fullmatch(r"awards?", word):
        return False
    before = low[: span.start].split()
    for n in (1, 2, 3):
        if len(before) < n or before[-n] in FILLERS:
            continue
        name = " ".join(before[-n:] + [word])
        if _award_alias(name) or index.has_exact(name) or index.has_exact(name + "s"):
            return True
    return False


def _link(
    surface: str, index: EntityIndex, graph: Graph, hints: set[URIRef]
) -> URIRef | None:
    """Link a mention (trying singular and number-spelling variants) to an entity.

    If nothing matches, stray words at the edges of the mention are dropped
    (at most half of the words, keeping most of the text), but only for an
    entity that has the asked-for property itself: a shorter mention must not
    turn "who wrote X's Y" into a question about X.
    """
    alias = _award_alias(surface) if hints & _AWARD_PROPS else None
    if alias and index.has_exact(alias):  # "win an Oscar": the class "Academy Awards"
        return link_entity(alias, index, graph, hints)
    variants = (
        [surface] + _singular_variants(surface) + _number_variants(surface) + _film_variant(surface)
    )
    for attempt in variants:
        if index.has_exact(attempt):
            return link_entity(attempt, index, graph, hints)
    for attempt in [surface] + _number_variants(surface):
        entity = link_entity(attempt, index, graph, hints)
        if entity is not None:
            return entity
    words = surface.split()
    shorter_variants = []
    if len(words) > 1 and words[0].lower() in _TITLE_LEADERS:
        shorter_variants.append(words[1:])  # a leading "this" that isn't part of the title
    for drop in range(1, min(2, len(words) // 2) + 1):
        shorter_variants += [words[:-drop], words[drop:]]
    letters = len(surface.replace(" ", ""))
    for shorter in shorter_variants:
        text = " ".join(shorter)
        if len(text.replace(" ", "")) < 0.6 * letters:
            continue
        entity = link_entity(text, index, graph, hints)
        if entity is not None and _fits_forward(graph, entity, hints):
            return entity
    return None


@dataclass
class _Group:
    cues: list[tuple[URIRef, ...]]
    mention: str
    other: str | None
    negated: bool
    together: bool = False  # several relations to the same entity ("written and directed by")
    # For a sequel/prequel cue next to the entity: (property from the entity,
    # the same relation stored the other way round), set by word order.
    sequel: tuple[URIRef, URIRef] | None = None


def _sequel_direction(cue_text: str, entity_after: bool) -> tuple[URIRef, URIRef] | None:
    """Sequel and prequel cues are read by word order, not by which way the
    graph happens to store a film's neighbours: "the sequel to X" and "Which
    film follows X?" ask for X's P156 (followed by); "What is X a sequel to?"
    and "X follows which film?" for X's P155 (follows)."""
    after, before = (P_FOLLOWED_BY, P_FOLLOWS), (P_FOLLOWS, P_FOLLOWED_BY)
    if _NEXT_FILM_RE.fullmatch(cue_text):
        return after if entity_after else before
    if _PREVIOUS_FILM_RE.fullmatch(cue_text):
        return before if entity_after else after
    return None


def _is_pronoun(segment: str, cue_text: str) -> bool:
    """Does the segment refer back to the name before it? "by him", "that he
    also wrote", or "him"/"her" right after "written by" (not the film "Her"
    in "Did Joaquin Phoenix star in her?")."""
    if _PRONOUN_RE.search(segment):
        return True
    return segment.strip(_EDGE_PUNCT) in ("him", "her") and cue_text.endswith(" by")


def _describes_films(
    segment: str, mentions: list[str], index: EntityIndex, graph: Graph
) -> bool:
    """Do the segment's mentions describe films ("a film with X", "with X",
    "any Spielberg films", "a comedy") rather than name a relation's entity?"""
    if _FILMS_WITH_RE.search(segment):
        return True
    if len(mentions) != 1 or _is_film_title(index, graph, mentions[0]):
        return False
    return bool(_TRAILING_FILMS_RE.search(segment) or _SOME_RE.match(segment))


def _build_groups(
    items: list[tuple],
    index: EntityIndex,
    graph: Graph,
    protected: dict[str, str],
    yes_no: bool,
    focus: str | None,
) -> tuple[list[_Group], list[tuple[str, str | None]]] | None:
    """Pair relation cues with mentions. Returns (groups, cue-less mentions
    with the negation word before them), or None for a question that needs
    two steps ("Which actors starred in films directed by X?").

    Cues in a row form one group: a chain when "of" links them ("nationality
    of the screenwriter of X") or the second names a film ("directed the
    sequel to X"), several relations to one entity when "and" does ("written
    and directed by X"). A film word between them ("star in a film directed
    by X") or a name before the first ("did X direct starring Y") makes the
    second its own relation. Otherwise the second only rephrases the first
    ("Which country produced X?"); a noun is more specific than a verb
    ("What did X make at the box office?").
    """
    # ("S", mention, joined, describes) | ("C", props, text before it, cue text)
    # | ("N", word) | ("W",): "W" (and `describes`) mark mentions that describe
    # films ("a film with X", "any Tom Hanks film"); `joined`: "and" joins the
    # mention to the one before ("star X and Y").
    tokens: list[tuple] = []
    between = ""
    previous = None  # the latest mention, for "him"/"her"
    cue_text = ""  # the latest cue
    for item in items:
        if item[0] == "S":
            mentions = _segment_mentions(item[1], index, protected)
            word = item[1].strip(_EDGE_PUNCT)
            if (
                not mentions
                and yes_no
                and tokens
                and tokens[-1][0] == "C"
                and not cue_text.endswith(" by")  # "directed by her" is a pronoun
                and word in FILLERS
                and _is_film_exactly(index, graph, word)
            ):
                mentions = [word]  # "Did Joaquin Phoenix star in her?": the film
            if mentions:
                describes = _describes_films(item[1], mentions, index, graph)
                if describes:
                    tokens.append(("W",))
                joined = len(mentions) > 1 and bool(_AND_RE.search(item[1]))
                tokens.extend(
                    ("S", m, joined and k > 0, describes) for k, m in enumerate(mentions)
                )
                previous = mentions[-1]
                between = ""
            elif previous and _is_pronoun(item[1], cue_text):
                tokens.append(("S", previous, False, False))
                between = ""
            else:
                between += " " + item[1]
        elif item[0] == "C":
            cue_text = item[2]
            if tokens and tokens[-1][0] == "C" and tokens[-1][1] == item[1]:
                between = ""
                continue  # "wrote the screenplay": one relation, two cue words
            tokens.append(("C", item[1], between, item[2]))
            between = ""
        else:
            tokens.append(item)
            between = ""

    groups: list[_Group] = []
    # (mention, negation word, joined, describes films)
    pending: list[tuple[str, str | None, bool, bool]] = []
    neg: str | None = None

    def pop_pending() -> list[tuple[str, str | None]]:
        """The latest cue-less mention, with those "and" joins to it."""
        popped = []
        while pending:
            mention, mention_neg, joined, _ = pending.pop()
            popped.append((mention, mention_neg))
            if not joined:
                break
        return popped

    i = 0
    while i < len(tokens):
        kind = tokens[i][0]
        if kind == "N":
            neg = tokens[i][1]
            i += 1
            continue
        if kind == "W":
            i += 1
            continue
        if kind == "S":
            _, mention, joined, describes = tokens[i]
            if joined and neg is None and pending:
                neg = pending[-1][1]  # "except Boyhood and Bernie": both left out
            pending.append((mention, neg, joined, describes))
            neg = None
            i += 1
            continue
        _, props, before, text = tokens[i]
        cues = [props]
        last_text = text  # the cue next to the entity
        joined_to_previous = bool(_CONJUNCTION_RE.search(before))
        together = chain = second = False
        j = i + 1
        while j < len(tokens) and tokens[j][0] == "C":
            _, next_props, link, next_text = tokens[j]
            if _CONJUNCTION_RE.search(link):
                together = True
                cues.append(next_props)
                last_text = next_text
            elif _OF_RE.search(link) or set(next_props) <= _FILM_VALUED:
                chain = True
                cues.append(next_props)
                last_text = next_text
            elif _FILM_WORD_RE.search(link) or (
                pending and j + 1 < len(tokens) and tokens[j + 1][0] == "S"
            ):
                second = True
                break
            elif (
                len(cues) == 1
                and focus != "person"
                and _VERB_CUE_RE.match(text)
                and not _VERB_CUE_RE.match(next_text)
            ):
                cues[0], text, last_text = next_props, next_text, next_text
            j += 1
        if together and chain:
            cues = cues[:1]
            together = False
        if j < len(tokens) and tokens[j][0] == "W" and not pending:
            j += 1  # "made with Pixar": "with" only introduces the entity
        mentions: list[tuple[str, str | None]] = []  # several when "and" joins them
        entity_after = False  # the entity is named after the cue ("the sequel to X")
        other = None
        subject_first = bool(pending) and (
            second
            or (j < len(tokens) and tokens[j][0] == "W")
            or (
                not yes_no
                and j + 1 < len(tokens)
                and tokens[j][0] == "S"
                and tokens[j + 1][0] == "C"
            )
        )
        if subject_first:
            # "Which films did X direct and Y write?", "did X direct starring
            # Y", "did X direct a film with Y": the verb takes the name before
            # it; the next name belongs to the next verb or describes films.
            mentions = pop_pending()
        elif second:
            return None  # "Which actors starred in films directed by X?"
        elif j < len(tokens) and tokens[j][0] == "S":
            mentions = [(tokens[j][1], None)]
            entity_after = True
            j += 1
            while j < len(tokens) and tokens[j][0] == "S" and tokens[j][2]:
                mentions.append((tokens[j][1], None))  # "star both X and Y"
                j += 1
            if yes_no and pending and not pending[-1][3]:
                # The other side of a yes/no question, unless it only
                # describes films ("Was any Tom Hanks film directed by X?").
                other = pending.pop()[0]
        elif pending:
            mentions = pop_pending()
        elif groups and (neg or joined_to_previous):
            # "direct but not write", "direct and write": the same entity.
            mentions = [(groups[-1].mention, None)]
        sequel = _sequel_direction(last_text, entity_after)
        for mention, mention_neg in mentions:
            groups.append(
                _Group(list(cues), mention, other, bool(neg or mention_neg), together, sequel)
            )
        if not mentions and groups and cues == [(wdt("P1411"),)] and groups[-1].cues[0] == (wdt("P166"),):
            # "Which awards was X nominated for?": nominations, not wins.
            groups[-1].cues[0] = cues[0]
        neg = None
        i = j
    if neg:  # a final "not": "Which Wes Anderson films was Bill Murray not in?"
        if pending:
            mention, _, joined, describes = pending[-1]
            pending[-1] = (mention, neg, joined, describes)
        elif groups:
            groups[-1].negated = True
    return groups, [(mention, mention_neg) for mention, mention_neg, _, _ in pending]


def _focus(question: str) -> str | None:
    """"date" (when), "place" (where), "person" (who), "amount" (how much),
    "manner" (how) or None."""
    if _DATE_FOCUS_RE.search(question):
        return "date"
    if _PLACE_FOCUS_RE.search(question):
        return "place"
    if _PERSON_FOCUS_RE.search(question):
        return "person"
    if _AMOUNT_FOCUS_RE.search(question):
        return "amount"
    if _MANNER_FOCUS_RE.search(question):
        return "manner"
    return None


def _focus_cues(
    cues: list[tuple[URIRef, ...]], focus: str | None
) -> list[tuple[URIRef, ...]]:
    """Make the answer relation fit the question word.

    The answer relation is the outermost cue (`cues[0]`): in "when was X
    born", "born" may mean the birthplace or the date of birth. A when
    question never gets a non-date answer; where/who questions get a
    better-fitting property when there is one (_FOCUS_SWAPS).
    """
    if focus is None or not cues:
        return cues
    if focus in ("date", "place"):
        keep = DATE_PROPS if focus == "date" else PLACE_PROPS
        fitting = tuple(p for p in cues[0] if p in keep)
        if fitting:
            return [fitting] + cues[1:]
    swapped = tuple(
        dict.fromkeys(_FOCUS_SWAPS[(focus, p)] for p in cues[0] if (focus, p) in _FOCUS_SWAPS)
    )
    if swapped:
        return [swapped] + cues[1:]
    if focus == "date":
        return [(NO_SUCH_PROPERTY,)] + cues[1:]
    return cues


def _resolve_hops(
    graph: Graph,
    entity: URIRef,
    cues: list[tuple[URIRef, ...]],
    sequel: tuple[URIRef, URIRef] | None = None,
):
    """Pick a concrete property and direction per cue by looking at the graph.

    The entity's own relation is read backwards when the entity only occurs
    as its object ("films directed by X"). A sequel/prequel relation instead
    has its direction from word order (`sequel`, see _sequel_direction); the
    graph only decides which of the two ways the link is stored.
    """
    frontier = {entity}
    hops: list[Hop] = []
    for pos, alternatives in enumerate(reversed(cues)):
        chosen = None
        if pos == 0 and sequel is not None:
            forward, stored_back = sequel
            following = set(graph.objects(entity, forward))
            preceding = set(graph.subjects(stored_back, entity))
            if following:
                chosen, frontier = Hop(forward), following
            elif preceding:
                chosen, frontier = Hop(stored_back, inverse=True), preceding
            else:
                hops.append(Hop(forward))
                break
            hops.append(chosen)
            continue
        if alternatives in UNION_CUES:  # "parents": father and mother together
            present = [
                p for p in alternatives
                if any(next(graph.objects(node, p), None) is not None for node in frontier)
            ]
            if present:
                chosen = Hop(present[0], also=tuple(present[1:]))
                frontier = {o for node in frontier for p in present for o in graph.objects(node, p)}
        for prop in (alternatives if chosen is None else ()):
            nxt = {o for node in frontier for o in graph.objects(node, prop)}
            if nxt:
                chosen, frontier = Hop(prop), nxt
                break
        if chosen is None and pos == 0:
            for prop in alternatives:
                if prop in _NO_REVERSE:
                    continue
                subjects = set(graph.subjects(prop, entity))
                if subjects:
                    chosen, frontier = Hop(prop, inverse=True), subjects
                    break
        if chosen is None:
            hops.append(Hop(alternatives[0]))
            break
        hops.append(chosen)
    return hops


def _peers(
    graph: Graph,
    index: EntityIndex,
    entity: URIRef,
    prop: URIRef | None,
    entity_is_object: bool = False,
) -> tuple[URIRef, ...]:
    """Other entities with exactly the same label and type that also use `prop`.

    The course's SPARQL selects entities by label (`?m rdfs:label "Dune"`),
    so a question about a remade film covers every version of it. All films
    count as one type ("Frozen" the film and "Frozen" the animated film).
    Without `prop`, any same-label entity of the same type.
    """
    labels = {str(label) for label in graph.objects(entity, RDFS.label)}
    kinds = set(graph.objects(entity, INSTANCE_OF))
    entity_is_film = is_film(graph, entity)
    peers: list[URIRef] = []
    for label in labels:
        for candidate in index.candidates(label):
            if candidate == entity or candidate in peers:
                continue
            if labels.isdisjoint(str(lab) for lab in graph.objects(candidate, RDFS.label)):
                continue
            candidate_kinds = set(graph.objects(candidate, INSTANCE_OF))
            same_kind = (
                (entity_is_film and is_film(graph, candidate))
                or not kinds.isdisjoint(candidate_kinds)
                or not (kinds or candidate_kinds)
            )
            if not same_kind:
                continue
            if prop is None:
                uses_prop = True
            elif entity_is_object:
                uses_prop = next(graph.subjects(prop, candidate), None) is not None
            else:
                uses_prop = next(graph.objects(candidate, prop), None) is not None
            if uses_prop:
                peers.append(candidate)
    return tuple(peers)


def _year_ok(graph: Graph, entity: URIRef, years: list[tuple[str, object]]) -> bool:
    """Does some release date of `entity` pass every (operator, year) filter?"""
    checks = {
        "=": lambda y, v: y == v, ">": lambda y, v: y > v, ">=": lambda y, v: y >= v,
        "<": lambda y, v: y < v, "<=": lambda y, v: y <= v, "in": lambda y, v: y in v,
    }
    for date in graph.objects(entity, P_DATE):
        match = re.match(r"-?\d{4}", str(date))
        if match and all(checks[op](int(match.group()), year) for op, year in years):
            return True
    return False


def _link_generic(
    surface: str, index: EntityIndex, graph: Graph, by: bool = False
) -> tuple[URIRef, URIRef] | None:
    """Link a cue-less mention ("comedies", "Woody Allen films") to
    (entity, film property): the candidate that the most films point at,
    trying singular and "<x> film" variants ("comedy film" beats the much
    rarer genre "comedy") and finally fuzzy matches (misspelled names).
    `by`: the mention follows "by" ("films by X")."""
    key = normalize(surface)
    for short, full in _GENRE_SYNONYMS.items():
        key = re.sub(rf"\b{short}\b", full, key)
    attempts = [key] + _singular_variants(key)
    attempts += [re.sub(r"\bmovie\b", "film", a) for a in attempts if re.search(r"\bmovie\b", a)]
    attempts += [f"{a} film" for a in list(attempts)]
    candidates = [entity for attempt in attempts for entity in index.candidates(attempt)]
    if not candidates and len(key.split()) >= 2:  # a misspelled name, not a stray word
        candidates = index.fuzzy_candidates(surface)
    best = None
    for entity in candidates:
        found = _infer_constraint_prop(graph, entity, by)
        if found and (best is None or found[1] > best[2]):
            best = (entity, *found)
    return (best[0], best[1]) if best else None


def _infer_constraint_prop(
    graph: Graph, entity: URIRef, by: bool = False
) -> tuple[URIRef, int] | None:
    """For a cue-less mention: which property links the most films to it,
    and how many. "X films" means films directed by X whenever X directed
    at least half as many films as the top property (Woody Allen wrote a few
    more than he directed), "films by X" whenever X directed any; ties keep
    _LINK_PROPS order."""
    counts = {
        prop: sum(1 for s in graph.subjects(prop, entity) if is_film(graph, s))
        for prop in _LINK_PROPS
    }
    best = max(_LINK_PROPS, key=lambda prop: counts[prop])  # first of equal counts
    if counts[best] == 0:
        return None
    if counts[P_DIRECTOR] and (by or counts[P_DIRECTOR] * 2 >= counts[best]):
        best = P_DIRECTOR
    return best, counts[best]


def _named_film(surface: str, index: EntityIndex, graph: Graph) -> URIRef | None:
    """The film that `surface` names (typos allowed), if it names one."""
    entity = link_entity(surface, index, graph)
    return entity if entity is not None and is_film(graph, entity) else None


def _is_value_class(graph: Graph, entity: URIRef, prop: URIRef) -> bool:
    """Are values of `prop` instances of `entity` (awards of the class
    "Academy Awards")? Checks at most 5000 instances."""
    for k, instance in enumerate(graph.subjects(INSTANCE_OF, entity)):
        if k >= 5000:
            break
        if next(graph.subjects(prop, instance), None) is not None:
            return True
    return False


def _value_class(graph: Graph, index: EntityIndex, surface: str, prop: URIRef) -> URIRef | None:
    """The class that `surface` names if values of `prop` are instances of
    it ("Academy Awards" for "Which Oscars did X win?"), else None."""
    entity = _link(surface, index, graph, {prop})
    return entity if entity is not None and _is_value_class(graph, entity, prop) else None


def _only_fillers(items: list[tuple]) -> bool:
    return all(item[0] == "S" and _is_filler_only(item[1]) for item in items)


def _year_set(pairs: list[tuple[str, object]]) -> set[int] | None:
    """The years a closed filter allows ("in 2010", "in the 1990s",
    "between 2000 and 2005"); None for an open one ("after 2010")."""
    if len(pairs) == 1 and pairs[0][0] == "=":
        return {pairs[0][1]}
    if len(pairs) == 1 and pairs[0][0] == "in":
        return set(pairs[0][1])
    if len(pairs) == 2 and pairs[0][0] == ">=" and pairs[1][0] in ("<", "<="):
        start, end = pairs[0][1], pairs[1][1] + (1 if pairs[1][0] == "<=" else 0)
        if 0 < end - start <= 200:
            return set(range(start, end))
    return None


def _own_date(graph: Graph, intent: Intent | None) -> bool:
    """A lookup of a named entity's own date, which the graph has ("When was
    the 2021 film Dune released?", "Was Inception released in 2010?")."""
    if not isinstance(intent, Lookup) or len(intent.hops) != 1:
        return False
    hop = intent.hops[0]
    return (
        not hop.inverse
        and hop.prop in DATE_PROPS
        and any(
            next(graph.objects(e, hop.prop), None) is not None
            for e in (intent.entity, *intent.peers)
        )
    )


def _is_filler_only(text: str) -> bool:
    return all(bare.lower() in FILLERS for bare, _ in _token_pairs(text))


def parse_question(
    question: str,
    graph: Graph,
    index: EntityIndex,
    lexicon: Lexicon,
    lowercase_titles: bool = False,
) -> Intent | None:
    """Parse `question` into an intent, or None if it can't be understood.

    `lowercase_titles=True` is the lenient parse: lowercase film titles
    containing cue/filler words are protected too.

    With a year filter or a date sort, "released" / "came out" usually only
    introduce that filter ("films by X that came out after 2010") and are
    dropped. When the date is a named film's own ("Was Inception released in
    2010?", "When was the 2021 film Dune released?"), the parse that keeps
    them wins.
    """
    intent, dropped = _parse(question, graph, index, lexicon, lowercase_titles, False)
    if dropped:
        kept, _ = _parse(question, graph, index, lexicon, lowercase_titles, True)
        if kept is not None and (intent is None or _own_date(graph, kept)):
            return kept
    return intent


def _parse(
    question: str,
    graph: Graph,
    index: EntityIndex,
    lexicon: Lexicon,
    lowercase_titles: bool,
    keep_date_cues: bool,
) -> tuple[Intent | None, bool]:
    """(intent or None, whether a date cue was dropped as a filter's verb)."""
    text = normalize_case(question)
    claim = _CLAIM_RE.match(text)  # "Is it true that ...": yes/no about the rest
    if claim:
        text = text[claim.end() :]
    masked, protected = _mask(text, index, graph, lexicon, lowercase_titles)
    low = masked.lower()
    focus = _focus(low)
    low = _WH_NOUN_RE.sub(r"\1", low)
    spans = lexicon.scan(low)
    date_modifier = not keep_date_cues and any(
        s.kind == "year" or (s.kind == "sort" and s.payload[0] == P_DATE) for s in spans
    )

    items: list[tuple] = []
    dropped = False
    count = False
    sort = None
    limit = None
    top_n = False
    years: list[tuple[str, object]] = []
    not_years: list[list[tuple[str, object]]] = []
    last_neg = None  # index in `items` of the latest "not"
    last_year = None  # (len(items) after the latest year filter, whether it was negated)
    pos = 0
    for span in spans:
        if span.kind == "cue" and _names_award(low, span, index):
            continue  # part of a mention: "an Academy Award"
        items.append(("S", low[pos : span.start]))
        pos = span.end
        if span.kind == "cue":
            if date_modifier and set(span.payload) <= DATE_PROPS:
                dropped = True
            else:
                items.append(("C", span.payload, low[span.start : span.end]))
        elif span.kind == "neg":
            last_neg = len(items)
            items.append(("N", low[span.start : span.end]))
        elif span.kind == "count":
            count = True
        elif span.kind == "sort":
            sort = span.payload
            limit = number_in(low[span.start : span.end]) or limit  # "first three films"
        elif span.kind == "limit":
            limit = span.payload
            top_n = top_n or low[span.start : span.end].startswith("top")
        elif span.kind == "year":
            group = list(span.payload)
            if last_neg is not None and _only_fillers(items[last_neg + 1 :]):
                # "not released in the 2000s": the "not" belongs to the years.
                del items[last_neg]
                last_neg = None
                negated = True
            elif last_year is not None and _only_fillers(items[last_year[0] :]):
                # "not in the 2000s or in 2014": both negated.
                negated = last_year[1]
                joined = " ".join(item[1] for item in items[last_year[0] :])
                either = re.search(r"\bor\b", joined)
                before, now = _year_set(years[last_year[2] :]), _year_set(group)
                if not negated and before is not None and now is not None and (
                    either or not before & now
                ):
                    # "in the 1980s or 1990s", "in the 1980s and 1990s": any of them.
                    del years[last_year[2] :]
                    group = [("in", tuple(sorted(before | now)))]
                elif not negated and either:
                    return None, dropped  # "before 1990 or after 2010"
            else:
                negated = False
            start = len(years)
            if negated:
                not_years.append(group)
            else:
                years.extend(group)
            last_year = (len(items), negated, start)  # (where it ended, negated, its years)
    items.append(("S", low[pos:]))
    if top_n and sort is None:
        sort = (DDIS_RATING, "DESC")  # "the top 3 films with music by X"

    first_word = low.split()[0] if low.split() else ""
    yes_no = bool(claim) or (first_word in _YES_NO_STARTERS and not _REQUEST_RE.match(low))
    # "Are there any comedies directed by X?" is yes/no, but "comedies" is no
    # side of the relation.
    pairing = yes_no and not _EXISTENTIAL_RE.match(low)
    built = _build_groups(items, index, graph, protected, pairing, focus)
    if built is None:
        return None, dropped
    groups, loose = built
    if not groups and not loose and any(item[0] == "C" for item in items):
        return None, dropped  # a relation without its entity: "Who are the actors in 1917?"
    if pairing and not groups and len(loose) == 2:
        return _ask_without_cue(graph, index, loose[0][0], loose[1][0]), dropped
    modifiers = bool(count or sort or limit or years or not_years)
    films_word = bool(_FILM_WORD_RE.search(low))
    if not groups and not (
        modifiers or (films_word and (_ASKING_RE.search(low) or _FILMS_BY_RE.search(low)))
    ):
        # No relation, no modifier, no question about films: "Hello",
        # "Inception", "I love movies".
        return None, dropped

    resolved: list[tuple[URIRef, list[Hop], bool]] = []
    typed: set[URIRef] = set()  # award classes: films won an instance of them
    for group in groups:
        # "Was X born in 1970?": a year makes "born" the date of birth.
        group_focus = focus
        if focus is None and years and any(p in DATE_PROPS for p in group.cues[0]):
            group_focus = "date"
        cues = _focus_cues(group.cues, group_focus)
        hints = set(cues[-1]) | set(group.cues[-1])
        entity = _link(group.mention, index, graph, hints)
        if entity is None:
            return None, dropped
        if group.other:  # yes/no about two entities: "Did X direct Y?"
            other = _link(group.other, index, graph, hints)
            if (
                other is None
                or (len(cues) > 1 and not group.together)
                or len(groups) > 1
                or loose
            ):
                return None, dropped  # never answer only part of the question
            if group.sequel is not None and len(cues) == 1:
                return _ask_ordered(graph, index, entity, other, group.sequel), dropped
            relations = cues if group.together else cues[:1]
            asks = [_ask(graph, index, entity, other, cue) for cue in relations]
            asks[0].also = tuple(asks[1:])  # "Did X write and direct Y?": both
            return asks[0], dropped
        if group.together:  # each relation separately, to the same entity
            for cue in cues:
                resolved.append((entity, _resolve_hops(graph, entity, [cue]), group.negated))
            continue
        award = next((p for p in cues[-1] if p in _AWARD_PROPS), None)
        if award is not None and _is_value_class(graph, entity, award):
            # "Which films won an Oscar?": the award class, whose instances
            # are the films' awards.
            typed.add(entity)
            resolved.append((entity, [Hop(award, inverse=True)], group.negated))
            continue
        hops = _resolve_hops(graph, entity, cues, group.sequel)
        if cues != group.cues and hops[-1].prop == NO_SUCH_PROPERTY:
            # The question word only fits the answer of a search, not the
            # entity's own relation: "When did X direct his first film?"
            original = _resolve_hops(graph, entity, group.cues)
            if original[0].inverse:
                hops = original
        resolved.append((entity, hops, group.negated))

    if yes_no and not groups and len(loose) == 1 and years and not (count or sort or not_years):
        film = _named_film(loose[0][0], index, graph)
        if film is not None:  # "Is Inception from 2010?"
            peers = _peers(graph, index, film, P_DATE)
            lookup = Lookup(film, [Hop(P_DATE)], peers=peers, value_years=list(years), exists=True)
            return lookup, dropped

    plain = normalize(text)
    constraints: list[Constraint] = []
    exclude: list[URIRef] = []
    value_type = None
    # One relation of a named entity: a cue-less mention may name the kind
    # of its values ("Which Oscars did Inception win?").
    single = resolved[0] if len(resolved) == 1 else None
    typed_prop = single[1][0].prop if single and len(single[1]) == 1 and not single[1][0].inverse else None
    for surface, neg_word in loose:
        if typed_prop is not None and value_type is None and neg_word is None:
            value_type = _value_class(graph, index, surface, typed_prop)
            if value_type is not None:
                continue
        if neg_word and _EXCLUSION_RE.fullmatch(neg_word):
            # "except Lost in Translation", "except Boyhood and Bernie"
            films = [_named_film(surface, index, graph)]
            parts = [part for part in re.split(r"\s*(?:,|\band\b|\bor\b|&)\s*", surface) if part]
            if films[0] is None and len(parts) > 1:
                films = [_named_film(part, index, graph) for part in parts]
            if all(film is not None for film in films):
                for film in films:
                    exclude += [film, *_peers(graph, index, film, None)]
                continue
        by = re.search(rf"\bby (?:the )?{re.escape(normalize(surface))}\b", plain) is not None
        found = _link_generic(surface, index, graph, by)
        if found is None:
            if (
                resolved
                and not yes_no
                and neg_word is None
                and len(surface.split()) == 1
                and not index.has_exact(surface)
            ):
                continue  # a stray word next to an understood question ("official")
            return None, dropped
        constraints.append(Constraint(found[1], found[0], neg_word is not None))

    forward_lookup = (
        len(resolved) >= 1
        and all(e == resolved[0][0] and not n for e, _, n in resolved)
        # One inverse hop is a search ("films directed by X"); a chain may
        # start with one ("the director of the sequel to X").
        and not any(len(hops) == 1 and hops[0].inverse for _, hops, _ in resolved)
        and not constraints
        and not exclude
        and not sort
        and not not_years
    )
    if forward_lookup:
        entity, hops, _ = resolved[0]  # "written and directed": the first relation
        versions = (
            entity,
            *_peers(graph, index, entity, hops[0].prop, entity_is_object=hops[0].inverse),
        )
        if years:  # "Who directed the 2021 film Dune?": that version only
            versions = tuple(v for v in versions if _year_ok(graph, v, years)) or versions
        lookup = Lookup(  # hops are entity-first
            versions[0], hops, count=count, peers=versions[1:], value_type=value_type
        )
        if yes_no and not count:  # "Does X have a sequel?", "Was X released in 2010?"
            lookup.exists = True
            if years and hops[-1].prop in DATE_PROPS:
                lookup.value_years = list(years)
        return lookup, dropped

    if value_type is not None:
        return None, dropped  # the kind of values only fits a lookup
    for entity, hops, negated in resolved:
        if len(hops) != 1 or not hops[0].inverse:
            return None, dropped  # chained / subject-side relations only make sense alone
        peers = _peers(graph, index, entity, hops[0].prop, entity_is_object=True)
        constraints.append(Constraint(hops[0].prop, entity, negated, peers, entity in typed))
    film_only = (
        bool(sort or years or not_years or exclude)
        or any(c.prop in FILM_PROPS for c in constraints)
        or films_word
    ) and not (constraints and all(c.prop in _FILM_VALUED for c in constraints))
    # (A sequel of a film needs no type check: it may be an animated film.)
    if not constraints and not (modifiers and film_only):
        return None, dropped  # nothing to search: "How many are there?"
    if focus == "person" and film_only:
        return None, dropped  # a who-question answered by films: "Who starred with X?"
    if yes_no and sort:
        return None, dropped  # "Is X the best film by Y?"
    if sort and limit is None:
        limit = 1
    # "When was the first film by X released?" asks for the date, not the title.
    answer_key = focus == "date" and sort is not None and sort[0] in DATE_PROPS
    search = Search(
        constraints, film_only, count, sort, limit, years, answer_key, not_years,
        exclude=tuple(exclude), exists=yes_no and not count,
    )
    return search, dropped


def _ask(
    graph: Graph, index: EntityIndex, a: URIRef, b: URIRef, alternatives: tuple[URIRef, ...]
) -> Ask:
    """Yes/no: test both orientations, every version of a remade film
    included; default to (a prop b) if none holds."""
    a_all = (a, *_peers(graph, index, a, None))
    b_all = (b, *_peers(graph, index, b, None))
    orientations = ((a, b, a_all, b_all), (b, a, b_all, a_all))
    for prop in alternatives:
        for x, y, x_all, y_all in orientations:
            if any((s, prop, o) in graph for s in x_all for o in y_all):
                return Ask(x, prop, y, x_all[1:], y_all[1:])
    # "Did Inception win an Oscar?": a value that is an instance of `b`.
    for prop in alternatives:
        for x, y, x_all, y_all in orientations:
            if any(
                (value, INSTANCE_OF, o) in graph
                for s in x_all
                for value in graph.objects(s, prop)
                for o in y_all
            ):
                return Ask(x, prop, y, x_all[1:], y_all[1:], typed=True)
    return Ask(a, alternatives[0], b, a_all[1:], b_all[1:])


def _ask_ordered(
    graph: Graph,
    index: EntityIndex,
    entity: URIRef,
    other: URIRef,
    sequel: tuple[URIRef, URIRef],
) -> Ask:
    """Yes/no about a sequel or prequel, in the direction the words give
    ("Is Toy Story 2 the sequel to Toy Story?": Toy Story P156 Toy Story 2,
    or Toy Story 2 P155 Toy Story as the graph may store it)."""
    forward, stored_back = sequel
    e_all = (entity, *_peers(graph, index, entity, None))
    o_all = (other, *_peers(graph, index, other, None))
    if not any((e, forward, o) in graph for e in e_all for o in o_all) and any(
        (o, stored_back, e) in graph for e in e_all for o in o_all
    ):
        return Ask(other, stored_back, entity, o_all[1:], e_all[1:])
    return Ask(entity, forward, other, e_all[1:], o_all[1:])


def _ask_without_cue(graph: Graph, index: EntityIndex, first: str, second: str) -> Ask | None:
    """"Was Michael Caine in Inception?", "Is Inception a science fiction
    film?": yes if any property links the two entities. A genre is read as
    the films' own genre ("Is School of Rock a comedy?": "comedy film")."""
    a = link_entity(first, index, graph)
    if a is None:
        return None
    a_all = (a, *_peers(graph, index, a, None))
    b = link_entity(second, index, graph)
    if b is not None:
        b_all = (b, *_peers(graph, index, b, None))
        for x_all, y_all in ((a_all, b_all), (b_all, a_all)):
            for s in x_all:
                for o in y_all:
                    prop = next(graph.predicates(s, o), None)
                    if prop is not None:
                        return Ask(s, prop, o)
    generic = _link_generic(second, index, graph)
    if generic is not None:  # what films are linked to: "comedy film", not "comedy"
        value, prop = generic
        v_all = (value, *_peers(graph, index, value, None))
        return Ask(a, prop, value, a_all[1:], v_all[1:])
    return None if b is None else Ask(a, NO_SUCH_PROPERTY, b)
