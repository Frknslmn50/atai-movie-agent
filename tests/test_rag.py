"""Tests for the Stage 5 RAG pipeline on small hand-made documents.

No model files and no real documents are needed: the parsers read markup
written here in the documents' own structure, the embedder is a bag of
hashed words and the LLM is a stand-in that picks the passage containing a
given word. The real documents and models are measured by
`scripts/eval_rag.py` on tests/rag_cases.json.
"""

import json
import re

import pytest

from rag.act import parse_act
from rag.answerer import (
    NONE_ITEM,
    RagAnswerer,
    build_messages,
    choice_labels,
    clean_answer,
    extract,
    named_sources,
    not_found_reply,
    numbers_grounded,
)
from rag.chunks import ACT, ENCYCLICAL, SCRIPT, Chunk, sentences, windows
from rag.corpus import CACHE_FILENAME, classify_file, find_sources, load_corpus
from rag.dense import DenseIndex, corpus_key
from rag.encyclical import parse_encyclical
from rag.retriever import DENSE, RRF, SPARSE, TFIDF, Retriever, sparse_terms
from rag.script import PageRun, clean_page, page_runs, sections
from rag.sparse import BM25Index, TfIdfIndex
from rag.text import stem, terms

np = pytest.importorskip("numpy")

# ---- chunks ---------------------------------------------------------------------


def test_sentences_split_at_full_stops_and_list_items_not_at_abbreviations():
    text = "Providers shall comply with Art. 5 of the act. Deployers shall inform workers; (b) they keep the logs. Done."
    assert sentences(text) == [
        "Providers shall comply with Art. 5 of the act.",
        "Deployers shall inform workers;",
        "(b) they keep the logs.",
        "Done.",
    ]


def test_windows_keep_short_text_whole_and_cut_long_text_between_sentences():
    assert windows("One short sentence.") == ["One short sentence."]
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(12))
    pieces = windows(text, max_words=30, overlap=1)
    assert len(pieces) > 2 and all(len(p.split()) <= 30 for p in pieces)
    assert all(piece.endswith(".") for piece in pieces)
    # Consecutive pieces share a sentence, and nothing is lost.
    assert pieces[1].startswith(pieces[0].split(". ")[-1][:20])
    assert all(f"number {i} " in " ".join(pieces) for i in range(12))


# ---- words ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "word, expected",
    [("fines", "fine"), ("prohibited", "prohibit"), ("prohibition", "prohibit"), ("penalties", "penalti"),
     ("penalty", "penalti"), ("obligations", "oblig"), ("providers", "provid"), ("caresses", "caress"),
     ("relational", "relat"), ("ai", "ai"), ("2025", "2025")],
)
def test_porter_stemmer(word, expected):
    assert stem(word) == expected


def test_terms_drop_stop_words_and_single_letters():
    assert terms("What is the fine for a provider of (a) high-risk AI systems?") == [
        "fine", "provid", "high", "risk", "ai", "system",
    ]


def test_sparse_query_expansion_adds_the_documents_words():
    assert "regul" in sparse_terms("What does the AI Act say about fines?")
    assert "prohibit" in sparse_terms("Is social scoring banned?")
    assert "prohibit" not in sparse_terms("Who sits on the Board?")


# ---- sparse indexes ---------------------------------------------------------------


def test_bm25_ranks_the_passage_with_the_rare_terms_first_and_measures_coverage():
    documents = [terms(t) for t in (
        "Providers shall keep the logs for six months.",
        "Fines for prohibited practices are up to EUR 35 000 000.",
        "Providers shall draw up technical documentation.",
    )]
    index = BM25Index(documents)
    query = terms("fines for prohibited practices")
    scores = index.scores(query)
    assert max(scores, key=scores.get) == 1
    assert index.coverage(query, 1) == pytest.approx(1.0)
    assert index.coverage(terms("fines for unicorns"), 1) < 0.6  # an unknown word weighs as a rare one
    assert index.idf("unicorn") == 0.0 and index.coverage([], 0) == 0.0


def test_tfidf_index_scores_by_cosine_similarity():
    index = TfIdfIndex([["fine", "fine", "provid"], ["log", "provid"], ["log", "month"]])
    scores = index.scores(["fine"])
    assert list(scores) == [0] and 0 < scores[0] <= 1.0
    assert index.scores(["unknown"]) == {}


# ---- the AI Act -------------------------------------------------------------------


def _point(label: str, text: str) -> str:
    return (
        '<table><col width="4%"/><tbody><tr><td><p class="oj-normal">' + label + "</p></td>"
        '<td><p class="oj-normal">' + text + "</p></td></tr></tbody></table>"
    )


LONG = " ".join(["the provider documents every step of the conformity assessment in detail"] * 12)

ACT_HTML = f"""<html><body>
<div class="eli-subdivision" id="rct_1">{_point("(1)", "The purpose of this Regulation is trust in AI.")}</div>
<div id="cpt_I"><p class="oj-ti-section-1">CHAPTER I</p>
 <div class="eli-title" id="cpt_I.tit_1"><p class="oj-ti-section-2">GENERAL PROVISIONS</p></div>
 <div class="eli-subdivision" id="art_3"><p class="oj-ti-art">Article 3</p>
  <div class="eli-title" id="art_3.tit_1"><p class="oj-sti-art">Definitions</p></div>
  <p class="oj-normal">For the purposes of this Regulation, the following definitions apply:</p>
  {"".join(_point(f"({i})", f"‘term {i}’ means thing number {i};") for i in range(1, 11))}
 </div>
</div>
<div id="cpt_III"><p class="oj-ti-section-1">CHAPTER III</p>
 <div class="eli-title" id="cpt_III.tit_1"><p class="oj-ti-section-2">HIGH-RISK AI SYSTEMS</p></div>
 <div id="cpt_III.sct_2"><p class="oj-ti-section-1">SECTION 2</p>
  <div class="eli-title" id="cpt_III.sct_2.tit_1"><p class="oj-ti-section-2">Requirements</p></div>
  <div class="eli-subdivision" id="art_14"><p class="oj-ti-art">Article 14</p>
   <div class="eli-title" id="art_14.tit_1"><p class="oj-sti-art">Human oversight</p></div>
   <div id="014.001"><p class="oj-normal">1.   High-risk AI systems shall be overseen by natural persons<a id="ntc1" href="#ntr1">(<span class="oj-super oj-note-tag">1</span>)</a>.</p></div>
   <div id="014.005"><p class="oj-normal">5.   For systems referred to in point 1(a) of Annex III, two natural persons verify the result, as paragraph 1 requires, above 10<span class="oj-super">25</span> operations and subject to Article 99 and Article 9 of Regulation (EU) 2016/679.</p></div>
  </div>
 </div>
</div>
<div id="cpt_XII"><p class="oj-ti-section-1">CHAPTER XII</p>
 <div class="eli-title" id="cpt_XII.tit_1"><p class="oj-ti-section-2">PENALTIES</p></div>
 <div class="eli-subdivision" id="art_99"><p class="oj-ti-art">Article 99</p>
  <div class="eli-title" id="art_99.tit_1"><p class="oj-sti-art">Penalties</p></div>
  <div id="099.007"><p class="oj-normal">7.   When deciding on a fine, the authority takes all of the following into account, weighing each of them carefully against the others in the individual case before it decides:</p>
   {_point("(a)", LONG)}{_point("(b)", LONG)}
   <p class="oj-normal">The authority may also take other circumstances into account.</p></div>
 </div>
</div>
<div class="eli-container" id="anx_III"><p class="oj-doc-ti">ANNEX III</p><p class="oj-doc-ti">High-risk AI systems</p>
 <p class="oj-normal">High-risk AI systems are those in the following areas:</p>
 <table><tbody><tr><td><p class="oj-normal">1.</p></td><td><p class="oj-normal">Biometrics:</p>
  {_point("(a)", "remote biometric identification systems;")}</td></tr></tbody></table>
 {_point("2.", "Critical infrastructure.")}
</div>
</body></html>"""


@pytest.fixture(scope="module")
def act_chunks() -> list[Chunk]:
    return parse_act(ACT_HTML)


def _by_cite(chunks, cite):
    return [chunk for chunk in chunks if chunk.cite == cite]


def test_act_parser_makes_one_chunk_per_recital_paragraph_and_annex_point(act_chunks):
    cites = [chunk.cite for chunk in act_chunks]
    assert cites[0] == "Recital 1" and act_chunks[0].kind == "recital"
    assert "Article 14(1)" in cites and "Article 14(5)" in cites
    assert "Annex III, point 1" in cites and "Annex III, point 2" in cites
    assert all(chunk.source == ACT for chunk in act_chunks)
    assert [chunk.order for chunk in act_chunks] == list(range(len(act_chunks)))


def test_act_parser_keeps_headings_and_drops_paragraph_numbers_and_footnote_marks(act_chunks):
    (first,) = _by_cite(act_chunks, "Article 14(1)")
    assert first.text == "High-risk AI systems shall be overseen by natural persons."
    assert first.title == "Human oversight"
    assert first.context == "Chapter III: High-risk AI systems - Section 2: Requirements"
    assert "Human oversight" in first.indexed_text and "Chapter III" in first.indexed_text


def test_act_parser_writes_exponents_and_names_what_a_passage_refers_to(act_chunks):
    (chunk,) = _by_cite(act_chunks, "Article 14(5)")
    assert "10^25" in chunk.text
    # The annex point and the other article are named; the GDPR's Article 9 and the own article are not.
    assert "Annex III, point 1(a): remote biometric identification systems" in chunk.notes
    assert "Article 99: Penalties" in chunk.notes
    assert "Article 9:" not in chunk.notes and "Article 14" not in chunk.notes


def test_act_definitions_are_chunks_of_their_own(act_chunks):
    definitions = [chunk for chunk in act_chunks if chunk.kind == "definition"]
    assert [chunk.cite for chunk in definitions] == [f"Article 3({i})" for i in range(1, 11)]
    assert definitions[3].title == "Definition of ‘term 4’"
    assert definitions[3].text.startswith("(4) ‘term 4’ means")
    assert "definitions apply" not in definitions[3].text  # the list's opening words are not repeated


def test_a_long_paragraph_is_cut_at_its_points_which_repeat_its_opening(act_chunks):
    cites = [chunk.cite for chunk in act_chunks if chunk.cite.startswith("Article 99")]
    assert cites == ["Article 99(7)", "Article 99(7)(a)", "Article 99(7)(b)", "Article 99(7)"]
    lead, point_a, _, trailing = [chunk for chunk in act_chunks if chunk.cite.startswith("Article 99")]
    assert lead.text.startswith("When deciding on a fine") and "(a)" not in lead.text
    assert point_a.text.startswith("When deciding on a fine") and "(a) the provider documents" in point_a.text
    assert trailing.text == "The authority may also take other circumstances into account."


def test_annex_points_carry_the_annex_opening(act_chunks):
    (point,) = _by_cite(act_chunks, "Annex III, point 1")
    assert point.kind == "annex" and point.title == "High-risk AI systems" and point.context == "Annex III"
    assert point.text == (
        "High-risk AI systems are those in the following areas: 1. Biometrics: "
        "(a) remote biometric identification systems;"
    )


# ---- the encyclical ---------------------------------------------------------------

ENCYCLICAL_HTML = """<html><body><div class="documento">
<p style="text-align: center;">ENCYCLICAL LETTER <i>MAGNIFICA HUMANITAS</i></p>
<p class="MsoNormal"><b><a href="#INTRODUCTION_">INTRODUCTION</a></b></p>
<p class="MsoNormal"><a href="#x">A first section</a></p>
<p class="MsoNormal" style="text-align: center;"><b><a name="INTRODUCTION_"></a>INTRODUCTION</b></p>
<p class="MsoNormal">1. Humanity faces a choice.<a name="_ftnref1" href="#_ftn1">[1]</a> It must build well.</p>
<p class="MsoNormal"><b>A first section</b></p>
<p class="MsoNormal">2. Data are the new rare earths.</p>
<p class="MsoNormal">“A quotation that belongs to paragraph two.”</p>
<p class="MsoNormal" style="text-align: center;"><b>CHAPTER ONE</b></p>
<p class="MsoNormal" style="text-align: center;"><b>TECHNOLOGY AND AI</b></p>
<p class="MsoNormal">3. In 1891 Leo XIII wrote Rerum Novarum.</p>
<p class="MsoNormal">Given in Rome, at Saint Peter's.</p>
<div><p class="MsoFootnoteText"><a name="_ftn1" href="#_ftnref1">[1]</a> 4. A footnote that looks numbered.</p></div>
</div></body></html>"""


def test_encyclical_parser_reads_numbered_paragraphs_with_their_headings():
    chunks = parse_encyclical(ENCYCLICAL_HTML)
    assert [chunk.cite for chunk in chunks] == ["paragraph 1", "paragraph 2", "paragraph 3"]
    assert chunks[0].text == "Humanity faces a choice. It must build well."  # no footnote mark
    assert (chunks[0].context, chunks[0].title) == ("Introduction", "")
    assert chunks[1].title == "A first section"
    assert chunks[1].text.endswith("“A quotation that belongs to paragraph two.”")
    assert chunks[2].context == "Chapter one: Technology and AI" and chunks[2].title == ""
    assert all(chunk.source == ENCYCLICAL and chunk.kind == "paragraph" for chunk in chunks)
    assert chunks[2].reference == "Magnifica Humanitas, paragraph 3"


# ---- the course script ------------------------------------------------------------


def test_script_page_runs_follow_the_outline():
    outline = [
        (0, "Introduction", 12), (1, "What Is AI?", 12), (1, "Ethics and Legal Guidelines", 36), (0, "The Road Ahead", 38),
        (0, "IV AI and Society", 360), (1, "Ethical AI and Legal Considerations", 363), (2, "Ethics in AI", 364),
        (1, "Fairness and Transparency", 384), (0, "V Supplementary Materials", 420),
    ]
    runs = page_runs(outline, page_count=480)
    assert runs[0] == PageRun("Ethics and Legal Guidelines", (36, 37), mid_page_start=True)
    assert [(run.chapter, run.pages[0], run.pages[-1]) for run in runs[1:]] == [
        ("Ethical AI and Legal Considerations", 363, 383),
        ("Fairness and Transparency", 384, 419),
    ]
    assert page_runs([(0, "Something else", 3)], 10) == []


def test_script_pages_are_cleaned_and_cut_into_numbered_sections():
    page = (
        "CHAPTER 12. ETHICAL AI AND LEGAL CONSIDERATIONS 354\nEthics matters for every sys-\ntem we build.\n"
        "12.1 Ethics in AI\nThe trolley problem is a dilemma.\n1Article by The Guardian https://example.org/a\n"
        "ticle-continues/here.html\n12.2.2 Proposed Regulation for a European approach to\nAI\nThe proposal defines AI.\n355"
    )
    lines = clean_page(page)
    assert lines[0] == "Ethics matters for every system we build."
    assert not any("Guardian" in line or line == "355" or "CHAPTER 12" in line for line in lines)
    rows = sections("Ethical AI and Legal Considerations", lines)
    assert rows == [
        ("Ethical AI and Legal Considerations", "", "Ethics matters for every system we build."),
        ("Section 12.1", "Ethics in AI", "The trolley problem is a dilemma."),
        ("Section 12.2.2", "Proposed Regulation for a European approach to AI", "The proposal defines AI."),
    ]
    # A run that starts in the middle of a page has no text before its first heading.
    assert sections("Ethics", lines, mid_page_start=True)[0][0] == "Section 12.1"


# ---- finding the documents, the cache ---------------------------------------------


def _write_documents(folder) -> None:
    (folder / "the_act.xhtml").write_text(ACT_HTML.replace("<body>", "<body><!-- eli-subdivision 2024/1689 -->"), encoding="utf-8")
    (folder / "pope.html").write_text(ENCYCLICAL_HTML, encoding="utf-8")
    (folder / "notes.txt").write_text("not a document", encoding="utf-8")


def test_documents_are_recognised_by_what_they_are(tmp_path):
    _write_documents(tmp_path)
    assert classify_file(str(tmp_path / "the_act.xhtml")) == ACT
    assert classify_file(str(tmp_path / "pope.html")) == ENCYCLICAL
    assert classify_file(str(tmp_path / "notes.txt")) is None
    assert classify_file(str(tmp_path / "script.pdf")) == SCRIPT
    assert set(find_sources(str(tmp_path))) == {ACT, ENCYCLICAL}
    assert find_sources(str(tmp_path / "missing")) == {}


def test_corpus_is_cached_and_rebuilt_when_a_document_changes(tmp_path):
    _write_documents(tmp_path)
    chunks = load_corpus(str(tmp_path))
    assert {chunk.source for chunk in chunks} == {ACT, ENCYCLICAL}
    cache = tmp_path / CACHE_FILENAME
    assert cache.is_file() and load_corpus(str(tmp_path)) == chunks
    # The cache is what is read: change it, and the change shows.
    data = json.loads(cache.read_text(encoding="utf-8"))
    data["chunks"][0]["text"] = "from the cache"
    cache.write_text(json.dumps(data), encoding="utf-8")
    assert load_corpus(str(tmp_path))[0].text == "from the cache"
    # A changed document makes the cache stale.
    (tmp_path / "pope.html").write_text(ENCYCLICAL_HTML.replace("rare earths", "rare earths of power"), encoding="utf-8")
    assert "rare earths of power" in " ".join(chunk.text for chunk in load_corpus(str(tmp_path)))


def test_a_folder_with_only_the_cache_works_and_an_empty_folder_gives_nothing(tmp_path):
    _write_documents(tmp_path)
    chunks = load_corpus(str(tmp_path))
    for name in ("the_act.xhtml", "pope.html"):
        (tmp_path / name).unlink()
    assert load_corpus(str(tmp_path)) == chunks
    empty = tmp_path / "empty"
    empty.mkdir()
    assert load_corpus(str(empty)) == []


# ---- retrieval --------------------------------------------------------------------


class HashEmbedder:
    """A stand-in embedding model: a unit vector of hashed word stems."""

    name = "hash-embedder"
    dimensions = 64

    def _vector(self, text: str):
        vector = np.zeros(self.dimensions, dtype=np.float32)
        for term in terms(text):
            vector[sum(ord(c) * (i + 1) for i, c in enumerate(term)) % self.dimensions] += 1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def embed_query(self, text: str):
        return self._vector(text)

    def embed_passages(self, texts):
        return np.vstack([self._vector(text) for text in texts])


def _chunk(source, cite, text, kind="article", title="", order=0) -> Chunk:
    return Chunk(source, kind, cite, title, text, "", order)


CORPUS = [
    _chunk(ACT, "Article 99(3)", "Non-compliance with the prohibition of the AI practices shall be subject to "
           "administrative fines of up to EUR 35 000 000 or 7 % of turnover.", title="Penalties"),
    _chunk(ACT, "Article 99(3)", "A second window of the same paragraph about administrative fines.", title="Penalties"),
    _chunk(ACT, "Article 5(1)(c)", "The following AI practices shall be prohibited: (c) social scoring of natural persons.",
           title="Prohibited AI practices"),
    _chunk(ACT, "Article 5(2)", "The use for the objectives referred to in paragraph 1, point (c), needs safeguards.",
           title="Prohibited AI practices"),
    _chunk(ACT, "Recital 31", "Social scoring of natural persons may lead to discriminatory outcomes and should be prohibited.",
           kind="recital"),
    _chunk(ENCYCLICAL, "paragraph 178", "Health data, genetic maps and demographic information have become the new "
           "rare earths of an extractive colonialism.", kind="paragraph", title="New forms of slavery"),
    _chunk(ENCYCLICAL, "paragraph 99", "Artificial intelligence must not be equated with human intelligence.", kind="paragraph"),
    _chunk(SCRIPT, "Section 12.1.1", "Asimov's three laws of robotics say a robot may not injure a human being.", kind="section"),
]


def _retriever(dense: bool = True) -> Retriever:
    if not dense:
        return Retriever(CORPUS)
    embedder = HashEmbedder()
    return Retriever(CORPUS, embedder, DenseIndex(embedder.embed_passages([c.indexed_text for c in CORPUS])))


@pytest.mark.parametrize("mode", ["hybrid", SPARSE, DENSE, TFIDF])
def test_every_ranking_finds_the_passage(mode):
    hits = _retriever().search("What is the administrative fine for prohibited AI practices?", [ACT], k=3, mode=mode)
    assert hits[0].chunk.cite == "Article 99(3)"
    assert hits[0].coverage > 0.3 and hits[0].sparse > 0


def test_a_unit_counts_once_and_sources_and_kinds_can_be_filtered():
    retriever = _retriever()
    ranking = retriever.rank("Is social scoring of natural persons prohibited?")
    cites = [hit.chunk.cite for hit in ranking.top([ACT], k=5)]
    assert len(cites) == len(set(cites)) and "Article 5(1)(c)" in cites and "Recital 31" in cites
    assert all(hit.chunk.kind != "recital" for hit in ranking.top([ACT], k=5, exclude_kinds=("recital",)))
    assert [hit.chunk.cite for hit in ranking.top([ACT], k=5, only_kinds=("recital",))] == ["Recital 31"]
    assert all(hit.chunk.source == ENCYCLICAL for hit in ranking.top([ENCYCLICAL], k=5))
    assert ranking.top(["nothing"], k=5) == []


def test_rank_fusion_and_sparse_only_retrieval_work_too():
    fused = Retriever(CORPUS, HashEmbedder(), _retriever().dense, fusion=RRF)
    assert fused.search("rare earths extractive colonialism", [ENCYCLICAL])[0].chunk.cite == "paragraph 178"
    sparse_only = _retriever(dense=False)
    hit = sparse_only.search("rare earths extractive colonialism")[0]
    assert hit.chunk.cite == "paragraph 178" and hit.dense == 0.0


def test_a_top_passage_brings_along_the_passage_of_its_article_it_points_to():
    retriever = _retriever()
    target = next(chunk for chunk in CORPUS if chunk.cite == "Article 5(2)")
    assert [CORPUS[i].cite for i in retriever.referenced(target)] == ["Article 5(1)(c)"]
    hits = retriever.rank("Which safeguards does the use for these objectives need?").top([ACT], k=2, exclude_kinds=("recital",))
    cites = [hit.chunk.cite for hit in hits]
    assert cites[0] == "Article 5(2)" and cites[1] == "Article 5(1)(c)" and hits[1].followed
    plain = retriever.rank("Which safeguards does the use for these objectives need?").top([ACT], k=3, follow=False)
    assert not any(hit.followed for hit in plain)


def test_the_embedding_cache_key_depends_on_the_model_and_the_texts():
    assert corpus_key(CORPUS, "a") == corpus_key(list(CORPUS), "a")
    assert corpus_key(CORPUS, "a") != corpus_key(CORPUS, "b")
    assert corpus_key(CORPUS, "a") != corpus_key(CORPUS[:-1], "a")


# ---- answering --------------------------------------------------------------------


class FakeLLM:
    """Chooses the first passage that contains one of `wanted`; shown a single passage,
    accepts it unless it contains one of `reject`; writes `reply`."""

    on_gpu = True

    def __init__(self, wanted=(), reply="It is prohibited.", reject=()):
        self.wanted, self.reply, self.reject = tuple(wanted), reply, tuple(reject)
        self.prompts: list[str] = []

    def _passages(self, messages) -> list[str]:
        user = messages[-1]["content"]
        return re.findall(r"^\[\d+\] (.*)$", user.split("\n\nQuestion:")[0], flags=re.MULTILINE)

    def score_labels(self, messages, labels):
        passages = self._passages(messages)
        self.prompts.append(messages[-1]["content"])
        assert passages[-1] == NONE_ITEM and len(passages) == len(labels)
        chosen = labels[-1]
        if len(passages) == 2:  # one passage and "none": the check before writing
            chosen = "2" if any(word in passages[0] for word in self.reject) else "1"
        else:
            for number, passage in enumerate(passages[:-1], start=1):
                if any(word in passage for word in self.wanted):
                    chosen = str(number)
                    break
        return {chosen: 1.0, **{label: 0.0 for label in labels if label != chosen}}

    def generate(self, messages, max_tokens=80, prefix="", stop=()):
        assert prefix == "1:" and len(self._passages(messages)) == 2  # the chosen passage alone, and "none"
        return " " + self.reply


def _answerer(llm=None, **kwargs) -> RagAnswerer:
    return RagAnswerer(_retriever(), llm, **kwargs)


def test_the_prompt_lists_the_passages_and_none_as_the_last_numbered_item():
    hits = _retriever().search("administrative fines", [ACT], k=2)
    messages = build_messages(hits, "the EU AI Act", "What is the fine?")
    user = messages[-1]["content"]
    assert user.startswith("Passages from the EU AI Act:\n[1] Article 99(3) (heading: Penalties): ")
    assert f"[3] {NONE_ITEM}\n\nQuestion: What is the fine?" in user
    assert choice_labels(2) == ["1", "2", "3"]
    assert messages[0]["role"] == "system" and messages[1]["role"] == "user" and messages[2]["role"] == "assistant"


def test_the_answer_cites_the_passage_the_llm_chose():
    llm = FakeLLM(wanted=["social scoring"], reply="No, social scoring of natural persons is prohibited.")
    answer = _answerer(llm).answer("Is social scoring of natural persons allowed under the AI Act?")
    assert answer.found and answer.mode == "llm" and answer.chunk.cite == "Article 5(1)(c)"
    assert answer.reply == "No, social scoring of natural persons is prohibited. (Regulation, Article 5(1)(c))"


def test_articles_come_before_recitals_and_the_encyclical_only_when_the_act_has_nothing():
    # Both an article and a recital hold the answer: the article is cited.
    llm = FakeLLM(wanted=["ocial scoring"])
    assert _answerer(llm).answer("What about social scoring of natural persons?").chunk.kind == "article"
    # Only the recital holds it: the recital tier is read after the articles.
    recital = _answerer(FakeLLM(wanted=["discriminatory outcomes"])).answer("What about social scoring of natural persons?")
    assert recital.chunk.cite == "Recital 31" and recital.trace[0].startswith("act:")
    # The Act has nothing: the encyclical answers, and the trace shows the order.
    fallback = _answerer(FakeLLM(wanted=["rare earths"], reply="Health data and genetic maps.")).answer(
        "Which data about natural persons are the new rare earths of colonialism?"
    )
    assert fallback.chunk.reference == "Magnifica Humanitas, paragraph 178"
    assert [step.split(":")[0] for step in fallback.trace][-1] == "encyclical"


def test_a_question_that_names_its_source_is_answered_from_that_source_only():
    assert named_sources("What does the Pope say about AI?") == [ENCYCLICAL]
    assert named_sources("What is the fine under the AI Act?") == [ACT]
    assert named_sources("Who directed Inception?") == []
    llm = FakeLLM(wanted=["social scoring", "equated"])
    answer = _answerer(llm).answer("According to the Pope, is social scoring like human intelligence?")
    assert answer.chunk.source == ENCYCLICAL and all("Article" not in prompt for prompt in llm.prompts)
    nothing = _answerer(FakeLLM()).answer("What does the encyclical say about unicorns?")
    assert not nothing.found and nothing.reply == ""
    assert not_found_reply("What does the encyclical say about unicorns?") == (
        "I couldn't find an answer to that in Magnifica Humanitas."
    )
    assert "my documents" in not_found_reply("What about unicorns?")


def test_a_rejected_passage_gives_way_to_the_retrievers_best_passage():
    # The LLM picks Article 5(2) from the list, but alone with it says "none": the best hit gets a look.
    llm = FakeLLM(wanted=["safeguards"], reject=["safeguards"])
    answer = _answerer(llm).answer("Is social scoring of natural persons prohibited or does it need safeguards?")
    assert answer.found and answer.chunk.cite == "Article 5(1)(c)" and "rejected" in answer.trace[0]


def test_an_answer_with_a_number_that_is_not_in_the_passage_is_replaced_by_the_passage():
    llm = FakeLLM(wanted=["administrative fines"], reply="Up to EUR 30 000 000 or 6 % of turnover.")
    answer = _answerer(llm).answer("What is the administrative fine for prohibited AI practices?")
    assert answer.mode == "extract" and "35 000 000" in answer.text and "30 000 000" not in answer.text
    good = FakeLLM(wanted=["administrative fines"], reply="Up to EUR 35 million or 7% of turnover.")
    assert _answerer(good).answer("What is the administrative fine for prohibited AI practices?").mode == "llm"


def test_number_check_and_answer_clean_up():
    passage = "fines of up to EUR 35 000 000 or 7 % of turnover, from 2 August 2026, above 10^25 operations"
    assert numbers_grounded("Up to 35 million euros or 7%, from 2 August 2026, above 10^25.", passage)
    assert not numbers_grounded("Up to EUR 30 000 000.", passage)
    assert not numbers_grounded("From 2 August 2027.", passage)
    assert clean_answer(" No, it is prohibited") == "No, it is prohibited."
    assert clean_answer("1: Up to EUR 35 000 000. The rest was cut off by the tok") == "Up to EUR 35 000 000."
    assert clean_answer("The passage does not mention the cost.") == "" and clean_answer("3") == ""
    assert clean_answer("'Deep fake' means manipulated content.") == "'Deep fake' means manipulated content."


def test_without_an_llm_the_best_passage_is_quoted_on_strong_evidence_only():
    answerer = _answerer(None)
    assert not answerer.use_llm
    answer = answerer.answer("administrative fines prohibition AI practices EUR 35 000 000 turnover non-compliance")
    assert answer.found and answer.mode == "extract" and answer.chunk.cite == "Article 99(3)"
    assert "35 000 000" in answer.text
    assert not answerer.answer("What is the weather like in Zurich?").found
    assert extract("Which data are the rare earths?", CORPUS[5]).startswith("Health data")


def test_candidates_are_recognised_without_the_llm_and_answers_are_cached():
    llm = FakeLLM(wanted=["administrative fines"], reply="Up to EUR 35 000 000.")
    answerer = _answerer(llm)
    assert answerer.is_candidate("What is the administrative fine for prohibited AI practices?")
    assert answerer.is_candidate("anything at all, says the Pope")  # names a document
    assert not answerer.is_candidate("Who directed Inception?")
    assert llm.prompts == []
    first = answerer.answer("What is the administrative fine for prohibited AI practices?")
    calls = len(llm.prompts)
    again = answerer.answer("what is the  administrative fine for prohibited AI practices?")
    assert again.reply == first.reply and again.trace[-1] == "cached" and len(llm.prompts) == calls
