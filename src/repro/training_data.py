from typing import Dict, Optional, Tuple

# Which evaluated models were trained on which evaluation data -- i.e. which results are not zero-shot. Marked in
# the full_<dataset>.tex tables (repro.cli.table) and summarized in README.md, "Zero-shot or not?". As documented
# by each model's card/paper as of 2026-09 (sources below); no model here discloses training on MS MARCO v2, on
# TREC DL queries, or on SciFact.
#
# Keyed by (results.csv script, model), like repro.cli.table's row groups. Values:
# - MSMARCO_V1_PASSAGE: trained on the MS MARCO v1 passage ranking training set (8.8M-passage corpus, ~500k
#   training queries, and/or cross-encoder distillation scores over them).
# - UNDISCLOSED_MSMARCO_TEACHER: training data not disclosed, but distilled from a teacher that was trained on
#   MS MARCO -- exposure is indirect and unconfirmed, so it gets a marker of its own.
# - None (or missing): no MS MARCO training documented, i.e. zero-shot on every dataset here. bm25 is unsupervised.
MSMARCO_V1_PASSAGE = "msmarco-v1-passage"
UNDISCLOSED_MSMARCO_TEACHER = "undisclosed-msmarco-teacher"

MODEL_TRAINING_DATA: Dict[Tuple[str, str], Optional[str]] = {
    # sentence-transformers/msmarco-distilroberta-base-v2 (the "v2" is the model's version, not MS MARCO's):
    # MS MARCO passage ranking: "The training data consists of over 500k examples, while the complete corpus
    # consist of over 8.8 Million passages", https://www.sbert.net/docs/pretrained-models/msmarco-v2.html
    ("dense", "sbert"): MSMARCO_V1_PASSAGE,
    # naver/splade-v3: trained on "the original MS MARCO collection without the titles", with distillation from
    # cross-encoders, https://huggingface.co/naver/splade-v3 (Lassance et al., 2024, arXiv:2403.06789).
    ("splade", "naver/splade-v3"): MSMARCO_V1_PASSAGE,
    # google/embeddinggemma-300m: web documents, code/technical documents and synthetic data (model card); its
    # fine-tuning mixture is "a subset of the academic datasets used by Gecko" (NQ, HotpotQA, FEVER, MedMCQA,
    # SNLI, MNLI, MIRACL -- no MS MARCO) "and the synthetic datasets used by Gemini Embedding" (Vera et al., 2025,
    # arXiv:2509.20354; Lee et al., 2024, arXiv:2403.20327, Section 3.3). MTEB's model registry lists the same.
    ("dense", "gemma"): None,
    # jinaai/jina-embeddings-v5-text-nano: "over 300 datasets", none named (Akram et al., 2026, arXiv:2602.15547),
    # MTEB lists its training data as unknown -- but it is distilled from Qwen/Qwen3-Embedding-4B, whose training
    # data includes MS MARCO (MTEB's model registry), as did jina-embeddings-v3/v4's.
    ("dense", "jinav5"): UNDISCLOSED_MSMARCO_TEACHER,
}

# How each evaluated dataset relates to MS MARCO v1 passage's training set, by ir-datasets id prefix:
# - "same": its queries are MS MARCO v1 passage queries (the dev split, disjoint from the training queries) over
#   the same corpus -- the training data's own test split. The random-noise datasets keep beir/msmarco/dev's
#   queries and relevant passages (repro.random_noise), only the filler differs.
# - "related": another MS MARCO collection -- queries from the same Bing query log (TREC DL), over the v1 document
#   corpus (the web pages the v1 passages were extracted from) or the v2 corpora (a superset of v1's text; CoRE is
#   built on MS MARCO v2 passages/documents with the TREC DL 2023 queries). Not the training split, but neither
#   out of domain.
# Anything else (SciFact) is unrelated: every model is zero-shot there.
MSMARCO_RELATION_PREFIXES = [
    ("beir/msmarco/", "same"),
    ("msmarco-passage/", "same"),
    ("random-noise/beir_msmarco_dev/", "same"),
    ("msmarco-document/", "related"),
    ("msmarco-passage-v2/", "related"),
    ("msmarco-document-v2/", "related"),
    ("core/", "related"),
]

# LaTeX marker after a model's name, and its caption explanation, per (training data, dataset relation). A
# "{collection}" in the explanation is filled in by the table (repro.cli.table): the collection's name, e.g.
# "CoRE", or "this dataset". The table capitalizes the first explanation of its caption.
TABLE_MARKERS: Dict[Tuple[str, str], Tuple[str, str]] = {
    (MSMARCO_V1_PASSAGE, "same"): (
        r"$^{*}$", r"$^{*}$trained on {collection}'s training split (MS~MARCO~v1)"),
    (MSMARCO_V1_PASSAGE, "related"): (
        r"$^{\dagger}$", r"$^{\dagger}$trained on MS~MARCO~v1"),
    (UNDISCLOSED_MSMARCO_TEACHER, "same"): (
        r"$^{\ddagger}$", r"$^{\ddagger}$distilled from a model trained on MS~MARCO"),
    (UNDISCLOSED_MSMARCO_TEACHER, "related"): (
        r"$^{\ddagger}$", r"$^{\ddagger}$distilled from a model trained on MS~MARCO"),
}


def msmarco_relation(dataset: str) -> Optional[str]:
    """"same", "related" or None -- see MSMARCO_RELATION_PREFIXES."""
    for prefix, relation in MSMARCO_RELATION_PREFIXES:
        if dataset.startswith(prefix):
            return relation
    return None


def training_marker(script: str, model: str, dataset: str) -> Tuple[str, str]:
    """
    The (LaTeX marker, caption explanation) for a model's results on a dataset -- ("", "") if they are zero-shot as
    far as documented.
    """
    training_data = MODEL_TRAINING_DATA.get((script, model))
    relation = msmarco_relation(dataset)
    if training_data is None or relation is None:
        return "", ""
    return TABLE_MARKERS[(training_data, relation)]
