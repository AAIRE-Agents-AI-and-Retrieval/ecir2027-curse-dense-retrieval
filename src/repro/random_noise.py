import glob
import gzip
import json
import os
import random
import re
import string
from datetime import datetime, timezone
from importlib.metadata import version as package_version
from typing import Dict, FrozenSet, Iterator, List, Optional, Tuple

import click
import faker.providers.lorem as _faker_lorem_provider
import ir_datasets
from faker import Faker
from faker.utils.loading import list_module
from ir_datasets.datasets.base import Dataset as IrDataset
from ir_datasets.formats import TsvDocs
from ir_datasets.util import GzipExtract, LocalDownload

from repro.config import RANDOM_NOISE_FOLDER
from repro.dataset_utils import CORPUS_SIZES
from repro.model_wrappers.utils import construct_document

MANIFEST_FILE = "manifest.json"
DOCS_FILE = "docs.tsv.gz"

# The largest CORPUS_SIZES tier (repro.dataset_utils): matching it means bm25/splade/dense's existing
# 10k/100k/1M/10M/100M/full corpus-size sweep already covers exactly the sizes the paper's Section 5.2 uses
# (100k/1M/10M/100M), for free, via the same seeded random-filler subsampling as the real-passage experiment.
DEFAULT_TARGET_TOTAL_DOCS = max(CORPUS_SIZES)
DEFAULT_SEED = 42

# Doc ids of generated noise passages, kept in a namespace no real ir-datasets id ever uses.
NOISE_DOC_ID_PREFIX = "random-noise-doc-"

DEFAULT_FAKER_LOCALE = "en_US"

# The Faker locales that ship their own real-word list for the "lorem" provider (Faker(locale).sentence(...)),
# rather than silently falling back to Faker's default Latin "lorem ipsum" placeholder words -- e.g. sv_SE,
# no_NO and fi_FI are valid Faker locales but have no lorem word list of their own, so Faker(locale) would
# quietly generate Latin text under a Swedish/Norwegian/Finnish label. --locale is restricted to this set so
# "faker" noise passages are always real words of the requested language, matching GENERATORS' "faker" docstring
# below. Computed from the installed faker package (not hardcoded) so it stays correct across faker versions.
FAKER_LOREM_LOCALES = frozenset(list_module(_faker_lorem_provider)) - {"la"}

# How a random-noise dataset's noise passages are generated -- see _generate_faker_docs/_generate_reimers_docs/
# _generate_reimers_long_docs. "faker" is the default: real words of a chosen language (--locale, en_US by
# default; see FAKER_LOREM_LOCALES) (not the paper's own method) chosen for full transparency about what a
# noise document is, per the user's brief. "reimers" reproduces the paper's own footnote 3 + Appendix A method
# verbatim: uniform random lowercase a-z + space characters (no words at all, and no notion of language, so
# --locale doesn't apply to it), with each passage's length drawn uniformly at random from
# [REIMERS_LENGTH_MIN, REIMERS_LENGTH_MAX] characters -- independent of the real relevant passages' own
# lengths. "reimers-long" uses the same alphabet, but resamples each passage's length (with replacement) from
# the real relevant passages' own character counts instead of the paper's fixed range, so noise passages stay
# length-comparable to the ones they're mixed with -- this was "reimers"'s own behavior before Appendix A's
# fixed range was found and reproduced exactly. "reimers-no-query-words" is "reimers" with every passage that
# shares a word with any of the source dataset's queries rejected -- see _generate_reimers_no_query_words_docs.
GENERATORS = ("faker", "reimers", "reimers-long", "reimers-no-query-words")
DEFAULT_GENERATOR = "faker"

# The alphabet "reimers"/"reimers-long" draw from -- Reimers & Gurevych (2021), Section 5.2, footnote 3:
# "Strings are generated randomly using lowercase characters a-z and space."
REIMERS_ALPHABET = string.ascii_lowercase + " "

# "reimers"'s own fixed noise-passage length range (Reimers & Gurevych 2021, Appendix A): each passage's
# length in characters is drawn uniformly at random from this inclusive range, independent of the real
# relevant passages' own lengths. "reimers-long" ignores this and resamples from those lengths instead (see
# noise_lengths).
REIMERS_LENGTH_MIN = 20
REIMERS_LENGTH_MAX = 150

# "reimers-no-query-words" writes the words and Porter stems it excluded next to its docs file, so exactly what
# was excluded stays inspectable (see _excluded_query_words).
EXCLUDED_WORDS_FILE = "excluded_query_words.txt"
EXCLUDED_STEMS_FILE = "excluded_query_stems.txt"

# Noise words up to this length have their Porter stem cached (at most 26^4 = 456,976 entries); longer ones are
# almost all distinct, so caching them would only grow memory, not save work.
_STEM_CACHE_MAX_WORD_LENGTH = 4


def random_noise_dir(source_dataset: str, name: str) -> str:
    return os.path.join(RANDOM_NOISE_FOLDER, source_dataset.replace("/", "_"), name)


def dataset_id(source_dataset: str, name: str) -> str:
    """
    The ir-datasets id a materialized random-noise dataset is registered and loaded under, e.g.
    "random-noise/beir_msmarco_dev/faker".
    """
    return f"random-noise/{source_dataset.replace('/', '_')}/{name}"


def _compact_number(n: int) -> str:
    for suffix, size in (("b", 1_000_000_000), ("m", 1_000_000), ("k", 1_000)):
        if n % size == 0:
            return f"{n // size}{suffix}"
    return str(n)


def default_random_noise_name(
    generator: str, target_docs: int, seed: int, locale: str = DEFAULT_FAKER_LOCALE
) -> str:
    """
    A self-describing default name: the generator ("faker" or "reimers"), plus the locale (only for "faker",
    and only if it isn't DEFAULT_FAKER_LOCALE), plus the target doc count and/or seed if they differ from the
    defaults -- so the everyday random-noise dataset of a source dataset keeps a short name.
    """
    name = generator
    if generator == "faker" and locale != DEFAULT_FAKER_LOCALE:
        name += f"-{locale}"
    if target_docs != DEFAULT_TARGET_TOTAL_DOCS:
        name += f"-{_compact_number(target_docs)}"
    if seed != DEFAULT_SEED:
        name += f"-seed{seed}"
    return name


def _sanitize(text: str) -> str:
    """
    Collapses embedded tabs/newlines to spaces -- the on-disk format is one document per line, tab-separated,
    so either would otherwise corrupt the TSV (and, for a stray real passage, silently truncate or misalign it).
    """
    return " ".join(text.split())


def _relevant_docs(source_dataset: str) -> List[Tuple[str, str]]:
    """
    The real, judged-relevant passages of source_dataset, verbatim (title folded into the text the same way
    subsampled_corpus_iter/dense.py's _encode_stores index them, via construct_document) -- these become the
    core corpus of the random-noise dataset. Sorted by doc_id for a deterministic file layout.
    """
    dataset = ir_datasets.load(source_dataset)
    relevant_ids = {q.doc_id for q in dataset.qrels_iter() if q.relevance > 0}
    if not relevant_ids:
        raise click.ClickException(
            f"{source_dataset} has no relevant (qrel relevance > 0) documents."
        )

    found = {}
    for doc in dataset.docs_iter():
        if doc.doc_id in relevant_ids:
            found[doc.doc_id] = _sanitize(construct_document(doc._asdict()))
            if len(found) == len(relevant_ids):
                break
    missing = relevant_ids - found.keys()
    if missing:
        raise click.ClickException(
            f"{len(missing)} of {len(relevant_ids)} relevant document ids of {source_dataset} were not found "
            f"in its own docs_iter(), e.g. {sorted(missing)[:5]}."
        )
    return [(doc_id, found[doc_id]) for doc_id in sorted(found)]


def _word_counts(texts: List[str]) -> List[int]:
    return [max(1, len(text.split())) for text in texts]


def _char_counts(texts: List[str]) -> List[int]:
    return [max(1, len(text)) for text in texts]


def noise_length_unit(generator: str) -> str:
    return "words" if generator == "faker" else "characters"


def noise_lengths(generator: str, texts: List[str]) -> Optional[List[int]]:
    """
    The real relevant passages' lengths, in whichever unit `generator` draws noise passage lengths from --
    words for "faker" (it generates real words), characters for "reimers-long" (it generates raw characters,
    which have no notion of "words"). Either way this is what each generated passage's own length is
    resampled from, so noise passages stay length-comparable to the real ones they're mixed with.

    Returns None for "reimers": Reimers & Gurevych (2021), Appendix A's own fixed [REIMERS_LENGTH_MIN,
    REIMERS_LENGTH_MAX] length range doesn't depend on the real passages at all.
    """
    if generator == "faker":
        return _word_counts(texts)
    if generator == "reimers-long":
        return _char_counts(texts)
    return None


def _generate_faker_docs(
    count: int, word_counts: List[int], seed: int, locale: str = DEFAULT_FAKER_LOCALE
) -> Iterator[Tuple[str, str]]:
    """
    Yields (doc_id, text) for `count` synthetic noise passages: random real words of `locale` (Faker's lorem
    provider -- a fixed list of ~1000 real words of that language, not Latin "lorem ipsum" placeholder text;
    see FAKER_LOREM_LOCALES) joined into a sentence that doesn't need to make sense, matching the user's brief
    and Section 5.2's "a large fraction of irrelevant, randomly generated strings" but with real words instead
    of raw a-z characters.

    Each passage's word count is resampled (with replacement) from word_counts -- the real relevant passages'
    own word counts -- so noise passages are length-comparable to the ones they're mixed with, rather than a
    fixed or arbitrary range. A separate `random.Random` drives that resampling so it doesn't perturb Faker's
    own internal word-selection RNG (both seeded from the same seed, for one fully deterministic generation).
    """
    fake = Faker(locale)
    fake.seed_instance(seed)
    length_rng = random.Random(seed)
    for i in range(count):
        nb_words = length_rng.choice(word_counts)
        text = fake.sentence(nb_words=nb_words, variable_nb_words=False)
        yield f"{NOISE_DOC_ID_PREFIX}{i}", _sanitize(text)


def _generate_reimers_docs(count: int, seed: int) -> Iterator[Tuple[str, str]]:
    """
    Yields (doc_id, text) for `count` synthetic noise passages, reproducing Reimers & Gurevych (2021), Section
    5.2 footnote 3 and Appendix A verbatim: each passage's length is drawn uniformly at random from
    [REIMERS_LENGTH_MIN, REIMERS_LENGTH_MAX] characters, and each character drawn uniformly at random from
    lowercase a-z plus space (REIMERS_ALPHABET) -- no words, no structure, and no dependence on the real
    relevant passages' own lengths, exactly what the paper itself used. See _generate_reimers_long_docs for
    the length-resampled variant.

    One `random.Random` instance drives both the length draw and the character draws, advanced sequentially
    across all `count` documents.
    """
    rng = random.Random(seed)
    for i in range(count):
        length = rng.randint(REIMERS_LENGTH_MIN, REIMERS_LENGTH_MAX)
        text = "".join(rng.choices(REIMERS_ALPHABET, k=length))
        yield f"{NOISE_DOC_ID_PREFIX}{i}", text


def _generate_reimers_long_docs(
    count: int, char_counts: List[int], seed: int
) -> Iterator[Tuple[str, str]]:
    """
    Yields (doc_id, text) for `count` synthetic noise passages: the same alphabet as _generate_reimers_docs
    (uniform random lowercase a-z plus space, REIMERS_ALPHABET), but each passage's character count is
    resampled (with replacement) from char_counts -- the real relevant passages' own character counts --
    rather than the paper's own fixed [REIMERS_LENGTH_MIN, REIMERS_LENGTH_MAX] range (Appendix A), so noise
    passages here stay length-comparable to the real ones they're mixed with, the same principle "faker" uses.
    One `random.Random` instance drives both the length draw and the character draws, advanced sequentially
    across all `count` documents (same pattern as _generate_faker_docs's length_rng).
    """
    rng = random.Random(seed)
    for i in range(count):
        length = rng.choice(char_counts)
        text = "".join(rng.choices(REIMERS_ALPHABET, k=length))
        yield f"{NOISE_DOC_ID_PREFIX}{i}", text


def _excluded_query_words(source_dataset: str) -> Tuple[FrozenSet[str], FrozenSet[str]]:
    """
    The words a "reimers-no-query-words" noise passage must not contain: every word of every query of
    source_dataset (all of them, not only judged ones -- a superset is always safe), plus their Porter stems.

    Words: every maximal run of a-z letters in the lowercased query text. A noise word is itself a maximal a-z
    run (REIMERS_ALPHABET has nothing else), and any a-z-only token Elasticsearch's standard analyzer (see
    repro.lucene_bm25) or Terrier's tokenizer produces from a query is one of these runs -- so this is a superset
    of what either could ever match a noise word against (e.g. "tv's" contributes "tv" and "s"; the standard
    analyzer's own token "tv's" could never equal a noise word anyway).

    Stems: Terrier's own PorterStemmer (repro.cli.bm25's terrier-* modes stem both documents and queries with it),
    so a noise word like "pds" (stem "pd") is excluded when a query contains "pd" -- which exact-word exclusion
    alone would let through to a Terrier index.
    """
    import pyterrier as pt  # only this generator needs the JVM

    words = set()
    for query in ir_datasets.load(source_dataset).queries_iter():
        words.update(re.findall(r"[a-z]+", query.text.lower()))
    if not pt.java.started():
        pt.java.init()
    stemmer = pt.java.autoclass("org.terrier.terms.PorterStemmer")(None)
    return frozenset(words), frozenset(stemmer.stem(word) for word in words)


def _generate_reimers_no_query_words_docs(
    count: int, seed: int, excluded_words: FrozenSet[str], excluded_stems: FrozenSet[str], stats: Dict[str, int]
) -> Iterator[Tuple[str, str]]:
    """
    Yields (doc_id, text) for `count` synthetic noise passages: _generate_reimers_docs' own stream (same
    alphabet, same [REIMERS_LENGTH_MIN, REIMERS_LENGTH_MAX] length range, same seed), minus every passage
    containing a word in excluded_words or whose Porter stem is in excluded_stems (see _excluded_query_words).
    Rejection of whole passages, not replacement of single words: what's left is uniform random a-z + space text
    *conditioned on* sharing no word with any query, rather than text whose short words were systematically
    rewritten (23 of the 26 single letters are query words of beir/msmarco/dev -- replacing them would make
    single-letter words all but vanish). The conditioning favors slightly shorter passages (fewer words, fewer
    chances to hit an excluded one); generate() records the accepted passages' mean length in the manifest.

    Every accepted passage keeps its position in that stream as its id, so random-noise-doc-<i> here is
    literally random-noise-doc-<i> of a "reimers" dataset of the same seed (for i below that dataset's own noise
    count) -- the two corpora can be compared passage by passage. Ids are therefore not contiguous.

    By construction, no noise passage can score above zero against any query under Elasticsearch's default
    analyzer or Terrier with Porter stemming. Subword-based systems (SPLADE, dense models) are unaffected by the
    exclusion.

    `stats` is filled in as passages are drawn: "drawn", "accepted", "rejected_word" (contains an excluded word),
    "rejected_stem" (no excluded word, but an excluded stem) and "accepted_chars" (total length of accepted ones).
    """
    import pyterrier as pt  # _excluded_query_words already started the JVM

    stemmer = pt.java.autoclass("org.terrier.terms.PorterStemmer")(None)
    stem_cache: Dict[str, str] = {}

    def stem(word: str) -> str:
        if len(word) > _STEM_CACHE_MAX_WORD_LENGTH:
            return stemmer.stem(word)
        cached = stem_cache.get(word)
        if cached is None:
            cached = stem_cache[word] = stemmer.stem(word)
        return cached

    for key in ("drawn", "accepted", "rejected_word", "rejected_stem", "accepted_chars"):
        stats[key] = 0
    stream = _generate_reimers_docs(2**62, seed)  # unbounded: stops once `count` passages were accepted
    while stats["accepted"] < count:
        doc_id, text = next(stream)
        stats["drawn"] += 1
        words = text.split()
        if any(word in excluded_words for word in words):
            stats["rejected_word"] += 1
            continue
        if any(stem(word) in excluded_stems for word in words):
            stats["rejected_stem"] += 1
            continue
        stats["accepted"] += 1
        stats["accepted_chars"] += len(text)
        yield doc_id, text


def _generate_noise_docs(
    generator: str,
    count: int,
    lengths: Optional[List[int]],
    seed: int,
    locale: str = DEFAULT_FAKER_LOCALE,
    excluded: Optional[Tuple[FrozenSet[str], FrozenSet[str]]] = None,
    stats: Optional[Dict[str, int]] = None,
) -> Iterator[Tuple[str, str]]:
    if generator == "faker":
        return _generate_faker_docs(count, lengths, seed, locale)
    if generator == "reimers":
        return _generate_reimers_docs(count, seed)
    if generator == "reimers-long":
        return _generate_reimers_long_docs(count, lengths, seed)
    if generator == "reimers-no-query-words":
        return _generate_reimers_no_query_words_docs(count, seed, *excluded, stats)
    raise click.UsageError(
        f"Unknown --generator {generator!r} (expected one of {', '.join(GENERATORS)})."
    )


class _CountedTsvDocs(TsvDocs):
    """
    TsvDocs.docs_count() only returns a value once its (lazily built, and never built by plain sequential
    docs_iter()) docs_store index exists -- see ir_datasets.util.use_docstore. We already know the exact count
    from generation, so report it directly instead: needed by repro.dataset_utils.plan_corpora's
    Corpora.FULL fast path and repro.pooling.build_pool, both of which call dataset.docs_count() unconditionally.
    """

    def docs_count(self) -> Optional[int]:
        if self._count_hint is not None:
            return self._count_hint
        return super().docs_count()


def _write_json(path: str, data: dict) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)


def register(
    new_id: str,
    source_dataset: str,
    docs_path: str,
    num_docs: int,
    locale: Optional[str] = None,
) -> None:
    """
    Registers a materialized random-noise dataset with ir_datasets under new_id, so `ir_datasets.load(new_id)`
    -- and therefore PyTerrier's `pt.get_dataset(f"irds:{new_id}")` -- work, and every `repro` command
    (bm25/splade/dense/pool/table) can evaluate it exactly like any built-in dataset, with no code of
    their own aware that random-noise exists.

    The registered dataset reuses source_dataset's own queries and qrels unchanged (ir_datasets.datasets.base
    .Dataset resolves docs_iter()/docs_count()/... from the first constituent that has them, and
    queries_iter()/qrels_iter()/... from the next, since only the docs constituent below defines the former)
    -- only its documents (the real relevant passages plus generated noise, from docs_path) are new.

    `locale`: the Faker locale (e.g. "de_DE") noise passages were generated in, if any -- used only for the
    registered dataset's `lang` metadata (its two-letter language subtag). None (the "reimers"/"reimers-long"
    generators, or an older manifest predating --locale) keeps the previous default, "en".
    """
    if new_id in ir_datasets.registry:
        return
    source = ir_datasets.load(source_dataset)
    docs_handler = _CountedTsvDocs(
        GzipExtract(LocalDownload(docs_path)),
        count_hint=num_docs,
        namespace=new_id,
        lang=locale.split("_")[0] if locale else "en",
    )
    ir_datasets.registry.register(new_id, IrDataset(docs_handler, source))


def register_all() -> None:
    """
    Registers every already-materialized random-noise dataset found under RANDOM_NOISE_FOLDER. Called once at
    `repro` CLI startup (repro.repro), so any dataset a previous `repro random-noise` run produced is
    immediately loadable by id in every other command -- without them running `repro random-noise` themselves.

    A broken/partial directory (e.g. a manifest without its docs file) is skipped with a warning rather than
    failing CLI startup for unrelated commands.
    """
    for manifest_path in glob.glob(
        os.path.join(RANDOM_NOISE_FOLDER, "*", "*", MANIFEST_FILE)
    ):
        directory = os.path.dirname(manifest_path)
        try:
            with open(manifest_path) as f:
                manifest = json.load(f)
            register(
                manifest["dataset_id"],
                manifest["source_dataset"],
                os.path.join(directory, DOCS_FILE),
                manifest["num_docs"],
                manifest.get("locale"),
            )
        except Exception as e:
            click.echo(
                f"Warning: could not register random-noise dataset at {directory}: {e}",
                err=True,
            )


def generate(
    source_dataset: str,
    generator: str = DEFAULT_GENERATOR,
    name: Optional[str] = None,
    target_docs: int = DEFAULT_TARGET_TOTAL_DOCS,
    seed: int = DEFAULT_SEED,
    locale: str = DEFAULT_FAKER_LOCALE,
    overwrite: bool = False,
) -> Tuple[str, str]:
    """
    Materializes a random-noise dataset (paper Section 5.2, see repro.cli.random_noise): source_dataset's
    relevant passages, verbatim, plus generated noise passages (see GENERATORS), up to target_docs documents
    total -- and registers it with ir_datasets.

    Args:
        source_dataset: The ir-datasets id to draw queries, qrels and relevant passages from, e.g.
            "beir/msmarco/dev" (must already be prefetched, see slurm/prefetch.sh).
        generator: How the noise passages are generated -- "faker" (real words of `locale`), "reimers" (the
            paper's own uniform random a-z + space characters, length uniform in [REIMERS_LENGTH_MIN,
            REIMERS_LENGTH_MAX] per Appendix A), "reimers-long" (same alphabet, but length resampled from
            the real relevant passages' own character counts instead) or "reimers-no-query-words" ("reimers"
            minus every passage sharing a word with any of source_dataset's queries). See GENERATORS.
        name: The random-noise dataset's name, part of its id. Defaults to default_random_noise_name().
        target_docs: Total documents in the materialized corpus (relevant passages + noise). Must be greater
            than source_dataset's number of relevant passages.
        seed: Random seed for the noise generator (word/character selection and, for "faker"/"reimers-long",
            passage length resampling).
        locale: Faker locale the "faker" generator draws words from (e.g. "de_DE", "fr_FR", "zh_CN"; must be
            in FAKER_LOREM_LOCALES). Ignored (must stay DEFAULT_FAKER_LOCALE) for "reimers"/"reimers-long",
            neither of which has any notion of language.
        overwrite: Replace an existing random-noise dataset of the same name even if its parameters differ.

    Returns:
        (dataset id, directory).
    """
    if generator not in GENERATORS:
        raise click.UsageError(
            f"--generator must be one of {', '.join(GENERATORS)}, not {generator!r}."
        )
    if generator == "faker":
        if locale not in FAKER_LOREM_LOCALES:
            raise click.UsageError(
                f"--locale must be one of the Faker locales with their own real-word lorem list, not "
                f"{locale!r}: {', '.join(sorted(FAKER_LOREM_LOCALES))}. (Other Faker locales exist but have "
                f"no word list of their own, so they'd silently fall back to Latin lorem-ipsum placeholder "
                f"text instead of real words of the requested language.)"
            )
    elif locale != DEFAULT_FAKER_LOCALE:
        raise click.UsageError("--locale only applies to --generator faker.")

    name = name or default_random_noise_name(generator, target_docs, seed, locale)
    directory = random_noise_dir(source_dataset, name)
    new_id = dataset_id(source_dataset, name)
    manifest_path = os.path.join(directory, MANIFEST_FILE)
    docs_path = os.path.join(directory, DOCS_FILE)

    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            existing_manifest = json.load(f)
        identical = all(
            existing_manifest.get(key) == value
            for key, value in (
                ("source_dataset", source_dataset),
                ("generator", generator),
                ("target_docs", target_docs),
                ("seed", seed),
                ("locale", locale if generator == "faker" else None),
            )
        )
        if identical:
            click.echo(
                f"Random-noise dataset {new_id} already exists at {directory}, keeping it "
                f"(use --overwrite to regenerate)"
            )
            register(
                new_id,
                source_dataset,
                docs_path,
                existing_manifest["num_docs"],
                existing_manifest.get("locale"),
            )
            return new_id, directory
        if not overwrite:
            raise click.ClickException(
                f"A different random-noise dataset named {name} already exists at {directory}. Anything "
                f"evaluated on it would no longer match; pick another --name, or pass --overwrite if nothing "
                f"has used it yet."
            )

    click.echo(f"Loading relevant passages of {source_dataset}...")
    relevant = _relevant_docs(source_dataset)
    if target_docs <= len(relevant):
        raise click.UsageError(
            f"--target-docs ({target_docs}) must be greater than the {len(relevant)} relevant passages of "
            f"{source_dataset}."
        )
    noise_count = target_docs - len(relevant)
    unit = noise_length_unit(generator)
    lengths = noise_lengths(generator, [text for _, text in relevant])
    generator_label = {
        "faker": f"Faker {package_version('faker')} ({locale} lorem)",
        "reimers": "reimers (uniform a-z + space)",
        "reimers-long": "reimers-long (uniform a-z + space)",
        "reimers-no-query-words": "reimers-no-query-words (uniform a-z + space, no query words)",
    }[generator]
    excluded = None
    stats: Dict[str, int] = {}
    if generator == "reimers-no-query-words":
        click.echo(f"Collecting the words (and their Porter stems) of {source_dataset}'s queries to exclude...")
        excluded = _excluded_query_words(source_dataset)
        click.echo(f"  {len(excluded[0])} words, {len(excluded[1])} stems")
    if lengths is None:
        click.echo(
            f"Generating {noise_count} noise passages with {generator_label}, seed {seed}, length (in "
            f"{unit}) drawn uniformly from [{REIMERS_LENGTH_MIN}, {REIMERS_LENGTH_MAX}] (Reimers & Gurevych "
            f"2021, Appendix A)..."
        )
    else:
        click.echo(
            f"Generating {noise_count} noise passages with {generator_label}, seed {seed}, length (in {unit}) "
            f"resampled from {source_dataset}'s {len(lengths)} relevant passages (min {min(lengths)}, max "
            f"{max(lengths)}, mean {sum(lengths) / len(lengths):.1f})..."
        )

    os.makedirs(directory, exist_ok=True)
    if excluded is not None:
        for file_name, values in ((EXCLUDED_WORDS_FILE, excluded[0]), (EXCLUDED_STEMS_FILE, excluded[1])):
            with open(os.path.join(directory, file_name), "w") as f:
                f.write("".join(f"{value}\n" for value in sorted(values)))
    tmp_path = f"{docs_path}.tmp"
    with gzip.open(tmp_path, "wt") as f:
        for doc_id, text in relevant:
            f.write(f"{doc_id}\t{text}\n")
        for i, (doc_id, text) in enumerate(
            _generate_noise_docs(generator, noise_count, lengths, seed, locale, excluded, stats)
        ):
            f.write(f"{doc_id}\t{text}\n")
            if (i + 1) % 1_000_000 == 0:
                rejected = f" ({1 - stats['accepted'] / stats['drawn']:.1%} of drawn passages rejected)" \
                    if stats else ""
                click.echo(f"  {i + 1}/{noise_count} noise passages written{rejected}...")
    os.replace(tmp_path, docs_path)

    num_docs = len(relevant) + noise_count
    manifest = {
        "name": name,
        "dataset_id": new_id,
        "source_dataset": source_dataset,
        "generator": generator,
        "seed": seed,
        "target_docs": target_docs,
        "num_relevant_docs": len(relevant),
        "num_noise_docs": noise_count,
        "num_docs": num_docs,
        "noise_length": (
            {
                "unit": unit,
                "min": REIMERS_LENGTH_MIN,
                "max": REIMERS_LENGTH_MAX,
                "distribution": "uniform",
            }
            if lengths is None
            else {
                "unit": unit,
                "min": min(lengths),
                "max": max(lengths),
                "mean": sum(lengths) / len(lengths),
            }
        ),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if generator == "faker":
        manifest["faker_version"] = package_version("faker")
        manifest["locale"] = locale
    if excluded is not None:
        manifest["excluded_query_words"] = {
            "source": f"every query of {source_dataset}: maximal a-z runs of the lowercased text, plus their "
                      "Porter stems (Terrier's PorterStemmer)",
            "num_words": len(excluded[0]),
            "num_stems": len(excluded[1]),
            "words_file": EXCLUDED_WORDS_FILE,
            "stems_file": EXCLUDED_STEMS_FILE,
            "passages_drawn": stats["drawn"],
            "passages_rejected_by_word": stats["rejected_word"],
            "passages_rejected_by_stem_only": stats["rejected_stem"],
            "rejection_rate": 1 - stats["accepted"] / stats["drawn"],
            # vs. (REIMERS_LENGTH_MIN + REIMERS_LENGTH_MAX) / 2 = 85 for "reimers" -- see
            # _generate_reimers_no_query_words_docs on why rejection favors shorter passages.
            "accepted_mean_chars": stats["accepted_chars"] / stats["accepted"],
        }
    _write_json(manifest_path, manifest)
    click.echo(
        f"Wrote random-noise dataset {new_id} to {directory} ({num_docs} documents total)"
    )

    register(
        new_id,
        source_dataset,
        docs_path,
        num_docs,
        locale if generator == "faker" else None,
    )
    return new_id, directory
