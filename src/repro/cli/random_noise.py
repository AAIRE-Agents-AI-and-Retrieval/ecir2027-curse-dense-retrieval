from typing import Optional

import click

from repro.random_noise import (
    DEFAULT_FAKER_LOCALE,
    DEFAULT_GENERATOR,
    DEFAULT_SEED,
    DEFAULT_TARGET_TOTAL_DOCS,
    FAKER_LOREM_LOCALES,
    GENERATORS,
    generate,
)


@click.command(name="random-noise")
@click.argument("source_dataset", type=str)
@click.option(
    "--generator",
    type=click.Choice(GENERATORS),
    default=DEFAULT_GENERATOR,
    show_default=True,
    help='How noise passages are generated: "faker" (real words of a chosen language, Faker\'s lorem provider '
    "-- en_US by default, see --locale -- not the paper's own method, chosen for full transparency about what "
    'a noise document is), "reimers" (the paper\'s own method verbatim: uniform random lowercase a-z + space '
    "characters, no words, length uniform in [20, 150] characters per Appendix A), \"reimers-long\" (same "
    "alphabet, but each passage's length is resampled from the real relevant passages' own character counts "
    "instead of the paper's fixed range) or \"reimers-no-query-words\" (\"reimers\", minus every passage "
    "containing a word -- or a word's Porter stem -- that occurs in any of SOURCE_DATASET's queries, so no "
    "noise passage can ever share a term with a query; the excluded words are saved next to the docs file).",
)
@click.option(
    "--name",
    default=None,
    help="The random-noise dataset's name, as used in its id (random-noise/<source>/<name>). "
    "[default: <generator>[-<locale>][-<target-docs>][-seed<seed>], see "
    "repro.random_noise.default_random_noise_name]",
)
@click.option(
    "--locale",
    type=str,
    default=DEFAULT_FAKER_LOCALE,
    show_default=True,
    help="Faker locale --generator faker draws its real words from, e.g. de_DE, fr_FR, zh_CN, ja_JP, ru_RU, "
    "ar_AA -- must be one of the Faker locales with their own real-word lorem list (see "
    "repro.random_noise.FAKER_LOREM_LOCALES for the full, version-derived list; run `repro random-noise "
    "--help` to see it printed below). Other Faker locales exist but have no word list of their own and "
    "would silently fall back to Latin lorem-ipsum placeholder text, so they're rejected. Ignored (must stay "
    f"default) for --generator reimers/reimers-long, neither of which has any notion of language.\n\n"
    f"Available: {', '.join(sorted(FAKER_LOREM_LOCALES))}",
)
@click.option(
    "--target-docs",
    type=int,
    default=DEFAULT_TARGET_TOTAL_DOCS,
    show_default=True,
    help="Total documents in the materialized corpus: SOURCE_DATASET's relevant passages, plus "
    "generated noise passages up to this count.",
)
@click.option(
    "--seed",
    type=int,
    default=DEFAULT_SEED,
    show_default=True,
    help="Random seed for the noise generator (word/character selection and passage length).",
)
@click.option(
    "--overwrite",
    is_flag=True,
    default=False,
    help="Replace an existing random-noise dataset of the same name even if its parameters differ.",
)
def random_noise(
    source_dataset: str,
    generator: str,
    name: Optional[str],
    locale: str,
    target_docs: int,
    seed: int,
    overwrite: bool,
):
    """
    Materializes a random-noise dataset (Reimers & Gurevych 2021, Section 5.2): SOURCE_DATASET's relevant
    passages (real text, verbatim) plus randomly generated noise passages (--generator), up to --target-docs
    documents total. "faker" and "reimers-long" draw each passage's length from the real relevant passages'
    own length distribution (words for "faker", characters for "reimers-long"), so noise passages stay
    length-comparable to the ones they're mixed with; "reimers" instead draws each passage's length uniformly
    from [20, 150] characters, exactly as the paper's own Appendix A describes.

    The result is registered with ir_datasets as random-noise/<source_dataset>/<name> and reuses
    SOURCE_DATASET's own queries and qrels unchanged, so it can be evaluated exactly like any other dataset --
    `repro bm25 random-noise/...`, `repro dense sbert random-noise/...`, etc. -- with the same
    10k/100k/1M/10M/100M/full corpus-size sweep (repro.dataset_utils.CORPUS_SIZES) as every other dataset.
    """
    new_id, directory = generate(
        source_dataset,
        generator=generator,
        name=name,
        target_docs=target_docs,
        seed=seed,
        locale=locale,
        overwrite=overwrite,
    )
    click.echo(f"Done. Wrote {directory}. Evaluate it with, e.g.: repro bm25 {new_id}")
