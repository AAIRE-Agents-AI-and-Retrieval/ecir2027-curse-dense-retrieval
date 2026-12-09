from typing import Callable

import click

from repro.dataset_utils import Corpora, CorpusSubsampling


def corpus_options(command: Callable) -> Callable:
    """
    The corpus selection options every evaluation command (bm25, splade, dense) shares:
    --corpus-subsampling, --pool, --corpora and --seed. See README.md, "Corpus subsampling".
    """
    # Applied bottom-up, so that --help lists them in the order below.
    for option in reversed([
        # No fixed default: resolved per dataset by repro.dataset_utils.resolve_corpus_subsampling -- "predefined"
        # for datasets that ship their own corpora (CoRE), "random" for every other one.
        click.option("--corpus-subsampling", type=click.Choice([s.value for s in CorpusSubsampling]),
                     default=None,
                     help="How the documents of the subsampled corpora are chosen (see README.md). [default: "
                          f"{CorpusSubsampling.PREDEFINED.value} for datasets with their own corpora (CoRE), else "
                          f"{CorpusSubsampling.RANDOM.value}]"),
        click.option("--pool", default=None,
                     help="The distractor pool to build the core corpus from, as named by `repro pool`. Required "
                          "with --corpus-subsampling pooled."),
        click.option("--corpora", type=click.Choice([c.value for c in Corpora]), default=Corpora.ALL.value,
                     show_default=True,
                     help="Which corpora to evaluate: the core and subsampled corpora plus the full one, only the "
                          "subsampled ones, or only the full corpus."),
        click.option("--seed", type=int, default=42, show_default=True,
                     help="Random seed used to draw the filler documents of the subsampled corpora."),
    ]):
        command = option(command)
    return command
