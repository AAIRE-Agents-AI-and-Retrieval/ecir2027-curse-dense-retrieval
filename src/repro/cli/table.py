import os
import statistics
from collections import OrderedDict
from typing import Dict, List, NamedTuple, Optional, Sequence, Set, Tuple, Union

import click
import pandas as pd

from repro.cli.index_sizes import INDEX_SIZES_CSV_PATH
from repro.cli.significance import SIGNIFICANCE_ALPHA, load_significance
from repro.config import EVAL_METRICS, K_VALUES, RESULTS_FOLDER
from repro.energy import ENERGY_CSV_PATH
from repro.file_lock import locked as locked_file
from repro.outranking import ADDED_ABOVE_BEST_RANKED_REL
from repro.results_csv import RESULTS_CSV_PATH, locked
from repro.training_data import training_marker

# Where the LaTeX tables are written -- one full_<dataset>.tex per dataset in results.csv, overwritten on
# every `repro table` run, plus the single random-noise comparison table (see RANDOM_NOISE_TABLE_GROUPS),
# the single Random-vs-Pooled ablation-study table (see build_ablation_table) and the cost table (see
# build_cost_table).
TABLES_FOLDER = os.path.join(RESULTS_FOLDER, "tables")

# Which metrics to include, and in which order -- each becomes one column group (with one sub-column per
# dataset size) in the printed table. Every script (bm25, splade, dense) reports exactly
# repro.config.EVAL_METRICS, under the same names (str(measure), e.g. "nDCG@10", "AP", "R@1000"), so this can
# be any subset of that -- see _VALID_METRICS below. "RR@10" (mean reciprocal rank at 10) is printed as
# "MRR@10" -- see _metric_label.
METRICS = [
    "RR@10",
    "nDCG@10",
    "R@100",
]

_VALID_METRICS = {str(measure) for measure in EVAL_METRICS}

# Dense dimensionalities left out of every full_<dataset>.tex table (build_table) to keep the compression sweep
# shorter -- 128/256/768 already show the trend, 512 is dropped as redundant. Doesn't affect bm25/splade rows (empty dimensionality).
EXCLUDED_DIMENSIONALITIES = {"512"}

# Specific (dimensionality, quantization) configs left out of the same tables, on top of
# EXCLUDED_DIMENSIONALITIES above, purely to keep the sweep shorter: of the 3 dims (768/256/128) x 2
# quantizations (full precision "none"/binary) = 6 configs those leave, binarized 256 and 128 are dropped --
# full precision at all three dims plus binarized 768 (the compression sweep's two endpoints) already show the
# trend without every intermediate point. Doesn't affect the ablation table (build_ablation_table), which
# already shows only one fixed config.
EXCLUDED_CONFIGS = {("256", "binary"), ("128", "binary")}

# The random-noise comparison table's sole metric: Reimers & Gurevych (2021), Section 5.2, Table 3 -- the
# percentage of queries for which a passage added on top of the core corpus is ranked higher than the relevant
# passage (its best-ranked one, if it has several, as the paper itself reads it). Read straight from
# results.csv, where every script computes it from its own run (repro.outranking) -- the same definition for
# every row, exact rather than derived from other metrics. results.csv also holds the worst-ranked-relevant
# variant (repro.outranking.ADDED_ABOVE_WORST_RANKED_REL), not shown here.
RANDOM_NOISE_TABLE_METRIC = ADDED_ABOVE_BEST_RANKED_REL

# Noise-generation seeds the random-noise datasets were generated with (`repro random-noise --seed`): seed 42
# (repro.random_noise.DEFAULT_SEED) is the dataset id without a suffix, e.g. ".../random-noise-faker", every other
# seed carries it as a "-<seed>" suffix, e.g. ".../random-noise-faker-43" (see _seed_variants).
RANDOM_NOISE_SEEDS = (42, 43, 44)


def _seed_variants(dataset_id: str) -> Tuple[str, ...]:
    """The dataset id of every RANDOM_NOISE_SEEDS variant of a random-noise dataset, seed 42 (no suffix) first."""
    return tuple(dataset_id if seed == 42 else f"{dataset_id}-{seed}" for seed in RANDOM_NOISE_SEEDS)


# Column groups of the single random-noise comparison table (see build_random_noise_table), left to right:
# (header label, dataset ids, subsampling filter, shaded). A "\n" in the label makes a centered two-line header
# (see _multiline_header).
#
# dataset ids: one per seed of the same experiment (see _seed_variants). A group with several shows every cell as
# mean $\pm$ sample standard deviation over its seeds (see _format_mean_std); a group with one shows the plain
# value.
#
# subsampling filter: None takes every row of that dataset; a string takes only rows whose `subsampling`
# column matches it exactly; a tuple of strings takes rows matching any of them. "MS MARCO v2" is CoRE's passage
# track (core/passage, see repro.config.PREDEFINED_CORPORA): MS MARCO v2 passages with the TREC DL 2023 queries
# and judgments. Every row of it: "predefined" is its only strategy, and its full corpus (subsampling "") is the
# 100M column.
#
# shaded: painted with ABLATION_SHADE (via \rectanglecolor, see build_random_noise_table), to set the two
# groups that aren't this project's own noise experiment apart -- "Random characters" is Reimers & Gurevych's
# (2021) original setup, "MS MARCO" a real corpus -- like the ablation-study table's shaded groups.
#
# Update the dataset ids here as new random-noise datasets are generated.
RANDOM_NOISE_TABLE_GROUPS: List[
    Tuple[str, Tuple[str, ...], Optional[Union[str, Tuple[str, ...]]], bool]
] = [
    # "reimers-no-query-words": the paper's own method (Reimers & Gurevych 2021, Appendix A, 20-150 uniform a-z +
    # space characters), minus every passage sharing a word (or Porter stem) with a query -- the verbatim
    # "reimers" noise lets BM25 match short random tokens against query words, which the paper's all-zero BM25
    # row rules out (see repro.random_noise). "reimers" and "reimers-long" are no longer part of this table.
    (
        "Random characters\n(Original, filtered)",
        _seed_variants("random-noise/beir_msmarco_dev/random-noise-reimers-no-query-words"),
        None,
        True,
    ),
    (
        "Random words\n(English Lorem Ipsum)",
        _seed_variants("random-noise/beir_msmarco_dev/random-noise-faker"),
        None,
        False,
    ),
    (
        "MS MARCO v2\n(TREC DL'23)",
        ("core/passage",),
        None,
        True,
    ),
]

RANDOM_NOISE_TABLE_PATH = os.path.join(TABLES_FOLDER, "random_noise_beir_msmarco_dev.tex")

# The random-noise comparison table shows exactly one config per model -- full precision, full
# dimensionality, the same one as the ablation table (ABLATION_CONFIG) -- and no compression sweep, so it has
# no Comp./Dim./Bits columns. bm25/splade rows (empty dimensionality/quantization) are unaffected.
RANDOM_NOISE_TABLE_CONFIG: Tuple[str, str] = ("768", "none")

# Value-column spec of the random-noise table: VALUE_COLUMN_TYPE's, written out in full since NiceTabular's
# column-spec parser doesn't reliably resolve a \newcolumntype letter (see ABLATION_VALUE_COLUMN_SPEC).
# Its own, wider width (\ReproNoiseValueColWidth) rather than \ReproValueColWidth: a cell holds a mean plus its
# \pm std subscript (see _format_mean_std), set to the width of "00.0" plus a ".0" std (every std is well below 1).
RANDOM_NOISE_VALUE_COLUMN_SPEC = r">{\centering\arraybackslash}p{\ReproNoiseValueColWidth}"
#
# The std subscript is set a little smaller than a plain math subscript (\scriptstyle): scaled by STD_SCALE on
# top of it, via the \ReproStd macro (\providecommand, so \input-ing several of these files is safe; requires
# \usepackage{graphicx} for \scalebox).
STD_SCALE = 0.8
RANDOM_NOISE_VALUE_WIDTH_DEF = (
    rf"\providecommand\ReproStd[1]{{$_{{\scalebox{{{STD_SCALE}}}{{$\scriptstyle\pm #1$}}}}$}}" "\n"
    r"\ifdefined\ReproNoiseValueColWidth\else\newlength\ReproNoiseValueColWidth\fi" "\n"
    r"\settowidth\ReproNoiseValueColWidth{00.0\ReproStd{.0}}"
)

# Caption of the random-noise table -- what each cell is (RANDOM_NOISE_TABLE_METRIC) and what was added. Ends in a
# LaTeX comment (kept from the paper) on how coarse the MS MARCO v2 column is.
RANDOM_NOISE_TABLE_CAPTION = (
    r"Percentage of queries for which an added passage (random characters, random words or genuine "
    r"MS MARCO v2 passage) is scored above every relevant passage. For random characters and random words: mean "
    rf"$\pm$ std over {len(RANDOM_NOISE_SEEDS)} noise-generation seeds.%" "\n"
    r"% For MS MARCO v2 (65 queries), one query corresponds to 1.5 points." "\n"
)

# Appended to the caption of a full/combined_full table that shows compressed dense configs: what the d, q and
# compression columns and the shading (see COMPRESSED_SHADE below) mean. {max_ratio} is the table's highest
# compression label, e.g. "16$\times$".
COMPRESSION_CAPTION_NOTE = (
    r"For the dense models, $d$ is the number of dimensions, $q$ the bits per dimension, and "
    r"1$\times$--{max_ratio} the resulting index compression; compressed configurations are shaded gray"
)

# Appended to the caption of a table rendered with bold_best (see _render_full_table).
BEST_CAPTION_NOTE = "Best value per column in bold, second best underlined"

# Marks a cell whose full-corpus result differs significantly from BM25 (Terrier) (results/significance.csv, see
# repro.cli.significance), by whether it is better (True) or worse (False). \rlap, so the marker sticks out into
# the column padding instead of widening the fixed-width value column. Requires \usepackage{amssymb}.
SIGNIFICANCE_MARKERS = {
    True: r"\rlap{$^{\scriptscriptstyle\blacktriangle}$}",
    False: r"\rlap{$^{\scriptscriptstyle\blacktriangledown}$}",
}
SIGNIFICANCE_CAPTION_NOTE = (
    r"$^{\scriptscriptstyle\blacktriangle}$/$^{\scriptscriptstyle\blacktriangledown}$: significantly better/worse "
    r"than BM25 (Terrier) on the full corpus (paired $t$-test, Holm-corrected, $p < 0.05$)"
)

# How many decimal places to print each metric value with, after scaling it from a 0-1 fraction to a 0-100
# percentage (e.g. 1.0 -> "100.0").
DECIMALS = 1

# Background of every row of a compressed dense config (anything but its group's reference config, i.e. highest
# bits and, among those, highest dimensionality -- reference_per_group, see _render_full_table), from the Comp.
# column to the last value column; the Model column, which holds the rotated model name, stays white. Painted
# with nicematrix's \rectanglecolor in a \CodeBefore block, one rectangle per run of adjacent compressed rows, like
# ABLATION_SHADE (see there for why not \cellcolor), but lighter.
COMPRESSED_SHADE = "gray!10"

# Row-group order: bm25, then splade, then dense -- scripts not listed (there are none today)
# would sort after these. Within "dense" specifically, multiple models exist (sbert, jinav5, gemma, ...), so
# groups there are further ordered by DENSE_MODEL_ORDER rather than alphabetically.
SCRIPT_ORDER = ["bm25", "splade", "dense"]

# Row-group label per script -- "dense" and "bm25" are the only scripts with more than one model (see
# BM25_TABLE_LABELS/DENSE_MODEL_LABELS below), so they're the only ones where the model name affects the label;
# splade has exactly one model (a checkpoint pinned in cli/splade.py), so a fixed name is
# clearer than printing the raw checkpoint id.
SCRIPT_LABELS = {"splade": "SPLADE v3"}

# A parenthesized config annotation next to a plain-size model name (e.g. the "(Terrier)" after BM25, or
# build_ablation_table's "(d=768)" after SBERT) is set 3 LaTeX size steps below whatever the ambient font
# size is (\normalsize -> \small -> \footnotesize -> \scriptsize), per explicit request.
ANNOTATION_FONT_SIZE = r"\scriptsize"

# The only bm25 --modes shown by build_table (full_<dataset>.tex) and build_random_noise_table, top to bottom, as
# two rows of one BM25 block (no \midrule between them, see _is_bm25_pair): "BM25 (Terrier)" is terrier-anserini
# (this project's usual reproducibility baseline), the second row carries no "BM25" of its own -- it's the
# second line of the pair. Other modes present in results.csv are not shown.
BM25_TABLE_LABELS = {
    "terrier-anserini": f"BM25 {{{ANNOTATION_FONT_SIZE} (Terrier)}}",
    "elasticsearch": f"{{{ANNOTATION_FONT_SIZE} (Elasticsearch)}}",
}

# Label of the elasticsearch row when it has no terrier-anserini row above it (nothing run there yet): it then
# needs its own "BM25", not being the second line of a pair.
BM25_ELASTICSEARCH_STANDALONE_LABEL = f"BM25 {{{ANNOTATION_FONT_SIZE} (Elasticsearch)}}"

# Corpus sizes the random-noise comparison table shows as columns of every column group -- a subset of
# dataset_utils.CORPUS_SIZES, excluding the smallest (10k) tier, each column group's own core corpus (e.g.
# Faker's bare 7,433 relevant-passage corpus, where nothing is added yet) and the full corpus. A column group
# missing a given size (nothing run there yet) shows "--" for it.
RANDOM_NOISE_TABLE_SIZES = [100_000, 1_000_000, 10_000_000, 100_000_000]

# Row order of bm25 --mode rows within the "bm25" row group (see _row_group_sort_key): terrier-anserini above
# elasticsearch (BM25_TABLE_LABELS' modes). A mode missing from this list sorts after all of them,
# alphabetically among any others in the same situation.
BM25_MODE_ORDER = list(BM25_TABLE_LABELS)

# Display label per dense model id (repro.cli.dense's MODELS), so raw ids never show up in a table.
DENSE_MODEL_LABELS = {"sbert": "SBERT", "jinav5": "Jina v5", "gemma": "Gemma"}

# Row order of dense models within the "dense" row group (see _row_group_sort_key) -- fixed rather than
# alphabetical (which would put "gemma" first), since SBERT is the reference model of this project's write-up
# and Jina v5/Gemma are the two comparison points after it. A model not listed here (shouldn't happen -- every
# id in repro.cli.dense's MODELS is above) sorts after all three, alphabetically among themselves.
DENSE_MODEL_ORDER = ["sbert", "gemma", "jinav5"]

# Dense models whose compression sweep the full tables (build_table, build_combined_full_table) leave out: just
# their reference (full precision, full dimensionality) config, as a single row labeled with its dimensionality
# (e.g. "SBERT (d=768)", like the random-noise and ablation tables' dense rows).
COLLAPSED_DENSE_MODELS = {"sbert"}

# Width of the blank spacer column between B (bits) and the first value column of build_table's full_<dataset>.tex
# tables (the ablation and random-noise tables use HALF_SPACER_COLUMN_SPEC instead) -- just a visual gap, always empty.
SPACER_COLUMN_SPEC = "p{2mm}"

# The four leading columns of the full tables: Model, Comp. (compression ratio, no header of its own), D
# (dimensionality) and B (bits per dimension). Comp./D/B values are set in \scriptsize and these columns are
# narrower than default (less inter-column padding via @{...}, and only \ReproNameGap between a rotated dense
# model name and its compression ratios) -- their headers are \multicolumn cells (_header_cell), which keep the
# normal size.
#
# \ReproNameGap is a LaTeX length so it can be tuned in the document itself: NAME_GAP_DEF only defines it (with a
# default of NAME_GAP_DEFAULT) if it isn't defined yet, so a \newlength\ReproNameGap\setlength\ReproNameGap{...}
# before the first \input of a table -- or a \setlength\ReproNameGap{...} anywhere after it -- wins.
NAME_GAP_DEFAULT = "10pt"
NAME_GAP_DEF = (
    r"\ifdefined\ReproNameGap\else\newlength\ReproNameGap"
    rf"\setlength\ReproNameGap{{{NAME_GAP_DEFAULT}}}\fi"
)
_NAME_GAP = r"@{\hspace{\ReproNameGap}}"
_CONFIG_GAP = r"@{\hspace{3pt}}"
LEADING_COLUMNS_SPEC = (
    "l" + _NAME_GAP + r">{\scriptsize}r" + _CONFIG_GAP + r">{\scriptsize}r" + _CONFIG_GAP + r">{\scriptsize}r"
)
# \multicolumn specs of the Model (spanning Model and Comp.), D and B header cells: the same inter-column gaps as
# LEADING_COLUMNS_SPEC -- a plain {c} would put back the default \tabcolsep on both sides and widen the columns.
LEADING_HEADER_SPECS = ("c" + _CONFIG_GAP, "@{}c" + _CONFIG_GAP, "@{}c")

# The blank spacer before each column group of the ablation and random-noise tables is split in two half-width
# columns, so that the half next to a shaded group can be shaded along with it (see _shading_rectangles) and
# the other half stay white. Each half is written `@{}p{1mm + \tabcolsep}@{}` -- half the p{2mm} spacer's
# 2mm text width, plus one \tabcolsep instead of the usual two (one on each side) of column padding -- so the
# two halves together take exactly as much room as the single SPACER_COLUMN_SPEC column did.
HALF_SPACER_COLUMN_SPEC = r"@{}p{\ReproHalfSpacerWidth}@{}"
HALF_SPACER_WIDTH_DEF = (
    r"\ifdefined\ReproHalfSpacerWidth\else\newlength\ReproHalfSpacerWidth\fi" "\n"
    r"\setlength\ReproHalfSpacerWidth{1mm}" "\n"
    r"\addtolength\ReproHalfSpacerWidth{\tabcolsep}"
)

# Column type for every data ("value") column across all three tables: fixed-width and centered, sized to fit
# the widest string these tables ever display ("100M", the largest corpus-size header) -- rather than each
# column's own default "c" width, which LaTeX sizes independently per column, so a wide "100M" header would
# otherwise widen only its own column, leaving it misaligned against a narrower neighbor like "22.9". The width
# is computed once via \settowidth into a \newlength register -- not via the calc package's \widthof used
# directly inside a column preamble (p{\widthof{...}}), which is invalid there ("Package calc Error: \widthof
# invalid at this point") in both plain tabular and NiceTabular: calc's expandable \widthof machinery doesn't
# survive array/tabular's own restricted preamble-parsing pass. \ifdefined-guards the \newlength specifically
# (the one part that isn't safe to repeat) so \input-ing more than one of these .tex files into the same
# document doesn't redefine it; \settowidth and \newcolumntype are always safe to repeat. Requires
# \usepackage{array} (for the >{...} column modifier) -- \usepackage{calc} is no longer needed.
VALUE_COLUMN_TYPE = "V"
VALUE_COLUMN_TYPE_DEF = (
    r"\ifdefined\ReproValueColWidth\else\newlength\ReproValueColWidth\fi" "\n"
    r"\settowidth\ReproValueColWidth{100M}" "\n"
    r"\newcolumntype{V}{>{\centering\arraybackslash}p{\ReproValueColWidth}}"
)
# VALUE_COLUMN_TYPE written out in full, for the NiceTabular of the full tables (see _render_full_table).
VALUE_COLUMN_SPEC = r">{\centering\arraybackslash}p{\ReproValueColWidth}"

# Bits per dimension of dense.py's compression methods (repro.compression_registry): full (float) precision is
# reported as 16 bits (fp16), binary quantization as 1 bit.
QUANTIZATION_BITS = {"none": 16, "binary": 1}


def _script_rank(script: str) -> int:
    return SCRIPT_ORDER.index(script) if script in SCRIPT_ORDER else len(SCRIPT_ORDER)


def _row_group_sort_key(group: Tuple[str, str]) -> Tuple[int, int, str]:
    """
    Sort key for row_groups (build_table, build_random_noise_table and build_ablation_table): by SCRIPT_ORDER
    first, then -- for "dense"/"bm25" specifically, the only scripts with more than one model -- by
    DENSE_MODEL_ORDER/BM25_MODE_ORDER rather than alphabetically (a model missing from the relevant order list
    sorts after every listed one, alphabetically among any others in the same situation).
    """
    script, model = group
    if script == "dense" and model in DENSE_MODEL_ORDER:
        return (_script_rank(script), DENSE_MODEL_ORDER.index(model), "")
    if script == "bm25" and model in BM25_MODE_ORDER:
        return (_script_rank(script), BM25_MODE_ORDER.index(model), "")
    return (_script_rank(script), len(DENSE_MODEL_ORDER), model)


def _model_label(script: str, model: str) -> str:
    if script == "dense":
        return DENSE_MODEL_LABELS.get(model, model)
    if script == "bm25":
        return BM25_TABLE_LABELS.get(model, "BM25")
    return SCRIPT_LABELS.get(script, script)


def _is_bm25_pair(group: Tuple[str, str], next_group: Tuple[str, str]) -> bool:
    """Whether two adjacent row groups are both bm25 modes -- shown as one block, with no \\midrule between."""
    return group[0] == "bm25" and next_group[0] == "bm25"


def _dim_value(dimensionality: str) -> int:
    return int(dimensionality) if dimensionality else -1


def _dim_label(dimensionality: str) -> str:
    return dimensionality if dimensionality else "--"


def _bits_value(quantization: str) -> int:
    return QUANTIZATION_BITS.get(quantization, -1)


def _bits_label(quantization: str) -> str:
    if not quantization:
        return "--"
    value = _bits_value(quantization)
    return str(value) if value >= 0 else quantization


def _compression_ratio(
    reference: Tuple[str, str], config: Tuple[str, str]
) -> Optional[float]:
    """
    How many times smaller a (dimensionality, quantization) config is than the reference (full precision, full
    dimensionality) one, in bits per document (dimensionality * bits per dimension) -- e.g. 2.0 for half the
    dimensionality at the same bits, 16.0 for the same dimensionality binarized (16 bits -> 1 bit). None if
    either config has no defined bits or dimensionality (bm25/splade have neither).
    """
    ref_bits, ref_dim = _bits_value(reference[1]), _dim_value(reference[0])
    bits, dim = _bits_value(config[1]), _dim_value(config[0])
    if ref_bits <= 0 or ref_dim <= 0 or bits <= 0 or dim <= 0:
        return None
    return (ref_bits * ref_dim) / (bits * dim)


def _compression_label(ratio: Optional[float]) -> str:
    if ratio is None:
        return "--"
    text = f"{ratio:.2f}".rstrip("0").rstrip(".")
    return f"{text}$\\times$"


# The three dataset-size column groups every metric is split into, left to right: one column per
# random-subsampled size, then one column per pooled-subsampled size, then the full corpus (see "Corpus
# subsampling" in README.md) -- regardless of which pool a "pooled" size was drawn from (subsampling label
# "pooled-<pool_name>"), since a dataset rarely evaluates more than one pool at once.
SIZE_CATEGORY_ORDER = ["Random", "Pooled", "Full"]


def _size_category(subsampling: str) -> str:
    if not subsampling:
        return "Full"
    # "predefined" (CoRE, see repro.config.PREDEFINED_CORPORA) counts as Pooled too: its core corpus is relevant
    # documents plus pooled distractors as well, just pooled from TREC runs rather than by `repro pool`.
    return "Random" if subsampling == "random" else "Pooled"


# Compact corpus-size label used by every table's size columns: "10k"/"1M"/"1B" for sizes that divide evenly;
# for one that doesn't (e.g. a full corpus's exact document count, 8,841,823), rounds to one decimal place in
# the largest applicable unit instead ("8.8M") rather than printing it out in full -- a trailing ".0" is
# dropped ("12M", not "12.0M"), matching _compression_label's rounding style. Falls back to the comma-grouped
# form only below 1,000 (e.g. a small core corpus's exact relevant-passage count, "283").
def _compact_size(corpus_size: int) -> str:
    for suffix, size in (("B", 1_000_000_000), ("M", 1_000_000), ("k", 1_000)):
        if corpus_size % size == 0:
            return f"{corpus_size // size}{suffix}"
    for suffix, size in (("B", 1_000_000_000), ("M", 1_000_000), ("k", 1_000)):
        if corpus_size >= size:
            rounded = f"{corpus_size / size:.1f}".rstrip("0").rstrip(".")
            return f"{rounded}{suffix}"
    return f"{corpus_size:,}"


def _header_cell(label: str, span: int = 1, multirow: int = 1, spec: str = "c") -> str:
    """
    A header cell forced to center alignment (\\multicolumn{{1}}{{c}}{{...}}) regardless of the column's own
    alignment (Comp./D/B are right-aligned and \\scriptsize for their data rows, see LEADING_COLUMNS_SPEC) --
    optionally also spanning `span` columns and/or \\multirow-ing down `multirow` header rows. `spec` overrides
    the \\multicolumn's column spec (see LEADING_HEADER_SPECS).
    """
    content = f"\\multirow{{{multirow}}}{{*}}{{{label}}}" if multirow > 1 else label
    return f"\\multicolumn{{{span}}}{{{spec}}}{{{content}}}"


def _raw_value(row: Optional[pd.Series], metric: str) -> Optional[float]:
    value = "" if row is None else row.get(metric, "")
    return None if value == "" or pd.isna(value) else float(value)


def _format_value(value: Optional[float]) -> str:
    return "--" if value is None else f"{value * 100:.{DECIMALS}f}"


def _format_mean_std(values: Sequence[float], with_std: bool) -> str:
    r"""
    One random-noise table cell: the mean of `values` (one per seed that has a result), followed by its sample
    standard deviation (statistics.stdev, n - 1 in the denominator) as a small "\ReproStd{...}" subscript when
    with_std, both scaled to percent with DECIMALS decimal places. "--" if there are no values at all.

    The std drops its leading zero to stay narrow ("\ReproStd{.1}", not "\ReproStd{0.1}").

    A single value can't have a sample std. It gets "\ReproStd{.0}" iff it is exactly 0.0 -- a cell that stays at
    0.0 regardless of the seed, so it wasn't re-run with the other seeds (BM25 on reimers-no-query-words, which
    no noise passage can outrank by construction) -- and no subscript at all otherwise.
    """
    if not values:
        return "--"
    mean = statistics.fmean(values)
    text = f"{mean * 100:.{DECIMALS}f}"
    if not with_std:
        return text
    if len(values) >= 2:
        std = statistics.stdev(values)
    elif mean == 0.0:
        std = 0.0
    else:
        return text
    std_text = f"{std * 100:.{DECIMALS}f}"
    if std_text.startswith("0."):
        std_text = std_text[1:]
    return f"{text}\\ReproStd{{{std_text}}}"


def _bold_value(text: str) -> str:
    r"""
    A _format_value cell in bold -- "100.0" as "\textbf{100.}", since a bold "100.0" is wider than the value
    columns (VALUE_COLUMN_TYPE, sized to "100M").
    """
    return f"\\textbf{{{'100.' if text == '100.0' else text}}}"


def _underlined_value(text: str) -> str:
    r"""A _format_value cell underlined (the second-best value of its column, see _render_full_table)."""
    return f"\\underline{{{text}}}"


def _metric_label(metric: str) -> str:
    return f"M{metric}" if metric.startswith("RR@") else metric


def _load_results() -> pd.DataFrame:
    # Guarded by the same lock save_result()/result_exists() use (repro.results_csv.locked) -- `repro table`
    # is typically run while bm25/splade/dense Slurm jobs are still writing results.csv, and reading
    # it unguarded risks a half-written file.
    with locked():
        return pd.read_csv(RESULTS_CSV_PATH, dtype=str, keep_default_na=False)


def _multirow_cells(labels: List[str]) -> List[str]:
    """
    One LaTeX cell per label: the first of a run of identical adjacent labels becomes a \\multirow spanning the
    whole run (just the plain label if the run is a single row), every other row in that run becomes blank --
    so identical adjacent values merge into one visually centered cell instead of repeating.
    """
    cells = []
    i = 0
    while i < len(labels):
        j = i
        while j < len(labels) and labels[j] == labels[i]:
            j += 1
        span = j - i
        cells.append(
            f"\\multirow{{{span}}}{{*}}{{{labels[i]}}}" if span > 1 else labels[i]
        )
        cells += [""] * (span - 1)
        i = j
    return cells


def _row_group_model_cells(
    group: Tuple[str, str], configs: List[Tuple[str, str]], label: Optional[str] = None, marker: str = ""
) -> List[str]:
    r"""
    One Model-column cell per config in `configs`. A single-config group (bm25/splade -- no
    compression sweep) returns just [label]; the caller renders that row's Model/Comp./D/B as one
    \multicolumn{4}{l}{label} cell instead of four separate ones (see build_table/build_random_noise_table's
    row loop). A multi-config group (a dense compression sweep) \multirow-merges the label down all of its
    rows and rotates it 90 degrees (\rotatebox, requires \usepackage{graphicx}) so a long model name doesn't
    widen the column across the whole sweep. `label` overrides _model_label's. `marker` is appended to the label
    (see repro.training_data).
    """
    label = (label or _model_label(*group)) + marker
    if len(configs) == 1:
        return [label]
    return _multirow_cells([f"\\rotatebox[origin=c]{{90}}{{{label}}}"] * len(configs))


class _FullTableData(NamedTuple):
    """One dataset's share of a full table (build_table, build_combined_full_table) -- see _full_table_data."""

    dataset: str
    # (subsampling, corpus size) of every size column, left to right.
    sizes: List[Tuple[str, int]]
    # How many of `sizes` fall into each SIZE_CATEGORY_ORDER category, in that order.
    size_columns_per_category: Dict[str, int]
    # Every (dimensionality, quantization) config present per (script, model) row group, unsorted.
    configs_per_group: Dict[Tuple[str, str], List[Tuple[str, str]]]
    # The results.csv row of every (script, model, dimensionality, quantization, size) cell.
    cells: Dict[Tuple[str, str, str, str, Tuple[str, int]], pd.Series]
    # Whether Random-subsampled rows were dropped in favor of Pooled ones (see build_table's docstring).
    random_dropped: bool
    # Whether its subsampled sizes are the dataset's own predefined corpora (CoRE).
    predefined: bool


def _full_table_data(
    df: pd.DataFrame,
    dataset: str,
    *,
    include_random_category: bool,
    include_groups: Optional[Set[Tuple[str, str]]],
    size_labels: Optional[Sequence[str]],
) -> _FullTableData:
    """The rows, size columns and configs of one dataset of a full table -- see build_table's docstring."""
    mask = (df["dataset"] == dataset) & ~df["dimensionality"].isin(EXCLUDED_DIMENSIONALITIES)
    mask &= ~pd.Series(
        list(zip(df["dimensionality"], df["quantization"])), index=df.index
    ).isin(EXCLUDED_CONFIGS)
    # Only drop Random-subsampled rows if this dataset also has a Pooled alternative to fall back on --
    # e.g. a random-noise/... dataset (repro.random_noise) has no "pooled" strategy at all, Random is the only
    # way it's ever subsampled, so dropping it here would leave that dataset's own full_<dataset>.tex with
    # nothing but its single full-corpus column.
    has_pooled_alternative = df.loc[mask, "subsampling"].str.startswith("pooled").any()
    random_dropped = not include_random_category and has_pooled_alternative
    if random_dropped:
        mask &= df["subsampling"] != "random"
    rows = df[mask].copy()
    if include_groups is not None:
        rows = rows[[(s, m) in include_groups for s, m in zip(rows["script"], rows["model"])]]
    # Only BM25_TABLE_LABELS' bm25 modes.
    rows = rows[(rows["script"] != "bm25") | rows["model"].isin(BM25_TABLE_LABELS)]
    rows["_size_key"] = list(zip(rows["subsampling"], rows["corpus_size"].astype(int)))

    sizes: List[Tuple[str, int]] = sorted(
        OrderedDict.fromkeys(rows["_size_key"]),
        key=lambda s: (SIZE_CATEGORY_ORDER.index(_size_category(s[0])), s[1]),
    )
    # Drop each subsampled category's own core-corpus column (its smallest size -- CorpusPlan always evaluates
    # it first) -- "Full" is excluded, since it's never padded with filler and has only the one size to begin
    # with (dropping it would remove the category entirely).
    for category in ("Random", "Pooled"):
        cat_sizes = [s for s in sizes if _size_category(s[0]) == category]
        if cat_sizes:
            core = min(cat_sizes, key=lambda s: s[1])
            sizes = [s for s in sizes if s != core]

    if size_labels is not None:
        wanted = {size_label.lower() for size_label in size_labels}
        available = [_compact_size(size) for _, size in sizes]
        sizes = [s for s in sizes if _compact_size(s[1]).lower() in wanted]
        if not sizes:
            raise click.UsageError(
                f"None of --sizes {','.join(size_labels)} is a column of {dataset}'s table "
                f"(available: {', '.join(OrderedDict.fromkeys(available))})."
            )

    size_columns_per_category: Dict[str, int] = OrderedDict()
    for subsampling, _ in sizes:
        category = _size_category(subsampling)
        size_columns_per_category[category] = (
            size_columns_per_category.get(category, 0) + 1
        )

    configs_per_group: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    cells: Dict[Tuple[str, str, str, str, Tuple[str, int]], pd.Series] = {}
    for _, row in rows.iterrows():
        group = (row["script"], row["model"])
        config = (row["dimensionality"], row["quantization"])
        configs_per_group.setdefault(group, [])
        if config not in configs_per_group[group]:
            configs_per_group[group].append(config)
        cells[(*group, *config, row["_size_key"])] = row

    return _FullTableData(
        dataset=dataset,
        sizes=sizes,
        size_columns_per_category=size_columns_per_category,
        configs_per_group=configs_per_group,
        cells=cells,
        random_dropped=random_dropped,
        predefined=bool((rows["subsampling"] == "predefined").any()),
    )


def build_table(
    df: pd.DataFrame,
    dataset: str,
    metrics: List[str],
    *,
    include_random_category: bool = False,
    show_size_category_header: bool = False,
    include_groups: Optional[Set[Tuple[str, str]]] = None,
    caption: Optional[str] = None,
    label: Optional[str] = None,
    size_labels: Optional[Sequence[str]] = None,
) -> str:
    r"""
    Builds a LaTeX table (booktabs + multirow + xcolor + array + graphicx) of results/results.csv for
    one dataset: metrics as column groups (skipped as its own header row when there's only one -- see
    _render_full_table), each split into dataset-size sub-groups (one fixed-width VALUE_COLUMN_TYPE
    column per corpus size within a sub-group, see SIZE_CATEGORY_ORDER), with an empty SPACER_COLUMN_SPEC-wide
    spacer column between the leading columns and the first metric, and another between every pair of adjacent
    metric column groups; models as row groups (one sub-row per (dimensionality, bits) configuration, ordered by
    increasing compression level -- see _compression_ratio -- with adjacent identical compression levels merged
    via multirow and rotated 90 degrees, see _row_group_model_cells; a single-config group -- bm25/splade,
    and the COLLAPSED_DENSE_MODELS -- collapses its Model/Comp./D/B into one cell instead), in row-group order
    _row_group_sort_key (SCRIPT_ORDER, then DENSE_MODEL_ORDER within "dense"). Every row of a compressed dense
    config (anything but its group's full-precision, full-dimensionality reference) is shaded gray (see
    COMPRESSED_SHADE). A nicematrix NiceTabular, to be input with \inputwidenicetable. Requires
    \usepackage{booktabs}, \usepackage{multirow}, \usepackage[table]{xcolor}, \usepackage{array},
    \usepackage{graphicx} and \usepackage{nicematrix}.

    By default (the full_<dataset>.tex tables, see the `table` command below) this drops Random-subsampled rows
    (include_random_category=False -- Random vs. Pooled is what the ablation-study table is for, see
    build_ablation_table) and the Random/Pooled/Full sub-group header row (show_size_category_header=False --
    with Random gone there's nothing left worth distinguishing there). Random rows are only actually dropped
    when this dataset also has a Pooled alternative to fall back on, though: a random-noise/... dataset
    (repro.random_noise) has no "pooled" strategy at all, so dropping its only strategy there would leave
    nothing but a single full-corpus column. Either flag can be turned back on for a table that does want the
    Random/Pooled distinction (see build_ablation_table). Regardless of either flag, every subsampled category
    still shown (Random and/or Pooled, never Full) has its own core-corpus column dropped (e.g. 71,764 for
    MS MARCO Dev's Pooled category, 7,433 for its Random one -- always that category's smallest size, since
    CorpusPlan evaluates it first) -- redundant with README.md's "Corpus subsampling" description of it as a
    starting point, not a size worth its own column -- and every size's label is _compact_size's abbreviated
    form (e.g. "8.8M" for a full corpus of 8,841,823 documents).

    include_groups, if given, keeps only these (script, model) row groups instead of every one present in
    results.csv for this dataset.

    size_labels, if given, keeps only the size columns whose _compact_size label is one of these (compared
    case-insensitively, e.g. "10k", "1M", "8.8M"), after the core-corpus columns are dropped -- see the `table`
    command's --sizes. Raises click.UsageError if none of them is a column of this table.

    caption/label override the default caption ("Results on <dataset>", plus a note that subsampled sizes come
    from pooled subsampling when include_random_category is False) and \label{tab:results-<dataset>}.
    """
    _check_metrics(metrics)
    data = _full_table_data(
        df,
        dataset,
        include_random_category=include_random_category,
        include_groups=include_groups,
        size_labels=size_labels,
    )
    if caption is None:
        caption = f"Results on {dataset.replace('_', chr(92) + '_')}"
        if data.random_dropped:
            caption += " (results for subsampled index sizes were obtained through pooled corpus subsampling)"
        elif data.predefined:
            caption += " (subsampled index sizes are the dataset's own predefined corpora)"
    if label is None:
        label = f"tab:results-{dataset.replace('/', '-')}"
    return _render_full_table(
        [data], None, metrics, caption=caption, label=label, show_size_category_header=show_size_category_header
    )


# The combined_full table (build_combined_full_table): the full tables of several datasets side by side, as
# (header label, dataset id, size columns), left to right -- every metric column group of the first dataset, then
# every one of the next. CoRE's two tracks share their queries' origin (MS MARCO v2, TREC DL 2023) and predefined
# corpus sizes, so they read best next to each other. Size columns: each dataset's own default subset, as
# _compact_size labels (like --sizes, which overrides them for every dataset) -- 10x steps apart, ending at each
# track's largest corpus (CoRE document has no 100M).
COMBINED_FULL_TABLE_DATASETS: List[Tuple[str, str, List[str]]] = [
    ("CoRE Passage", "core/passage", ["10k", "1M", "100M"]),
    ("CoRE Document", "core/document", ["10k", "1M", "10M"]),
]

# Metric column groups of the combined_full table, per dataset, unless --metrics is given.
COMBINED_FULL_TABLE_METRICS = ["nDCG@10", "R@100", "R@1000"]

COMBINED_FULL_TABLE_PATH = os.path.join(TABLES_FOLDER, "combined_full_core.tex")

# The combined_full table's name for its datasets in the training-data notes of its caption
# (repro.training_data.TABLE_MARKERS), and what follows those notes: a pointer to the paper's discussion of them.
COMBINED_FULL_TABLE_COLLECTION = "CoRE"
COMBINED_FULL_TABLE_MARKER_REFERENCE = r" (Section~\ref{sec:limitations})"

# The first sentence of the combined_full table's caption (the compression and training-data notes follow it), as in
# the paper: the second dataset's label shortened to "Document".
COMBINED_FULL_TABLE_CAPTION = "Results on CoRE Passage (left) and Document (right)"


def build_combined_full_table(
    df: pd.DataFrame,
    datasets: List[Tuple[str, str, List[str]]],
    metrics: List[str],
    *,
    size_labels: Optional[Sequence[str]] = None,
) -> str:
    r"""
    Builds the combined_full table: build_table's full table for every (label, dataset, sizes) in `datasets`,
    joined side by side into one -- the same rows (the union of every dataset's row groups and configs, "--" where
    a dataset has no result) and, left to right, each dataset's metric column groups under an extra top header row
    with its label. Same packages as build_table. Each dataset shows its own `sizes` columns, or size_labels (as in
    build_table) for every dataset if given -- an error if a dataset has none of them. The best value of every
    column is set in bold (see _render_full_table's bold_best).
    """
    _check_metrics(metrics)
    data = [
        _full_table_data(
            df,
            dataset,
            include_random_category=False,
            include_groups=None,
            size_labels=size_labels if size_labels is not None else sizes,
        )
        for _, dataset, sizes in datasets
    ]
    labels = [dataset_label for dataset_label, _, _ in datasets]
    caption = COMBINED_FULL_TABLE_CAPTION
    if any(d.random_dropped for d in data):
        caption += "; results for subsampled index sizes were obtained through pooled corpus subsampling"
    label = "tab:results-combined-" + "-".join(dataset.replace("/", "-") for _, dataset, _ in datasets)
    return _render_full_table(
        data, labels, metrics, caption=caption, label=label, show_size_category_header=False,
        collection=COMBINED_FULL_TABLE_COLLECTION, marker_reference=COMBINED_FULL_TABLE_MARKER_REFERENCE,
        bold_best=True, significance=load_significance(),
    )


def _check_metrics(metrics: List[str]) -> None:
    unknown_metrics = [m for m in metrics if m not in _VALID_METRICS]
    if unknown_metrics:
        raise click.UsageError(
            f"Unknown metric(s) (not in repro.config.EVAL_METRICS): {', '.join(unknown_metrics)}"
        )


def _render_full_table(
    data: List[_FullTableData],
    dataset_labels: Optional[List[str]],
    metrics: List[str],
    *,
    caption: str,
    label: str,
    show_size_category_header: bool,
    collection: str = "this dataset",
    marker_reference: str = "",
    bold_best: bool = False,
    significance: Optional[pd.DataFrame] = None,
) -> str:
    r"""
    The LaTeX of a full table (see build_table's docstring) over one or more datasets' _FullTableData, side by
    side: every metric column group of data[0], then of data[1], etc., each group preceded by a spacer column.
    dataset_labels, if given (one per dataset), adds a top header row naming each dataset over its column groups.
    Row groups and their configs are the union over all datasets. `collection` names the datasets in the caption's
    training-data notes (repro.training_data.TABLE_MARKERS), `marker_reference` is appended after those notes.
    bold_best sets the highest value of every value column in bold -- every row that ties with it at the printed
    precision, too (see _bold_value).
    """
    row_groups: List[Tuple[str, str]] = sorted(
        OrderedDict.fromkeys(group for d in data for group in d.configs_per_group),
        key=_row_group_sort_key,
    )
    configs_per_group: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    for d in data:
        for group, configs in d.configs_per_group.items():
            merged = configs_per_group.setdefault(group, [])
            merged += [config for config in configs if config not in merged]
    # The reference (full precision, full dimensionality) config of each group -- highest bits, and among
    # those the highest dimensionality -- found before sorting, since sorting reorders by compression level
    # instead (which puts the reference, at 1.00x, last rather than first).
    reference_per_group = {
        group: max(configs, key=lambda c: (_bits_value(c[1]), _dim_value(c[0])))
        for group, configs in configs_per_group.items()
    }
    for group, configs in configs_per_group.items():
        reference = reference_per_group[group]
        if group[0] == "dense" and group[1] in COLLAPSED_DENSE_MODELS:
            configs[:] = [reference]
        configs.sort(key=lambda c: _compression_ratio(reference, c) or 0)
    max_ratio = max(
        (_compression_ratio(reference_per_group[group], c) or 0 for group, configs in configs_per_group.items()
         for c in configs),
        default=0,
    )
    if max_ratio > 1:
        caption += ". " + COMPRESSION_CAPTION_NOTE.format(max_ratio=_compression_label(max_ratio))
    if bold_best:
        caption += ". " + BEST_CAPTION_NOTE

    # Whether each significant (dataset, corpus size, script, model, dimensionality, quantization, metric) cell is
    # better (True) or worse (False) than the baseline -- see repro.cli.significance.
    significant: Dict[Tuple, bool] = {}
    if significance is not None:
        for _, row in significance.iterrows():
            if float(row["p_holm"]) < SIGNIFICANCE_ALPHA:
                key = (row["dataset"], int(row["corpus_size"]), row["script"], row["model"],
                       row["dimensionality"], row["quantization"], row["metric"])
                significant[key] = float(row["mean"]) > float(row["baseline_mean"])
    shown = {d.dataset for d in data}
    if significance is not None and set(significance["dataset"]) & shown:
        caption += ". " + SIGNIFICANCE_CAPTION_NOTE

    # Models trained on (data related to) a dataset, i.e. not zero-shot -- see repro.training_data. Across
    # several datasets: every distinct marker, in dataset order.
    markers = {
        group: [training_marker(*group, d.dataset) for d in data] for group in row_groups
    }
    marker_notes = list(
        OrderedDict.fromkeys(
            (marker, note.replace("{collection}", collection))
            for group_markers in markers.values() for marker, note in group_markers if note
        )
    )
    if marker_notes:
        # Each note starts with its marker; the first one starts a sentence, so its text is capitalized.
        marker, note = marker_notes[0]
        notes = [marker + note[len(marker)].upper() + note[len(marker) + 1:]]
        notes += [note for _, note in marker_notes[1:]]
        caption += ". " + "; ".join(notes) + marker_reference
    caption += "."

    # One column block per (dataset, metric), left to right, each preceded by a SPACER_COLUMN_SPEC-wide blank
    # column -- on top of VALUE_COLUMN_TYPE's fixed column width, this is what keeps a wide metric group from
    # visually running into its neighbor.
    blocks = [(d, metric) for d in data for metric in metrics]
    # Written out in full rather than as the VALUE_COLUMN_TYPE letter: NiceTabular's column-spec parser doesn't
    # reliably resolve a \newcolumntype letter (see ABLATION_VALUE_COLUMN_SPEC).
    value_columns_spec = "".join(SPACER_COLUMN_SPEC + VALUE_COLUMN_SPEC * len(d.sizes) for d, _ in blocks)
    column_count = 4 + sum(1 + len(d.sizes) for d, _ in blocks)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        VALUE_COLUMN_TYPE_DEF,
        NAME_GAP_DEF,
        r"\begin{NiceTabular}{" + LEADING_COLUMNS_SPEC + value_columns_spec + "}",
        r"\CodeBefore",
        # COMPRESSED_SHADE rectangles go here, once the rows are known (see below).
        r"\Body",
        r"\toprule",
    ]
    code_before_index = lines.index(r"\CodeBefore") + 1

    # Up to four header rows: the dataset label (only with dataset_labels), the metric name (skipped when
    # there's only one metric -- nothing to tell apart), then its Random/Pooled/Full sub-groups (skipped unless
    # show_size_category_header; only the ones actually present, when shown), then one corpus size per column
    # (always shown). Model/D/B span however many rows end up printed, via \multirow; Model spans the Comp.
    # column too (whose own header would be blank anyway -- the column still holds compression-ratio values), so
    # the "Model" header doesn't widen the narrow column of rotated dense model names. The 5th column is an empty
    # spacer between B and the metric columns -- blank in every row, same as the spacer before every other
    # column block.
    show_dataset_header = dataset_labels is not None
    show_metric_header = len(metrics) > 1
    header_row_count = 1 + int(show_dataset_header) + int(show_metric_header) + int(show_size_category_header)
    model_spec, dim_spec, bits_spec = LEADING_HEADER_SPECS
    leading_headers = [
        _header_cell("Model", span=2, multirow=header_row_count, spec=model_spec),
        _header_cell("$d$", multirow=header_row_count, spec=dim_spec),
        _header_cell("$q$", multirow=header_row_count, spec=bits_spec),
        "",
    ]

    dataset_row_cells: List[str] = []
    dataset_cmidrules: List[str] = []
    metric_row_cells: List[str] = []
    metric_cmidrules: List[str] = []
    category_row_cells: List[str] = []
    category_cmidrules: List[str] = []
    size_row_cells: List[str] = []

    col = 4  # the last leading column (B)
    for data_index, d in enumerate(data):
        span = len(d.sizes)
        if show_dataset_header:
            # Spans every metric column group of this dataset, plus the spacers between them.
            dataset_span = len(metrics) * span + len(metrics) - 1
            if data_index > 0:
                dataset_row_cells.append("")
            dataset_row_cells.append(_header_cell(dataset_labels[data_index], span=dataset_span))
            dataset_cmidrules.append(f"\\cmidrule(lr){{{col + 2}-{col + 1 + dataset_span}}}")
        for metric_index, metric in enumerate(metrics):
            # The spacer column before this block -- the first block's is part of leading_headers already.
            col += 1
            if data_index > 0 or metric_index > 0:
                if show_metric_header:
                    metric_row_cells.append("")
                if show_size_category_header:
                    category_row_cells.append("")
                size_row_cells.append("")
            start = col + 1

            if show_metric_header:
                metric_row_cells.append(_header_cell(_metric_label(metric), span=span))
                metric_cmidrules.append(f"\\cmidrule(lr){{{start}-{start + span - 1}}}")

            category_col = start
            for category, count in d.size_columns_per_category.items():
                if show_size_category_header:
                    category_row_cells.append(_header_cell(category, span=count))
                    category_cmidrules.append(
                        f"\\cmidrule(lr){{{category_col}-{category_col + count - 1}}}"
                    )
                category_col += count

            size_row_cells += [_header_cell(_compact_size(corpus_size)) for _, corpus_size in d.sizes]
            col += span

    header_rows = []
    if show_dataset_header:
        header_rows.append((dataset_row_cells, dataset_cmidrules))
    if show_metric_header:
        header_rows.append((metric_row_cells, metric_cmidrules))
    if show_size_category_header:
        header_rows.append((category_row_cells, category_cmidrules))
    header_rows.append((size_row_cells, []))

    for i, (row_cells, cmidrules) in enumerate(header_rows):
        prefix = leading_headers if i == 0 else ["", "", "", "", ""]
        lines.append(" & ".join(prefix + row_cells) + r" \\")
        if cmidrules:
            lines.append("".join(cmidrules))
    lines.append(r"\midrule")

    # The highest and second-highest printed value of every value column (by block index and size), for bold_best.
    best_per_column: Dict[Tuple[int, Tuple[str, int]], float] = {}
    second_best_per_column: Dict[Tuple[int, Tuple[str, int]], float] = {}
    if bold_best:
        for block_index, (d, metric) in enumerate(blocks):
            for size_key in d.sizes:
                printed = [
                    float(_format_value(value))
                    for group in row_groups for config in configs_per_group[group]
                    if (value := _raw_value(d.cells.get((*group, *config, size_key)), metric)) is not None
                ]
                distinct = sorted(set(printed), reverse=True)
                if distinct:
                    best_per_column[(block_index, size_key)] = distinct[0]
                if len(distinct) > 1:
                    second_best_per_column[(block_index, size_key)] = distinct[1]

    # NiceTabular row (1-indexed, header rows included) of every compressed dense config, for COMPRESSED_SHADE.
    row_number = len(header_rows)
    compressed_rows: List[int] = []

    for group_index, group in enumerate(row_groups):
        configs = configs_per_group[group]
        reference = reference_per_group[group]
        standalone_es = group == ("bm25", "elasticsearch") and ("bm25", "terrier-anserini") not in row_groups
        if standalone_es:
            group_label = BM25_ELASTICSEARCH_STANDALONE_LABEL
        elif group[0] == "dense" and len(configs) == 1:
            # A lone dense config (COLLAPSED_DENSE_MODELS) is called out by its dimensionality in the label, like
            # the random-noise and ablation tables' dense rows, since it has no D/B cells of its own.
            group_label = f"{_model_label(*group)} {{{ANNOTATION_FONT_SIZE} (d={reference[0]})}}"
        else:
            group_label = None
        marker = "".join(OrderedDict.fromkeys(m for m, _ in markers[group] if m))
        model_cells = _row_group_model_cells(group, configs, group_label, marker)
        comp_cells = _multirow_cells(
            [_compression_label(_compression_ratio(reference, c)) for c in configs]
        )
        dim_cells = [_dim_label(dim) for dim, _ in configs]
        bits_cells = [_bits_label(quantization) for _, quantization in configs]

        for i, (dim, quantization) in enumerate(configs):
            config = (dim, quantization)
            row_number += 1
            if group[0] == "dense" and config != reference:
                compressed_rows.append(row_number)
            if len(configs) == 1:
                # Spans the spacer column after B too, so a label wider than Model/Comp./D/B together (e.g.
                # "SBERT (d=768)") spills into the spacer instead of widening the B column.
                row_cells = [f"\\multicolumn{{5}}{{l}}{{{model_cells[i]}}}"]
            else:
                row_cells = [model_cells[i], comp_cells[i], dim_cells[i], bits_cells[i], ""]
            for block_index, (d, metric) in enumerate(blocks):
                if block_index > 0:
                    row_cells.append("")
                for size_key in d.sizes:
                    value = _raw_value(d.cells.get((*group, *config, size_key)), metric)
                    cell = _format_value(value)
                    if value is not None and float(cell) == best_per_column.get((block_index, size_key)):
                        cell = _bold_value(cell)
                    elif value is not None and float(cell) == second_best_per_column.get((block_index, size_key)):
                        cell = _underlined_value(cell)
                    better = significant.get((d.dataset, size_key[1], *group, *config, metric))
                    if better is not None:
                        cell += SIGNIFICANCE_MARKERS[better]
                    row_cells.append(cell)
            lines.append(" & ".join(row_cells) + r" \\")
        # No \midrule between the two bm25 rows -- they read as one block.
        if group_index < len(row_groups) - 1 and not _is_bm25_pair(group, row_groups[group_index + 1]):
            lines.append(r"\midrule")

    # One rectangle per run of adjacent compressed rows, from the Comp. column (2) to the last column.
    runs: List[List[int]] = []
    for row in compressed_rows:
        if runs and runs[-1][1] == row - 1:
            runs[-1][1] = row
        else:
            runs.append([row, row])
    lines[code_before_index:code_before_index] = [
        f"\\rectanglecolor{{{COMPRESSED_SHADE}}}{{{first}-2}}{{{last}-{column_count}}}" for first, last in runs
    ]

    lines += [
        r"\bottomrule",
        r"\end{NiceTabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


# The ablation-study table's fixed dataset and metric: it exists specifically to compare Random vs. Pooled
# corpus subsampling (see README.md's "Corpus subsampling") side by side, which build_table's
# own full_<dataset>.tex default no longer shows (see build_table's docstring) -- MRR@10 (RR@10, printed
# "MRR@10" by _metric_label) on MS MARCO Dev v1 is the standard single-metric read of that comparison.
ABLATION_DATASET = "beir/msmarco/dev"
ABLATION_METRIC = "RR@10"

# Only BM25 (no compression axis) and SBERT -- enough to show the Random-vs-Pooled gap for both a lexical and a
# dense retriever side by side, without repeating build_table's full every-dense-model sweep. "elasticsearch" (not
# either Terrier mode): explicit request -- unlike the Full/random-noise tables, which show several modes as their
# own row (see build_table/build_random_noise_table), this table keeps a single BM25 row, labeled by ABLATION_BM25_LABELS.
ABLATION_GROUPS: Set[Tuple[str, str]] = {("bm25", "elasticsearch"), ("dense", "sbert")}

# Row label of the ablation table's bm25 row, by --mode (engine only, no k1/b, like the random-noise table's).
ABLATION_BM25_LABELS = {"elasticsearch": f"BM25 {{{ANNOTATION_FONT_SIZE} (Elasticsearch)}}"}

# SBERT at a single, fixed config -- full precision, full dimensionality -- since this table is about the
# Random-vs-Pooled subsampling gap, not compression: no Dim./Comp./Bits columns and no compression sweep, so
# both rows print their model name plainly and horizontally, exactly one line each (see build_ablation_table).
ABLATION_CONFIG: Tuple[str, str] = ("768", "none")

# Very light gray background for the Random and Full column groups, to set them apart from Pooled (the
# strategy this project argues for) like build_table's COMPRESSED_SHADE, but darker. Painted as two solid rectangles via
# nicematrix's \rectanglecolor (see build_ablation_table's \CodeBefore block) rather than per-cell \cellcolor or
# a \columncolor on the column type: both of the latter leave thin white gaps where a booktabs \midrule/
# \cmidrule crosses a colored cell (the rule is drawn over the color, but not quite flush with the cell's own
# background edges), which is the exact problem nicematrix's rectangle coloring is designed to not have --
# it paints behind everything, rules included, so the color stays visually continuous top to bottom.
ABLATION_SHADE = "gray!20"
ABLATION_SHADED_CATEGORIES = {"Random", "Full"}

# Value-column width/spec local to the ablation table: like VALUE_COLUMN_TYPE, but "slightly wider" (2mm of
# padding beyond the same \settowidth{100M} base -- see VALUE_COLUMN_TYPE_DEF's comment for why \widthof isn't
# used directly here either) per explicit request -- every category uses this same width; only the
# ABLATION_SHADE background (painted separately, see above) differs between them. The spec is written out in
# full at each column rather than behind a \newcolumntype letter (contrast VALUE_COLUMN_TYPE): NiceTabular's
# own column-spec parser doesn't reliably resolve a \newcolumntype-defined letter ("Bad column type"), whereas
# plain array-package >{...}p{...} column syntax, inlined directly, is what it's actually built to understand.
ABLATION_VALUE_COLUMN_WIDTH_DEF = (
    r"\ifdefined\ReproAblationColWidth\else\newlength\ReproAblationColWidth\fi" "\n"
    r"\settowidth\ReproAblationColWidth{100M}" "\n"
    r"\addtolength\ReproAblationColWidth{2mm}"
)
ABLATION_VALUE_COLUMN_SPEC = r">{\centering\arraybackslash}p{\ReproAblationColWidth}"

ABLATION_TABLE_PATH = os.path.join(TABLES_FOLDER, "ablation_beir_msmarco_dev.tex")

ABLATION_CAPTION = (
    r"Random vs.\ pooled corpus subsampling on MRR@10 (in \%) for MS MARCO v1. Rows marked \emph{original} are "
    r"taken from Table~1 of the original study~\cite{Reimers2021}."
)

# Reimers & Gurevych (2021), Table 1: MRR@10 (x100) per ABLATION_GROUPS row group and (size category, corpus size),
# shown as a small "original" row under that row group's own -- Elasticsearch BM25, and their DistilRoBERTa
# bi-encoder trained with hard negatives at 768 dimensions (the SBERT model this project evaluates). They only
# subsampled at random, so a Pooled cell shows "--".
# Our own values are printed with as many decimal places as these (ABLATION_DECIMALS), so both rows read alike.
ABLATION_DECIMALS = 2
ABLATION_ORIGINAL_LABEL = rf"\quad{{{ANNOTATION_FONT_SIZE}\emph{{original}}}}"
ABLATION_ORIGINAL_RESULTS: Dict[Tuple[str, str], Dict[Tuple[str, int], str]] = {
    ("bm25", "elasticsearch"): {
        ("Random", 10_000): "79.93", ("Random", 100_000): "63.88", ("Random", 1_000_000): "40.14",
        ("Full", 8_841_823): "17.56",
    },
    ("dense", "sbert"): {
        ("Random", 10_000): "91.48", ("Random", 100_000): "79.42", ("Random", 1_000_000): "56.05",
        ("Full", 8_841_823): "28.55",
    },
}


def _grouped_column_layout(
    counts: List[int], value_spec: str
) -> Tuple[str, List[Tuple[int, int]]]:
    """
    The NiceTabular column spec of a Model column followed, for each column group, by its two half-width
    spacer columns (HALF_SPACER_COLUMN_SPEC) and its `count` value columns, and finally by a single half-width
    spacer column after the last group (the counterpart of the shaded half before the first group); plus each group's (start column,
    end column) of value columns, 1-indexed over the final table.
    """
    spec = "l"
    group_columns: List[Tuple[int, int]] = []
    col = 1
    for count in counts:
        spec += HALF_SPACER_COLUMN_SPEC * 2 + value_spec * count
        col += 2
        group_columns.append((col + 1, col + count))
        col += count
    spec += HALF_SPACER_COLUMN_SPEC  # trailing gray half spacer, mirroring the shaded half before the first group
    return spec, group_columns


def _shading_rectangles(
    shaded: List[bool], group_columns: List[Tuple[int, int]], last_row: int
) -> List[str]:
    r"""
    One \rectanglecolor{ABLATION_SHADE} per shaded column group, for a \CodeBefore block, spanning from row 1
    to `last_row`: its value columns plus the half spacer column on each side of it (the right half of the
    spacer before it, the left half of the spacer after it -- the trailing one, for the last group) -- the
    other half of each neighboring spacer stays white.
    """
    return [
        f"\\rectanglecolor{{{ABLATION_SHADE}}}{{1-{start - 1}}}"
        f"{{{last_row}-{end + 1}}}"
        for (start, end), is_shaded in zip(group_columns, shaded)
        if is_shaded
    ]


def build_ablation_table(df: pd.DataFrame) -> str:
    r"""
    Builds the ablation-study table comparing Random vs. Pooled vs. Full corpus subsampling on ABLATION_METRIC,
    for ABLATION_DATASET, BM25 and SBERT only (ABLATION_GROUPS) -- SBERT fixed to its single ABLATION_CONFIG
    row, so both rows print their model name plainly, horizontally, with no Dim./Comp./Bits columns and no
    compression-drop shading (there's nothing to compare a lone config against). This is a bespoke
    implementation rather than a build_table call: unlike build_table's layout, a spacer (two HALF_SPACER_COLUMN_SPEC columns)
    column separates each size-category column group from its neighbor -- not just once, before the first one
    -- and the table is a nicematrix NiceTabular rather than a plain tabular, so the Random/Full groups' light
    ABLATION_SHADE background (see its comment) can be painted as continuous rectangles via \rectanglecolor in
    a \CodeBefore block, addressed by (row, column) position -- row 1 is the category header row, row 2 the
    size header row, and each row after that is one row_groups row, in order, each followed by its row of
    Reimers & Gurevych's (2021) own results if it has one (ABLATION_ORIGINAL_RESULTS). Each category's own core-corpus
    column is still dropped and every size's label still abbreviated, the same rules build_table applies (see
    its docstring). Requires \usepackage{booktabs}, \usepackage[table]{xcolor}, \usepackage{array} and
    \usepackage{nicematrix}.
    """
    rows = df[df["dataset"] == ABLATION_DATASET]
    rows = rows[[(s, m) in ABLATION_GROUPS for s, m in zip(rows["script"], rows["model"])]]
    rows = rows[
        [
            (d == "" and q == "") or (d, q) == ABLATION_CONFIG
            for d, q in zip(rows["dimensionality"], rows["quantization"])
        ]
    ]

    sizes: List[Tuple[str, int]] = sorted(
        {(row["subsampling"], int(row["corpus_size"])) for _, row in rows.iterrows()},
        key=lambda s: (SIZE_CATEGORY_ORDER.index(_size_category(s[0])), s[1]),
    )
    # Drop each subsampled category's own core-corpus column, same rule as build_table (see its docstring) --
    # "Full" is excluded, since it has only the one size to begin with.
    for category in ("Random", "Pooled"):
        cat_sizes = [s for s in sizes if _size_category(s[0]) == category]
        if cat_sizes:
            core = min(cat_sizes, key=lambda s: s[1])
            sizes = [s for s in sizes if s != core]

    size_columns_per_category: Dict[str, int] = OrderedDict()
    for subsampling, _ in sizes:
        category = _size_category(subsampling)
        size_columns_per_category[category] = size_columns_per_category.get(category, 0) + 1
    categories = list(size_columns_per_category)

    row_groups: List[Tuple[str, str]] = sorted(
        OrderedDict.fromkeys(zip(rows["script"], rows["model"])), key=_row_group_sort_key
    )
    cells: Dict[Tuple[str, str, str, int], pd.Series] = {
        (row["script"], row["model"], row["subsampling"], int(row["corpus_size"])): row
        for _, row in rows.iterrows()
    }

    caption = ABLATION_CAPTION
    tabular_spec, group_columns = _grouped_column_layout(
        [size_columns_per_category[category] for category in categories], ABLATION_VALUE_COLUMN_SPEC
    )
    category_columns = dict(zip(categories, group_columns))

    shading = _shading_rectangles(
        [category in ABLATION_SHADED_CATEGORIES for category in categories],
        group_columns,
        2 + len(row_groups) + sum(group in ABLATION_ORIGINAL_RESULTS for group in row_groups),
    )

    lines = [
        r"\begin{table}[h]",  # [h]: placed by hand in the paper, right after the ablation text
        r"\centering",
        f"\\caption{{{caption}}}",
        r"\label{tab:ablation-random-vs-pooled-msmarco-dev}",
        ABLATION_VALUE_COLUMN_WIDTH_DEF,
        HALF_SPACER_WIDTH_DEF,
        r"\begin{NiceTabular}{" + tabular_spec + "}",
        r"\CodeBefore",
        *shading,
        r"\Body",
        r"\toprule",
    ]

    # Two header rows: the Random/Pooled/Full category (each preceded by its own spacer column, unlike
    # build_table's single spacer before the whole value-column block), then each category's own corpus sizes.
    # No metric-name row -- there's only one metric, see build_table's docstring for why that row is skipped in
    # that case; the same reasoning applies here. Model spans both rows via \multirow.
    category_row = [_header_cell("Model", multirow=2)]
    category_cmidrules = []
    size_row = [""]
    for category in categories:
        category_row += ["", ""]
        size_row += ["", ""]
        start, end = category_columns[category]
        category_row.append(_header_cell(category, span=end - start + 1))
        category_cmidrules.append(f"\\cmidrule(lr){{{start}-{end}}}")
        size_row += [
            _header_cell(_compact_size(corpus_size))
            for subsampling, corpus_size in sizes
            if _size_category(subsampling) == category
        ]

    category_row.append("")
    size_row.append("")
    lines.append(" & ".join(category_row) + r" \\")
    lines.append("".join(category_cmidrules))
    lines.append(" & ".join(size_row) + r" \\")
    lines.append(r"\midrule")

    for group_index, group in enumerate(row_groups):
        script, model = group
        label = ABLATION_BM25_LABELS[model] if script == "bm25" else _model_label(script, model)
        if script == "dense":
            # SBERT is otherwise unlabeled by its fixed ABLATION_CONFIG dimensionality here (unlike
            # build_table's own Dim. column, which this bespoke table doesn't have) -- called out the same way
            # the BM25 label calls out its engine, so the config a lone SBERT row was computed at isn't implicit.
            label += f" {{{ANNOTATION_FONT_SIZE} (d={ABLATION_CONFIG[0]})}}"
        row_cells = [label]
        for category in categories:
            row_cells += ["", ""]
            for subsampling, corpus_size in sizes:
                if _size_category(subsampling) != category:
                    continue
                value = _raw_value(cells.get((script, model, subsampling, corpus_size)), ABLATION_METRIC)
                row_cells.append("--" if value is None else f"{value * 100:.{ABLATION_DECIMALS}f}")
        row_cells.append("")
        lines.append(" & ".join(row_cells) + r" \\")
        original = ABLATION_ORIGINAL_RESULTS.get(group)
        if original is not None:
            row_cells = [ABLATION_ORIGINAL_LABEL]
            for category in categories:
                row_cells += ["", ""]
                row_cells += [
                    f"{{{ANNOTATION_FONT_SIZE} {original.get((category, corpus_size), '--')}}}"
                    for subsampling, corpus_size in sizes
                    if _size_category(subsampling) == category
                ]
            row_cells.append("")
            lines.append(" & ".join(row_cells) + r" \\")
        if group_index < len(row_groups) - 1:
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{NiceTabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


# The cost table (Section 5 of the paper, see README.md "Measuring energy"): per row, the
# full-corpus index size, the energy to build that index and its effectiveness, for every (label, dataset) column
# group, left to right.
COST_TABLE_DATASETS: List[Tuple[str, str]] = [
    ("CoRE Passage", "core/passage"),
    ("CoRE Document", "core/document"),
]
COST_TABLE_METRICS = ["nDCG@10", "R@1000"]

# The rows of the cost table, top to bottom, as (script, model, dimensionality, quantization). Rows of the same
# (script, model) form one block -- only its first row names the model, the others show just their dense config
# -- and blocks are separated by a \midrule, except between the two bm25 modes (see _is_bm25_pair). Every dense
# model at its reference config, since the energy to build differs per model, and the compression sweep for
# Gemma only: the index size of a config is the same for every model (all have d=768).
COST_TABLE_ROWS: List[Tuple[str, str, str, str]] = [
    ("bm25", "terrier-anserini", "", ""),
    ("bm25", "elasticsearch", "", ""),
    ("splade", "naver/splade-v3", "", ""),
    ("dense", "sbert", "768", "none"),
    ("dense", "gemma", "768", "none"),
    ("dense", "gemma", "128", "none"),
    ("dense", "gemma", "768", "binary"),
    ("dense", "jinav5", "768", "none"),
]

# The system label of a sparse (script, model) in results/index_sizes.csv (repro.cli.index_sizes.INDEX_LAYOUTS),
# whose retrieval_bytes is the size shown. Dense sizes aren't read from there: they are analytic anyway
# (num_docs x dim x bits / 8, as in repro.cli.index_sizes), and index_sizes.csv only has the models whose
# embeddings existed when it was last run.
COST_TABLE_INDEX_SIZE_SYSTEMS = {
    ("bm25", "terrier-anserini"): "bm25 (Terrier)",
    ("bm25", "elasticsearch"): "bm25 (Elasticsearch)",
    ("splade", "naver/splade-v3"): "splade",
}

# The energy.csv phases that make up building an index (see README.md, "Measuring energy"), each with the
# column it is normalized by when extrapolated from a sample.
COST_TABLE_BUILD_PHASES = {"encode": "docs_encoded", "index": "num_docs"}

COST_TABLE_CAPTION = (
    r"Index size (GB), energy to build the index (kWh), and effectiveness (\%) on the largest CoRE corpora. "
    r"Inverted indexes are measured on disk. The size of a dense index follows from the number of documents, the "
    r"number of dimensions~$d$, and the bits per dimension; its energy is that of encoding, shared by all "
    r"configurations of a model"
)

# Like VALUE_COLUMN_TYPE, a fixed, centered width for every value column, but sized to the widest metric header
# ("nDCG@10"), which here sits above a single column instead of spanning several.
COST_VALUE_COLUMN_WIDTH_DEF = (
    r"\ifdefined\ReproCostColWidth\else\newlength\ReproCostColWidth\fi" "\n"
    r"\settowidth\ReproCostColWidth{nDCG@10}"
)
COST_VALUE_COLUMN_SPEC = r">{\centering\arraybackslash}p{\ReproCostColWidth}"

COST_TABLE_PATH = os.path.join(TABLES_FOLDER, "cost_core.tex")


def _load_csv(path: str) -> pd.DataFrame:
    with locked_file(path):
        return pd.read_csv(path, dtype=str, keep_default_na=False)


def _build_energy_j(energy: pd.DataFrame, script: str, model: str, dataset: str, num_docs: int) -> Optional[float]:
    """
    The energy (J) to build the full-corpus index of (script, model) on dataset: the sum of its
    COST_TABLE_BUILD_PHASES. Each phase is taken from the full corpus if a row covers all num_docs documents
    (e.g. BM25 indexed with `repro energy-bench --sample-docs 0`), else extrapolated linearly from the largest
    `repro energy-bench` sample (subsampling "sample_seed<seed>"). A full-corpus row that covers only part of the
    corpus (an encoding resumed from earlier chunks) is never used. None if no phase has a usable row.
    """
    rows = energy[
        (energy["script"] == script) & (energy["model"] == model) & (energy["dataset"] == dataset)
        & (energy["dimensionality"] == "") & (energy["quantization"] == "")
    ]
    total, found = 0.0, False
    for phase, docs_column in COST_TABLE_BUILD_PHASES.items():
        phase_rows = rows[(rows["phase"] == phase) & (rows[docs_column] != "") & (rows["total_energy_j"] != "")]
        full = phase_rows[(phase_rows["subsampling"] == "") & (phase_rows[docs_column].astype(int) == num_docs)]
        samples = phase_rows[phase_rows["subsampling"].str.startswith("sample_seed")]
        if not full.empty:
            total += float(full["total_energy_j"].iloc[0])
        elif not samples.empty:
            sample = samples.loc[samples[docs_column].astype(int).idxmax()]
            total += float(sample["total_energy_j"]) * num_docs / int(sample[docs_column])
        else:
            continue
        found = True
    return total if found else None


def _index_bytes(
    index_sizes: pd.DataFrame, script: str, model: str, dim: str, quantization: str, dataset: str, num_docs: int
) -> Optional[float]:
    """The full-corpus index size in bytes: see COST_TABLE_INDEX_SIZE_SYSTEMS. None if it wasn't measured."""
    if script == "dense":
        return num_docs * int(dim) * QUANTIZATION_BITS[quantization] / 8
    system = COST_TABLE_INDEX_SIZE_SYSTEMS.get((script, model))
    rows = index_sizes[(index_sizes["dataset"] == dataset) & (index_sizes["system"] == system)]
    return float(rows["retrieval_bytes"].iloc[0]) if not rows.empty else None


def _format_gb(value: Optional[float]) -> str:
    return "--" if value is None else f"{value / 1e9:.1f}"


def _format_kwh(value: Optional[float]) -> str:
    """kWh from J, with one decimal place -- or two below 1 kWh, where one would leave BM25 at 0.0 or 0.1."""
    if value is None:
        return "--"
    kwh = value / 3.6e6
    return f"{kwh:.2f}" if kwh < 1 else f"{kwh:.1f}"


def build_cost_table(
    df: pd.DataFrame, energy: pd.DataFrame, index_sizes: pd.DataFrame
) -> str:
    r"""
    Builds the cost table: for every COST_TABLE_ROWS row and COST_TABLE_DATASETS dataset, the full-corpus index
    size (_index_bytes, in GB), the energy to build it (_build_energy_j, in kWh, from results/energy.csv) and the
    COST_TABLE_METRICS on the full corpus (from results.csv). Model column as in the other tables: BM25's two
    modes as one block, a dense model's first row named, followed by its config in ANNOTATION_FONT_SIZE, its other
    rows by their config alone. Unlike the effectiveness tables, no training-data markers (repro.training_data):
    this table is about cost, and the combined_full table already marks which results aren't zero-shot. A blank
    SPACER_COLUMN_SPEC column separates the Model column from the first column group and each group from the next.
    A plain tabular, so it can be \input with \inputwidetable. Requires \usepackage{booktabs},
    \usepackage{multirow} and \usepackage{array}.
    """
    num_docs_per_dataset = {}
    for _, dataset in COST_TABLE_DATASETS:
        full_rows = df[(df["dataset"] == dataset) & (df["subsampling"] == "")]
        if full_rows.empty:
            raise click.UsageError(f"No full-corpus results for {dataset!r} in {RESULTS_CSV_PATH}.")
        num_docs_per_dataset[dataset] = int(full_rows["corpus_size"].astype(int).max())
    cells: Dict[Tuple[str, str, str, str, str], pd.Series] = {
        (row["script"], row["model"], row["dimensionality"], row["quantization"], row["dataset"]): row
        for _, row in df[df["subsampling"] == ""].iterrows()
        if int(row["corpus_size"]) == num_docs_per_dataset.get(row["dataset"])
    }

    caption = COST_TABLE_CAPTION + "."

    columns_per_group = 2 + len(COST_TABLE_METRICS)
    tabular_spec = "l" + "".join(
        SPACER_COLUMN_SPEC + COST_VALUE_COLUMN_SPEC * columns_per_group for _ in COST_TABLE_DATASETS
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        r"\label{tab:cost}",
        COST_VALUE_COLUMN_WIDTH_DEF,
        r"\begin{tabular}{" + tabular_spec + "}",
        r"\toprule",
    ]

    # Two header rows: each dataset label with its full corpus size, then the column names. Column 1 is Model,
    # each group is preceded by its spacer column.
    dataset_cells = [_header_cell("Model", multirow=2)]
    column_cells = [""]
    cmidrules = []
    col = 1
    for label, dataset in COST_TABLE_DATASETS:
        col += 1
        dataset_cells += ["", _header_cell(f"{label} ({_compact_size(num_docs_per_dataset[dataset])})",
                                           span=columns_per_group)]
        column_cells += ["", *(_header_cell(name) for name in ["GB", "kWh", *map(_metric_label, COST_TABLE_METRICS)])]
        cmidrules.append(f"\\cmidrule(lr){{{col + 1}-{col + columns_per_group}}}")
        col += columns_per_group
    lines += [" & ".join(dataset_cells) + r" \\", "".join(cmidrules), " & ".join(column_cells) + r" \\", r"\midrule"]

    for row_index, (script, model, dim, quantization) in enumerate(COST_TABLE_ROWS):
        group = (script, model)
        config = (
            f"{{{ANNOTATION_FONT_SIZE} ($d = {dim}$, {QUANTIZATION_BITS[quantization]} bit)}}" if dim else ""
        )
        previous = COST_TABLE_ROWS[row_index - 1][:2] if row_index > 0 else None
        if previous is not None and previous != group and not _is_bm25_pair(previous, group):
            lines.append(r"\midrule")
        if previous == group:
            label = config
        else:
            label = BM25_TABLE_LABELS[model] if script == "bm25" else _model_label(*group)
            label += f" {config}" if config else ""

        row_cells = [label]
        for _, dataset in COST_TABLE_DATASETS:
            num_docs = num_docs_per_dataset[dataset]
            row = cells.get((script, model, dim, quantization, dataset))
            row_cells += [
                "",
                _format_gb(_index_bytes(index_sizes, script, model, dim, quantization, dataset, num_docs)),
                _format_kwh(_build_energy_j(energy, script, model, dataset, num_docs)),
                *(_format_value(_raw_value(row, metric)) for metric in COST_TABLE_METRICS),
            ]
        lines.append(" & ".join(row_cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def _dataset_filename(dataset: str) -> str:
    return dataset.replace("/", "_")


def _multiline_header(label: str) -> str:
    r"""
    A header label with an embedded "\n" becomes a centered two-line \shortstack (e.g. "Random characters\n
    (original paper)" -> "\shortstack{Random characters\\(original paper)}"); a plain label is returned
    unchanged.
    """
    lines = label.split("\n")
    if len(lines) == 1:
        return label
    return "\\shortstack{" + r"\\".join(lines) + "}"


def build_random_noise_table(
    df: pd.DataFrame,
    groups: List[Tuple[str, str, Optional[Union[str, Tuple[str, ...]]], bool]],
) -> str:
    r"""
    Builds the random-noise comparison table: one column group per (label, dataset id, subsampling filter,
    shaded) in `groups`, each split into RANDOM_NOISE_TABLE_SIZES' size columns (compact form, e.g. "1M" --
    see _compact_size; a size missing from a group shows "--"), with a spacer (two
    HALF_SPACER_COLUMN_SPEC columns, the one next to a shaded group shaded with it) before every group. Like build_ablation_table, this is a nicematrix NiceTabular with two header rows (the
    group labels -- a "\n" in one makes it a two-line \shortstack, see _multiline_header -- then the corpus
    sizes), no Comp./Dim./Bits columns, one row per model, and each shaded group painted with ABLATION_SHADE
    via \rectanglecolor in a \CodeBefore block (see build_ablation_table's docstring for why). Rows: bm25 (only
    BM25_TABLE_LABELS' modes), splade, and every dense model at its single
    RANDOM_NOISE_TABLE_CONFIG, in _row_group_sort_key order; bm25 and the dense models are shown even with no
    data yet ("--").
    Every cell is RANDOM_NOISE_TABLE_METRIC (see its comment), read straight from results.csv: for a group with
    several seeds (dataset ids), the mean and sample std over the seeds that have a result (see _format_mean_std);
    a cell missing some of its group's seeds is reported on the terminal.
    Requires \usepackage{booktabs}, \usepackage[table]{xcolor},
    \usepackage{array}, \usepackage{multirow}, \usepackage{graphicx} and \usepackage{nicematrix}.
    """
    group_rows = []
    for _, datasets, subsampling, _ in groups:
        rows = df[df["dataset"].isin(datasets)]
        if subsampling is not None:
            allowed = (subsampling,) if isinstance(subsampling, str) else subsampling
            rows = rows[rows["subsampling"].isin(allowed)]
        # A boolean Series mask (not a list of bools): a group with no rows at all (e.g. a dataset not run yet)
        # must stay an empty frame with its columns, which a plain empty list would not.
        is_config = pd.Series(
            [
                (d == "" and q == "") or (d, q) == RANDOM_NOISE_TABLE_CONFIG
                for d, q in zip(rows["dimensionality"], rows["quantization"])
            ],
            index=rows.index,
            dtype=bool,
        )
        rows = rows[is_config]
        rows = rows[(rows["script"] != "bm25") | (rows["model"].isin(BM25_TABLE_LABELS))]
        group_rows.append(rows)

    # Every dense model and the shown bm25 modes always get a row, even with no results anywhere yet ("--").
    always_shown = [("bm25", m) for m in BM25_TABLE_LABELS] + [
        ("dense", m) for m in DENSE_MODEL_ORDER
    ]
    row_groups: List[Tuple[str, str]] = sorted(
        OrderedDict.fromkeys(
            always_shown + [pair for rows in group_rows for pair in zip(rows["script"], rows["model"])]
        ),
        key=_row_group_sort_key,
    )
    # Per cell, the metric value of every seed (dataset id) of its group that has one.
    cells: Dict[Tuple[str, str, int, int], List[float]] = {}
    for col_index, rows in enumerate(group_rows):
        for _, row in rows.iterrows():
            value = _raw_value(row, RANDOM_NOISE_TABLE_METRIC)
            if value is not None:
                cells.setdefault((row["script"], row["model"], col_index, int(row["corpus_size"])), []).append(value)

    tabular_spec, group_columns = _grouped_column_layout(
        [len(RANDOM_NOISE_TABLE_SIZES)] * len(groups), RANDOM_NOISE_VALUE_COLUMN_SPEC
    )
    shading = _shading_rectangles(
        [shaded for _, _, _, shaded in groups], group_columns, 2 + len(row_groups)
    )

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{RANDOM_NOISE_TABLE_CAPTION}}}",
        r"\label{tab:results-random-noise-beir-msmarco-dev}",
        RANDOM_NOISE_VALUE_WIDTH_DEF,
        HALF_SPACER_WIDTH_DEF,
        r"\begin{NiceTabular}{" + tabular_spec + "}",
        r"\CodeBefore",
        *shading,
        r"\Body",
        r"\toprule",
    ]

    group_row = [_header_cell("Model", multirow=2)]
    group_cmidrules = []
    size_row = [""]
    for (label, _, _, _), (start, end) in zip(groups, group_columns):
        group_row += ["", "", _header_cell(_multiline_header(label), span=end - start + 1)]
        group_cmidrules.append(f"\\cmidrule(lr){{{start}-{end}}}")
        size_row += ["", ""] + [_header_cell(_compact_size(size)) for size in RANDOM_NOISE_TABLE_SIZES]

    group_row.append("")
    size_row.append("")
    lines.append(" & ".join(group_row) + r" \\")
    lines.append("".join(group_cmidrules))
    lines.append(" & ".join(size_row) + r" \\")
    lines.append(r"\midrule")

    for group_index, group in enumerate(row_groups):
        script, model = group
        if script == "bm25":
            label = BM25_TABLE_LABELS[model]
        else:
            label = _model_label(script, model)
        if script == "dense":
            label += f" {{{ANNOTATION_FONT_SIZE} (d={RANDOM_NOISE_TABLE_CONFIG[0]})}}"
        row_cells = [label]
        for col_index, (group_label, datasets, _, _) in enumerate(groups):
            row_cells += ["", ""]
            for size in RANDOM_NOISE_TABLE_SIZES:
                values = cells.get((*group, col_index, size), [])
                with_std = len(datasets) > 1
                row_cells.append(_format_mean_std(values, with_std))
                # All-zero cells are skipped: their other seeds were deliberately not run (see _format_mean_std).
                if with_std and 0 < len(values) < len(datasets) and any(values):
                    click.echo(
                        f"Random-noise table: {script}/{model} at {_compact_size(size)} of "
                        f"{group_label.splitlines()[0]} has {len(values)} of {len(datasets)} seeds"
                    )
        row_cells.append("")
        lines.append(" & ".join(row_cells) + r" \\")
        # No \midrule between the rows of the same script -- the two bm25 modes and the three dense models
        # each read as one block.
        if group_index < len(row_groups) - 1 and row_groups[group_index + 1][0] != script:
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{NiceTabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def _parse_sizes(value: Optional[str]) -> Optional[List[str]]:
    """
    --sizes' comma-separated corpus sizes, each as its _compact_size label ("10k", "1M"; a plain document count
    like 1000000 is converted to one). None (every size) if not given.
    """
    if value is None:
        return None
    labels = [label.strip() for label in value.split(",") if label.strip()]
    if not labels:
        raise click.UsageError("--sizes needs at least one corpus size, e.g. --sizes 10k,1M,100M.")
    return [_compact_size(int(label)) if label.isdigit() else label for label in labels]


def _parse_metrics(value: Optional[str]) -> List[str]:
    """
    --metrics' comma-separated metric names, as results.csv columns (repro.config.EVAL_METRICS). "MRR@k" -- how
    _metric_label prints RR@k in a table header -- is accepted for RR@k. METRICS if not given.
    """
    if value is None:
        return METRICS
    names = [name.strip() for name in value.split(",") if name.strip()]
    if not names:
        raise click.UsageError("--metrics needs at least one metric, e.g. --metrics MRR@10,nDCG@10.")
    metrics = [name[1:] if name.startswith("MRR@") else name for name in names]
    unknown = [name for name, metric in zip(names, metrics) if metric not in _VALID_METRICS]
    if unknown:
        raise click.UsageError(
            f"Unknown metric(s) (not in repro.config.EVAL_METRICS): {', '.join(unknown)}. Valid: MRR@k (or RR@k), "
            f"nDCG@k, AP@k, R@k, P@k for k in {', '.join(map(str, K_VALUES))}, and AP."
        )
    return metrics


@click.command()
@click.argument("irds_dataset", type=str, required=False, default=None)
@click.option("--metrics", type=str, default=None,
              help="Comma-separated metrics to show as column groups of the full_<dataset>.tex and combined_full tables, in this order, "
                   "e.g. MRR@10,nDCG@10,R@100,R@1000 (default: the METRICS constant in src/repro/cli/table.py, "
                   "COMBINED_FULL_TABLE_METRICS for the combined_full table). "
                   "Doesn't affect the random-noise and ablation tables.")
@click.option("--sizes", type=str, default=None,
              help="Comma-separated corpus sizes to show as columns of the full_<dataset>.tex and combined_full tables, as printed in "
                   "their headers, e.g. 10k,1M,100M (default: every size; for the combined_full table, each dataset's sizes in "
                   "COMBINED_FULL_TABLE_DATASETS). Doesn't affect the random-noise and "
                   "ablation tables.")
def table(irds_dataset: Optional[str], metrics: Optional[str], sizes: Optional[str]):
    """
    Writes one LaTeX table of results/results.csv per dataset found there (or just IRDS_DATASET, if given) to
    results/tables/full_<dataset>.tex (overwriting it) -- metrics controlled by --metrics, or else the METRICS constant at the
    top of src/repro/cli/table.py. Also (always, regardless of IRDS_DATASET) writes the combined_full table of
    CoRE passage and document side by side to results/tables/combined_full_core.tex (see
    COMBINED_FULL_TABLE_DATASETS), the random-noise comparison table to
    results/tables/random_noise_beir_msmarco_dev.tex (see RANDOM_NOISE_TABLE_GROUPS) and the Random-vs-Pooled
    ablation-study table to results/tables/ablation_beir_msmarco_dev.tex (see build_ablation_table), and the cost
    table of index size, energy and effectiveness to results/tables/cost_core.tex (see build_cost_table). Only prints which random-noise table cells are missing some of their seeds, which
    tables --sizes skipped, and a final summary line.

    --metrics picks the metric column groups of the full_<dataset>.tex and combined_full tables (default: METRICS,
    and COMBINED_FULL_TABLE_METRICS for the combined_full table).

    --sizes keeps only the given size columns (e.g. 10k,1M,100M) in the full_<dataset>.tex and combined_full
    tables (default for the combined_full table: each dataset's own sizes in COMBINED_FULL_TABLE_DATASETS; it is
    skipped if one of its datasets has none of the --sizes). Without
    IRDS_DATASET, a dataset whose table has none of them is skipped (its file is left as it was); with it, that's
    an error.
    """
    size_labels = _parse_sizes(sizes)
    metric_names = _parse_metrics(metrics)
    combined_metric_names = COMBINED_FULL_TABLE_METRICS if metrics is None else metric_names
    df = _load_results()
    if df.empty:
        raise click.UsageError(f"No results found in {RESULTS_CSV_PATH}.")

    if irds_dataset is not None:
        if irds_dataset not in set(df["dataset"]):
            raise click.UsageError(
                f"No results for dataset {irds_dataset!r} in {RESULTS_CSV_PATH}."
            )
        datasets = [irds_dataset]
    else:
        datasets = sorted(df["dataset"].unique())

    os.makedirs(TABLES_FOLDER, exist_ok=True)
    written = []
    for dataset in datasets:
        path = os.path.join(TABLES_FOLDER, f"full_{_dataset_filename(dataset)}.tex")
        try:
            content = build_table(df, dataset, metric_names, size_labels=size_labels)
        except click.UsageError as e:
            if irds_dataset is not None:
                raise
            click.echo(f"Skipping {path}: {e.format_message()}")
            continue
        with open(path, "w") as f:
            f.write(content + "\n")
        written.append(path)

    try:
        combined = build_combined_full_table(
            df, COMBINED_FULL_TABLE_DATASETS, combined_metric_names, size_labels=size_labels
        )
    except click.UsageError as e:
        click.echo(f"Skipping {COMBINED_FULL_TABLE_PATH}: {e.format_message()}")
    else:
        with open(COMBINED_FULL_TABLE_PATH, "w") as f:
            f.write(combined + "\n")
        written.append(COMBINED_FULL_TABLE_PATH)

    with open(RANDOM_NOISE_TABLE_PATH, "w") as f:
        f.write(build_random_noise_table(df, RANDOM_NOISE_TABLE_GROUPS) + "\n")
    written.append(RANDOM_NOISE_TABLE_PATH)

    with open(ABLATION_TABLE_PATH, "w") as f:
        f.write(build_ablation_table(df) + "\n")
    written.append(ABLATION_TABLE_PATH)

    with open(COST_TABLE_PATH, "w") as f:
        f.write(build_cost_table(df, _load_csv(ENERGY_CSV_PATH), _load_csv(INDEX_SIZES_CSV_PATH)) + "\n")
    written.append(COST_TABLE_PATH)

    click.echo(f"Wrote {len(written)} table(s) to {TABLES_FOLDER}")
