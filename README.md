# Revisiting Dense Information Retrieval for Large Index Sizes

Code, results and full-corpus run files of the ECIR 2027 reproducibility paper *Revisiting Dense Information
Retrieval for Large Index Sizes*, which reproduces and extends the *Random Noise* and *Real-Corpus* experiments
of Reimers and Gurevych (2021), *The Curse of Dense Low-Dimensional Information Retrieval for Large Index Sizes*.

- **Paper:** *Revisiting Dense Information Retrieval for Large Index Sizes*, ECIR 2027 (to appear; the link follows with the proceedings)
- **Full-corpus run files:** Hugging Face, [`PaDaS-Lab/ecir2027-curse-dense-retrieval-run-files`](https://huggingface.co/datasets/PaDaS-Lab/ecir2027-curse-dense-retrieval-run-files) (see [Run files](#run-files))

Everything runs through one command-line tool, `repro`, inside an Apptainer container, with Slurm job scripts for
a cluster. The paper's results are in [`results/`](results); its tables can be regenerated from them in seconds,
without any retrieval (see [Quick start](#quick-start-the-papers-tables)).

## Contents

| Path | What |
|---|---|
| `src/repro/` | the `repro` tool (Python package) |
| `container/` | Apptainer definition (`repro.def`) and build script |
| `slurm/` | Slurm job scripts: `<command>.sbatch` and `<command>.interactive.sh` per command, `submit.sh`, `site.sh` |
| `results/results.csv` | every effectiveness result of the paper, one row per system, dataset, corpus and configuration |
| `results/energy.csv`, `results/index_sizes.csv` | energy and index-size measurements (Sec. 5 of the paper) |
| `results/significance.csv` | paired t-tests of the full-corpus CoRE runs against BM25 (Terrier) (Table 4) |
| `results/tables/` | the LaTeX tables generated from them |
| `results/random_noise/` | manifests of the generated noise corpora, with the excluded query words and stems |
| `pools/beir_msmarco_dev/` | the distractor pool of the MS MARCO v1 ablation (Sec. 4.2) |

| Paper | Generated table | Built from |
|---|---|---|
| Table 2 (Random Noise experiment, Sec. 3) | `results/tables/random_noise_beir_msmarco_dev.tex` | `results.csv` |
| Table 4 (CoRE Passage and Document, Sec. 4.1) | `results/tables/combined_full_core.tex` | `results.csv`, `significance.csv` |
| Table 5 (random vs. pooled subsampling, Sec. 4.2) | `results/tables/ablation_beir_msmarco_dev.tex` | `results.csv` |
| Table 6 (cost, Sec. 5) | `results/tables/cost_core.tex` | `results.csv`, `energy.csv`, `index_sizes.csv` |

`repro table` also writes one `full_<dataset>.tex` per dataset with every metric and configuration, which the
paper does not show.

## Quick start: the paper's tables

```bash
pip install poetry && poetry install   # or use the container, see Setup
poetry run repro table                  # rewrites results/tables/ from results/*.csv
```

`repro table --help` lists the options (metrics, corpus sizes, a single dataset).

## Setup

**Container.** Build the image once (needs Apptainer with fakeroot or root):

```bash
container/build.sh   # -> container/repro.sif
```

It installs exactly the dependency versions of `poetry.lock` (Python 3.13, PyTorch 2.11, Transformers 5.3,
Sentence Transformers 5.3, PyTerrier 1.x with Terrier; Lucene 8.11.1 is fetched by `slurm/prefetch.sh`) and Java 21.

**Site settings.** Edit [`slurm/site.sh`](slurm/site.sh): Slurm account and partitions, the GPU request, where the
large artifacts go (`DATA_ROOT`), and a node-local scratch directory for building Terrier/Lucene indexes
(`LOCAL_SCRATCH`). Every script sources it; nothing else is cluster-specific.

**Hugging Face token.** `naver/splade-v3` and `google/embeddinggemma-300m` are gated: accept their licenses on
Hugging Face and put a token into `.env` (`HF_TOKEN=...`, ignored by git) or the environment.

**CoRE.** The CoRE collections (`core/passage`, `core/document`; Caspari et al., 2026) are registered by
`ir_datasets`. If your installed `ir_datasets` does not include them yet, point `IR_DATASETS_PATH` (in the
environment or `slurm/site.sh`) to a checkout of an `ir_datasets` version that does.

**Prefetch** the datasets and the Terrier/Lucene jars once, so that jobs don't download them concurrently:

```bash
slurm/prefetch.sh beir/msmarco/dev core/passage core/document
```

## Running the experiments

`slurm/submit.sh <command> ...` submits one independent job per dataset, with `--time`/`--mem` from
[`slurm/config.sh`](slurm/config.sh) and the partition/account/GPU from `slurm/site.sh`. Without `--datasets` it
submits for the three datasets of `slurm/config.sh` (`beir/msmarco/dev`, `core/passage`, `core/document`);
`--datasets random-noise` submits for the seven noise corpora, `--datasets a,b` for any list. Every other argument
is passed on to `repro`. Inside an allocation (`slurm/interactive.sh cpu|gpu`), `slurm/<command>.interactive.sh`
runs the same command directly, and `slurm/repro.sh <command> ...` runs any `repro` command in the container.

Every evaluation command evaluates every corpus size of a dataset in one job (see
[Corpus subsampling](#corpus-subsampling)) and appends its results to `results/results.csv`; a result that is
already there is skipped (`--overwrite-results` recomputes it).

### Real-Corpus experiment on CoRE (Sec. 4.1, Tables 4 and 6)

```bash
slurm/submit.sh bm25 --datasets core/passage,core/document                       # BM25 (Terrier)
slurm/submit.sh bm25 --datasets core/passage,core/document --mode elasticsearch  # BM25 (Elasticsearch)
slurm/submit.sh splade --datasets core/passage,core/document
for model in sbert gemma jinav5; do
    slurm/submit.sh dense "$model" --datasets core/passage,core/document
done
```

`dense` evaluates every dimensionality (768, 512, 256, 128; truncated) with and without binary quantization.

The significance markers of Table 4 come from the full-corpus run files (see [Run files](#run-files)):

```bash
slurm/repro.sh significance   # writes results/significance.csv
```

`repro significance` compares every full-corpus run on CoRE Passage (100M) and CoRE Document (10M) with BM25
(Terrier) in nDCG@10, Recall@100 and Recall@1000: a two-sided paired t-test over all judged queries (65 and 55),
Holm-corrected over the systems, at p < 0.05. Only the full corpora and the uncompressed dense configurations have
run files, so only these cells of Table 4 are tested. `repro table` marks a significant cell with ▲ (better) or ▼
(worse) if `results/significance.csv` exists.

### Random vs. pooled subsampling on MS MARCO v1 (Sec. 4.2, Table 5)

```bash
# 1. Random subsampling, and the full corpus, whose run files the pool is built from:
slurm/submit.sh bm25 --datasets beir/msmarco/dev                         # Terrier: pool member
slurm/submit.sh bm25 --datasets beir/msmarco/dev --mode elasticsearch
slurm/submit.sh splade --datasets beir/msmarco/dev                       # pool member
slurm/submit.sh dense gemma --datasets beir/msmarco/dev                  # pool member
slurm/submit.sh dense sbert --datasets beir/msmarco/dev
# 2. The pool, once the pool members' full-corpus runs exist (or use the one shipped in pools/):
slurm/submit.sh pool --datasets beir/msmarco/dev                         # -> pools/.../rrf-bm25+dense-gemma+splade
# 3. Pooled subsampling, for the systems of Table 5:
POOLED=(--corpus-subsampling pooled --pool rrf-bm25+dense-gemma+splade)
slurm/submit.sh bm25 --datasets beir/msmarco/dev --mode elasticsearch "${POOLED[@]}"
slurm/submit.sh dense sbert --datasets beir/msmarco/dev "${POOLED[@]}"
```

### Random Noise experiment (Sec. 3, Table 2)

Generate the noise corpora (each holds the 7,433 judged relevant passages of the MS MARCO v1 dev queries plus
noise, 100M documents in total):

```bash
for seed in 42 43 44; do
    suffix=$([ "$seed" = 42 ] || echo "-$seed")
    slurm/submit.sh random-noise --datasets beir/msmarco/dev --generator reimers-no-query-words \
        --name "random-noise-reimers-no-query-words${suffix}" --seed "$seed"      # "Random characters"
    slurm/submit.sh random-noise --datasets beir/msmarco/dev --generator faker \
        --name "random-noise-faker${suffix}" --seed "$seed"                       # "Random words"
done
slurm/submit.sh random-noise --datasets beir/msmarco/dev --generator reimers \
    --name random-noise-reimers                                                   # unfiltered, seed 42 only
```

Then evaluate every system on them (`--datasets random-noise` = all seven):

```bash
slurm/submit.sh bm25 --datasets random-noise
slurm/submit.sh bm25 --datasets random-noise --mode elasticsearch
slurm/submit.sh splade --datasets random-noise
for model in sbert gemma jinav5; do slurm/submit.sh dense "$model" --datasets random-noise; done
```

The "MS MARCO v2" column of Table 2 comes from the CoRE Passage runs above.

### Cost (Sec. 5, Table 6)

```bash
# On-disk size of every full-corpus index (reads DATA_ROOT/bulk; no Slurm job needed):
slurm/repro.sh index-sizes
# Energy of building each index (see "Measuring energy"):
slurm/submit.sh energy-bench bm25 --datasets core/passage,core/document --sample-docs 0 --query
slurm/submit.sh energy-bench bm25 --datasets core/passage,core/document --sample-docs 0 --query --mode elasticsearch
slurm/submit.sh energy-bench splade --datasets core/passage,core/document --query
for model in sbert gemma; do
    slurm/submit.sh energy-bench dense --datasets core/passage,core/document --model "$model" \
        --query --quantizations none,binary
done
slurm/submit.sh energy-bench dense --datasets core/passage --model jinav5 --query --quantizations none,binary
slurm/submit.sh energy-bench dense --datasets core/document --model jinav5 --sample-docs 250000 \
    --query --quantizations none,binary
```

### Tables

```bash
slurm/repro.sh table
```

## Implementation details

### Systems

| Paper | `repro` | Details |
|---|---|---|
| BM25 (Terrier) | `bm25` (`--mode terrier-anserini`, default) | PyTerrier/Terrier; Lucene's English stopword list, Porter stemming, k1 = 0.9, b = 0.4 (Anserini's defaults) |
| BM25 (Elasticsearch) | `bm25 --mode elasticsearch` | Lucene 8.11.1 (the version of Elasticsearch 7.17) driven directly: standard analyzer (no stopwords, no stemming), Lucene's BM25 with k1 = 1.2, b = 0.75, queried like a `match` query (`src/repro/lucene_bm25.py`) |
| SPLADE v3 | `splade` | `naver/splade-v3` via `pyterrier-splade` 0.1.0 with its default maximum input length of **256 tokens** (documents and queries); fp16 on the GPU; term weights scaled by 100 and rounded to integers, indexed with Terrier and scored by their dot product |
| SBERT | `dense sbert` | `sentence-transformers/msmarco-distilroberta-base-v2`, mean pooling, 512 tokens |
| EmbeddingGemma | `dense gemma` | `google/embeddinggemma-300m` via Sentence Transformers (`encode_query`/`encode_document` prompts), 2,048 tokens |
| Jina v5 nano | `dense jinav5` | `jinaai/jina-embeddings-v5-text-nano`, retrieval task with query/document prompts, 8,192 tokens |

The dense encoders run in bfloat16; embeddings are stored as float32. A lower dimensionality keeps the leading
dimensions of the full embedding (truncation); search is exact (exhaustive) by cosine similarity. Binary
quantization maps each dimension to 1 if it is positive and 0 otherwise, for queries and documents alike, and
ranks by (negative) Hamming distance; as Hamming distances are integers, ties at a rank cut-off are broken
arbitrarily. The tables count full precision as 16 bits per dimension (fp16 storage). Documents are encoded whole
and truncated to the model's maximum input length, without chunking; a CoRE document's text is its title,
headings and body.

Every run retrieves the top 1,000 documents per query. Metrics are computed with `ir_measures`; MRR@10 is
`RR@10` in `results.csv`.

### Corpus subsampling

Every evaluation command evaluates a nested series of corpora per dataset, with a separate index (or embedding
scan) per corpus, so that each corpus has its own collection statistics:

- **random** (default for MS MARCO v1 and the noise corpora): the judged relevant documents (the core corpus),
  topped up with documents drawn at random to 10k, 100k, 1M, 10M and 100M documents (as far as the collection
  reaches), plus the full collection. A seeded hash of the document id decides the order in which documents are
  added (`--seed`, default 42), so the corpora are nested and reproducible.
- **pooled** (`--corpus-subsampling pooled --pool <name>`): the core corpus additionally holds, per query, the
  `k` highest-ranked documents not judged relevant to that query in the Reciprocal Rank Fusion (`rrf_k` = 60) of
  the full-corpus runs of the pool's systems (`repro pool`; `k` = 10 for MS MARCO v1, which gives a core corpus of
  71,764 passages). Random filler is added in the same seeded order as for random subsampling, so the two
  conditions differ only in their core corpus. Corpus sizes below the core corpus' size are skipped.
- **predefined** (CoRE, its only option): the collection's own published corpora, as they are.

### Pooling bias

A pool member faces the non-relevant documents it itself ranks highest, which biases pooled results against it.
The MS MARCO v1 pool is built from BM25 (Terrier), SPLADE v3 and EmbeddingGemma; Table 5 evaluates BM25
(Elasticsearch) and SBERT, which are not pool members. CoRE's distractors were pooled from TREC 2023 Deep
Learning track runs, none of them a system evaluated here.

### CoRE dataset

CoRE (Caspari et al., 2026) fixes, per TREC DL 2023 query, 10 judged relevant documents and 100 distractors
(highly ranked non-relevant documents of fused TREC runs). Its corpora, of 10k to 100M passages and 10k to 10M
documents, hold all of them and are topped up with random documents of MS MARCO v2. In `ir_datasets`,
`core/passage` and `core/document` are the largest corpora, `core/<track>/core` holds only the relevant documents
and distractors, and `core/<track>/<size>` the smaller corpora.

### Random noise

`repro random-noise` writes a new dataset to `RANDOM_NOISE_FOLDER` -- the source dataset's judged relevant
passages, verbatim, plus noise passages, with the source's queries and qrels -- and registers it as
`random-noise/<source>/<name>`. Its corpus sizes count **all** documents, the relevant passages included: the
"100k" corpus holds 92,567 noise passages (the original study's sizes count only the noise). Generators:

- `reimers`: the original study's strings -- lowercase `a`-`z` and space, uniformly at random, with a length
  uniform in [20, 150] characters.
- `reimers-no-query-words` ("Random characters" in the paper): the `reimers` stream, minus every string that
  contains a word of any of the 6,980 dev queries, or a word whose Porter stem (Terrier's stemmer) is that of a
  query word (9,342 words and 7,732 stems, listed in `results/random_noise/*/excluded_query_*.txt`). This rejects
  19% of the strings and makes the kept ones slightly shorter (82.8 instead of 85 characters on average).
  Accepted strings keep their position in the `reimers` stream as their id.
- `faker` ("Random words"): Faker 40.39.0's `lorem` provider with locale `en_US` (971 English words); the number of
  words of each passage is drawn from the word counts of the judged relevant passages.

Generation is deterministic given the seed.

### The outranking metric (Table 2)

`AddedAboveBestRankedRel` in `results.csv` is the fraction of queries for which some *added* passage scores
strictly higher than the highest-scoring judged relevant passage, computed from the run
(`src/repro/outranking.py`). "Added" means not part of the corpus' core: for the noise corpora, exactly the noise
passages; for CoRE, every passage outside `core/passage/core` -- the random filler, **not** the distractors. A
relevant passage missing from the top 1,000 counts as outranked if the run holds an added passage.

### Measuring energy

`repro energy-bench` (`src/repro/energy.py`, `src/repro/cli/energy_bench.py`) measures the phases of building an
index (encoding, indexing) and, with `--query`, of retrieving for all queries, and writes one row per phase to
`results/energy.csv`:

- **GPU energy** is read from the GPU's NVML energy counter.
- **CPU and memory energy** are estimated as in Green Algorithms (Lannelongue et al., 2021): the process' CPU time
  times 12 W per core, plus its peak resident memory times 0.3725 W/GB times the wall-clock time.
- **Hardware.** The neural encoders ran on one NVIDIA A100-SXM4-80GB with 16 CPU cores, BM25 on a 16-core CPU
  node; `energy.csv` records the CPU model, GPU and host of every row.
- **Sampling and extrapolation.** BM25 was measured on the full corpora (`--sample-docs 0`). Encoding (and
  SPLADE's indexing) was measured on a uniform random sample of the corpus -- 1M documents, or 250k for Jina v5
  nano on CoRE Document -- and **extrapolated linearly** to the full corpus (`energy × num_docs / sample size`);
  the cost table reports the extrapolated values. As a check of the linearity, encoding all 100M documents of a
  noise corpus with EmbeddingGemma took 3.53 kWh, and the extrapolation from a 1M-document sample of it gave
  3.68 kWh (+4%). `energy.csv` also holds an earlier, incomplete encoding run of Jina v5 nano on CoRE Document on
  an H200 GPU, which the paper does not use.

`repro index-sizes` writes `results/index_sizes.csv`: the on-disk size of every full-corpus Terrier and Lucene
index (`retrieval_bytes` counts only the files retrieval reads, without Terrier's forward index and
document-name lookup), and the size of every dense configuration, computed as `num_docs × dimensions × bits / 8`.

### Zero-shot or not?

`src/repro/training_data.py` records, with sources, which models were trained on MS MARCO: SBERT and SPLADE v3 on
MS MARCO v1; Jina v5 nano is distilled from a model trained on MS MARCO; EmbeddingGemma's fine-tuning mixture
contains no MS MARCO according to its authors. The tables mark the affected rows.

## Where results and artifacts go

All locations are environment variables, set by `slurm/env.sh` from `slurm/site.sh`:

| Variable | Slurm scripts' default | Contents |
|---|---|---|
| `RESULTS_FOLDER` | `results/` | `results.csv`, `energy.csv`, `index_sizes.csv`, `tables/` |
| `POOLS_FOLDER` | `pools/` | distractor pools (`manifest.json`, `distractors.txt.gz`, `fused.run.gz`) |
| `RUNS_FOLDER` | `$DATA_ROOT/runs/` | full-corpus run files |
| `RANDOM_NOISE_FOLDER` | `$DATA_ROOT/random_noise/` | generated noise corpora |
| `EMBED_FOLDER` | `$DATA_ROOT/embed/` | dense embeddings and SPLADE encodings |
| `BULK_STORAGE_PATH` | `$DATA_ROOT/bulk/datasets/` | Terrier and Lucene indexes |
| `IR_DATASETS_HOME`, `HF_HOME`, `PYTERRIER_HOME` | `$DATA_ROOT/data/...` | datasets, models, jars |

`results.csv` has one row per (`script`, `model`, `dataset`, `subsampling`, `corpus_size`, `dimensionality`,
`quantization`) and one column per metric, all as fractions (the tables show percentages). Concurrent jobs
append to it under a file lock.

## Run files

The full-corpus run files (top 1,000 per query, gzipped TREC format `qid Q0 docno rank score tag`) of every system
on every dataset of the paper are on Hugging Face:
[`PaDaS-Lab/ecir2027-curse-dense-retrieval-run-files`](https://huggingface.co/datasets/PaDaS-Lab/ecir2027-curse-dense-retrieval-run-files). They cover the BM25, SPLADE and the uncompressed,
768-dimensional dense runs on the full corpora: MS MARCO v1 (8.8M passages), CoRE Passage (100M), CoRE Document
(10M), and the seven 100M-document noise corpora (except EmbeddingGemma on Random words with seed 42, whose run
was not kept). Runs on the subsampled corpora and of the truncated or binarized
dense configurations are not stored; their metrics are in `results/results.csv`. Unpacked into `RUNS_FOLDER`
(`<dataset, with / replaced by _>/full/<num_docs>/<system>.run.gz`), they let `repro pool` rebuild the pool and `repro significance` recompute the significance tests of Table 4.
The dataset mirrors that layout, so it can be downloaded into `RUNS_FOLDER` directly:

```bash
hf download PaDaS-Lab/ecir2027-curse-dense-retrieval-run-files --repo-type dataset --local-dir "$RUNS_FOLDER"
```

## Disk space

The full set of experiments needs several TB under `DATA_ROOT`, mostly for the dense embeddings (float32 at 768
dimensions: about 300 GB per model per 100M documents), the indexes, the 100M-document noise corpora (4-6 GB each,
compressed), and the CoRE and MS MARCO collections.

## Citation

If you use this code or these results, please cite the paper:

```bibtex
@inproceedings{dinzinger2027revisiting,
  author    = {Dinzinger, Michael and Caspari, Laura and Ghosh Dastidar, Kanishka and
               Mitrovi{\'c}, Jelena and Granitzer, Michael},
  title     = {Revisiting Dense Information Retrieval for Large Index Sizes},
  booktitle = {Advances in Information Retrieval -- 49th European Conference on Information Retrieval,
               {ECIR} 2027},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  year      = {2027}
}
```

The page numbers and the DOI follow with the proceedings. [`CITATION.cff`](CITATION.cff) has the same entry for
GitHub's "Cite this repository" button.

## License

MIT, see [LICENSE](LICENSE).
