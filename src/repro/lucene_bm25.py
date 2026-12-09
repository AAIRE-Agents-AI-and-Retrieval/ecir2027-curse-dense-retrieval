import os
from typing import Dict, Iterable

import pandas as pd
import pyterrier as pt

# BM25 exactly as a default Elasticsearch index scores it -- what Reimers & Gurevych (2021) used (Section 4.2:
# "we use ElasticSearch, which is based on BM25") -- by driving Lucene itself (which Elasticsearch runs on)
# through PyTerrier's own JVM, rather than approximating it with Terrier (repro.cli.bm25's terrier-anserini
# mode). Terrier differs from an Elasticsearch default text field in every component that matters for the
# random-noise experiment: its tokenizer drops tokens longer than 20 characters (Elasticsearch splits them at
# 255 instead), its BM25 IDF is log2((N-df+0.5)/(df+0.5)) (can be <= 0; Lucene's is ln(1+(N-df+0.5)/(df+0.5)),
# always > 0), it stores exact document lengths (Lucene: lossy one-byte norms), and repro.cli.bm25 adds
# stopword removal and Porter stemming, neither of which Elasticsearch's default "standard" analyzer does.
#
# Lucene 8.11.1 is what Elasticsearch 7.17 ships -- the Elasticsearch generation of the paper (2021). Terrier's
# jar bundles no Lucene classes, so the two coexist in one JVM without classpath clashes. Only lucene-core is
# needed: StandardAnalyzer/StandardTokenizer live there since Lucene 7.
LUCENE_MAVEN_ARTIFACT = ("org.apache.lucene", "lucene-core", "8.11.1")

# Elasticsearch's own BM25 defaults (index.similarity.default: BM25, k1=1.2, b=0.75).
ELASTICSEARCH_K1 = 1.2
ELASTICSEARCH_B = 0.75

# Written into an index directory once the index is fully committed, so a job killed mid-indexing never leaves
# something that looks like a finished index (the role Terrier's data.properties plays for its indexes).
COMPLETE_MARKER = "COMPLETE"

TEXT_FIELD = "text"
DOCNO_FIELD = "docno"

# Lucene's IndexWriter buffers this much in RAM before flushing a segment. Well under the JVM's default max heap
# (a quarter of the job's --mem).
RAM_BUFFER_MB = 512.0

# The run depth, matching pt.terrier.Retriever's default (and EVAL_METRICS' deepest cutoff, @1000).
NUM_RESULTS = 1000


def add_lucene_to_classpath() -> None:
    """
    Puts lucene-core on the classpath of the JVM PyTerrier starts -- downloaded once into PYTERRIER_HOME (see
    slurm/prefetch.sh) like Terrier's own jars. Must run before anything starts that JVM (pt.java.init(),
    pt.terrier.set_property(), building a Terrier indexer/retriever, ...): a started JVM's classpath is fixed.
    """
    if pt.java.started():
        try:
            pt.java.autoclass("org.apache.lucene.analysis.standard.StandardAnalyzer")
            return
        except Exception as e:
            raise RuntimeError(
                "The JVM was already started without Lucene on its classpath -- add_lucene_to_classpath() must "
                "run before anything initializes PyTerrier's Java side."
            ) from e
    pt.java.add_package(*LUCENE_MAVEN_ARTIFACT)


def _start_java() -> None:
    # Lucene only ever reaches the JVM through pt.java.autoclass, which (unlike building a Terrier indexer or
    # retriever) doesn't start it by itself. add_lucene_to_classpath() must have run first.
    if not pt.java.started():
        pt.java.init()


def _analyzer():
    """
    Elasticsearch's default "standard" analyzer: StandardTokenizer (Unicode UAX#29 word boundaries, tokens longer
    than 255 characters split, not dropped) + lowercasing, with its stop filter disabled (Elasticsearch's
    default stopwords: _none_) and no stemming. Lucene 8's StandardAnalyzer already defaults to no stopwords;
    the empty set is passed explicitly anyway so this never depends on that default.
    """
    char_array_set = pt.java.autoclass("org.apache.lucene.analysis.CharArraySet")
    return pt.java.autoclass("org.apache.lucene.analysis.standard.StandardAnalyzer")(char_array_set.EMPTY_SET)


def _similarity(k1: float, b: float):
    return pt.java.autoclass("org.apache.lucene.search.similarities.BM25Similarity")(k1, b)


def _directory(index_dir: str):
    paths = pt.java.autoclass("java.nio.file.Paths")
    return pt.java.autoclass("org.apache.lucene.store.FSDirectory").open(paths.get(os.path.abspath(index_dir)))


class LuceneIndexer:
    """
    Indexes {"docno", "text"} dicts into a Lucene index the way an Elasticsearch default text field would, with
    the interface repro.sparse_utils.evaluate_corpora expects of an indexer: `path` only exists once the index
    is complete, and index() returns the reference LuceneBM25Retriever accepts (that same path).
    """

    def __init__(self, index_dir: str, k1: float = ELASTICSEARCH_K1, b: float = ELASTICSEARCH_B):
        self.index_dir = index_dir
        self.path = os.path.join(index_dir, COMPLETE_MARKER)
        # The similarity at index time decides how document lengths are encoded into norms -- set it to the
        # same one retrieval uses, as Elasticsearch does.
        self.k1 = k1
        self.b = b

    def index(self, docs: Iterable[Dict[str, str]]) -> str:
        _start_java()
        J = pt.java.autoclass
        document_class = J("org.apache.lucene.document.Document")
        text_field = J("org.apache.lucene.document.TextField")
        string_field = J("org.apache.lucene.document.StringField")
        store = J("org.apache.lucene.document.Field$Store")
        open_mode = J("org.apache.lucene.index.IndexWriterConfig$OpenMode")

        os.makedirs(self.index_dir, exist_ok=True)
        config = J("org.apache.lucene.index.IndexWriterConfig")(_analyzer())
        config.setSimilarity(_similarity(self.k1, self.b))
        config.setRAMBufferSizeMB(RAM_BUFFER_MB)
        # CREATE, not CREATE_OR_APPEND: an incomplete index left behind by a killed job is discarded, never
        # appended to (documents would otherwise be indexed twice).
        config.setOpenMode(open_mode.CREATE)
        writer = J("org.apache.lucene.index.IndexWriter")(_directory(self.index_dir), config)
        try:
            for doc in docs:
                lucene_doc = document_class()
                lucene_doc.add(string_field(DOCNO_FIELD, doc["docno"], store.YES))
                lucene_doc.add(text_field(TEXT_FIELD, doc["text"], store.NO))
                writer.addDocument(lucene_doc)
            writer.commit()
        finally:
            writer.close()
        with open(self.path, "w") as f:
            f.write("\n")
        return self.path


class LuceneBM25Retriever(pt.Transformer):
    """
    BM25 retrieval over a LuceneIndexer index, querying it the way an Elasticsearch `match` query does: the
    query text goes through the same analyzer as the documents, and every resulting token becomes its own
    SHOULD clause (Lucene's QueryBuilder -- the class Elasticsearch's match query itself builds on), so a
    repeated query token counts twice. A query that analyzes to no tokens retrieves nothing.

    Ties are broken the way Lucene (and so Elasticsearch, within a shard) breaks them: by index order.
    """

    def __init__(self, index_ref: str, k1: float = ELASTICSEARCH_K1, b: float = ELASTICSEARCH_B,
                 num_results: int = NUM_RESULTS):
        _start_java()
        J = pt.java.autoclass
        index_dir = os.path.dirname(index_ref) if os.path.basename(index_ref) == COMPLETE_MARKER else index_ref
        reader = J("org.apache.lucene.index.DirectoryReader").open(_directory(index_dir))
        # IndexSearcher has several single-argument constructors; the cast makes pyjnius pick the IndexReader one.
        self._searcher = J("org.apache.lucene.search.IndexSearcher")(
            pt.java.cast("org.apache.lucene.index.IndexReader", reader)
        )
        self._searcher.setSimilarity(_similarity(k1, b))
        self._query_builder = J("org.apache.lucene.util.QueryBuilder")(_analyzer())
        self.num_results = num_results

    def transform(self, topics: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for qid, query in zip(topics["qid"], topics["query"]):
            lucene_query = self._query_builder.createBooleanQuery(TEXT_FIELD, query)
            if lucene_query is None:
                continue
            for rank, hit in enumerate(self._searcher.search(lucene_query, self.num_results).scoreDocs):
                docno = self._searcher.doc(hit.doc).get(DOCNO_FIELD)
                rows.append((qid, query, docno, float(hit.score), rank))
        return pd.DataFrame(rows, columns=["qid", "query", "docno", "score", "rank"])
