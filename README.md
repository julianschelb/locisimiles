# Loci Similes

**LociSimiles** is a Python package for finding intertextual links in Latin literature using pre-trained language models.

**Dataset Explorer:** browse the Loci Similes benchmark in your browser at
[www.loci-similes.net](https://www.loci-similes.net/): the 1,490 expert-verified
references between Latin authors, each passage beside its source, with English
translations, word-level annotations and every published version of the dataset
to download.

**Online demos:** try LociSimiles in the browser, without installing anything, on
Hugging Face Spaces:

- [Loci Similes Demo](https://huggingface.co/spaces/julian-schelb/Loci-Similes-Demo):
  the full GUI. Upload a query and a source document and run any of the pipelines.
- [Latin Intertextuality Classifier](https://huggingface.co/spaces/julian-schelb/latin-intertextuality-classifier):
  enter two passages and get the probability of an intertextual link from the
  default classifier, `xlm-roberta-large-class-lat-intertext-v1`.

The free Spaces fall asleep after about two days without visitors; the first visit
then takes about a minute to wake them.

## Installation

LociSimiles requires Python 3.11 or newer:

```bash
pip install locisimiles
```

Optional extras add the Gradio GUI (`gui`), the spaCy similarity filter of the
rule-based pipeline (`rule-based`), Word2Vec retrieval (`word2vec`), and TF-IDF,
BM25 and the lexical classifier (`lexical`), for example:

```bash
pip install "locisimiles[gui,lexical]"
```

## Basic Usage

```python
from locisimiles import (
    TwoStagePipeline,
    load_example_query,
    load_example_source,
    pretty_print,
)

# Load the example query and source documents bundled with the package
# (passages from Jerome and from Vergil). Load your own CSV files with the
# columns seg_id and text via Document("query.csv").
query_doc = load_example_query()
source_doc = load_example_source()

# Load the pipeline with pre-trained models
pipeline = TwoStagePipeline(
    classification_name="julian-schelb/xlm-roberta-large-class-lat-intertext-v1",
    embedding_model_name="julian-schelb/multilingual-e5-large-emb-lat-intertext-v1",
    device="cpu",
)

# Run the pipeline with the query and source documents
results = pipeline.run(
    query=query_doc,    # Query document
    source=source_doc,  # Source document
    top_k=3             # Number of top similar candidates to classify
)

pretty_print(results)

# Save results to CSV or JSON
pipeline.to_csv("results.csv")
pipeline.to_json("results.json")
```

### Multiclass Classifier Inference

Binary classifiers remain supported. If you load a trained multiclass
sequence-classification model, LociSimiles preserves the usual
`judgment_score` as the total probability of an intertextual link while also
returning the predicted class label and full class probabilities.

```python
pipeline = TwoStagePipeline(
  classification_name="path-or-hf-id-for-trained-multiclass-model",
  embedding_model_name="julian-schelb/multilingual-e5-large-emb-lat-intertext-v1",
  label_names=["no_match", "cit", "cf"],
  positive_labels=["cit", "cf"],
  device="cpu",
)

results = pipeline.run(query=query_doc, source=source_doc, top_k=20)
first = results["query-id"][0]
print(first.judgment_score)       # P(cit) + P(cf)
print(first.predicted_label)      # e.g. "cit" or "cf"
print(first.class_probabilities)  # {"no_match": ..., "cit": ..., "cf": ...}
```

## Command-Line Interface

LociSimiles provides a command-line tool for running the pipeline directly from the terminal:

### Basic Usage

```bash
locisimiles query.csv source.csv -o results.csv
```

### Two-Stage Pipeline Example

```bash
locisimiles query.csv source.csv -o results.csv \
  --pipeline two-stage \
  --classification-model julian-schelb/xlm-roberta-large-class-lat-intertext-v1 \
  --embedding-model julian-schelb/multilingual-e5-large-emb-lat-intertext-v1 \
  --top-k 20 \
  --threshold 0.85 \
  --device cuda \
  --verbose
```

### Word2Vec Retrieval Example

```bash
locisimiles query.csv source.csv -o results.csv \
  --pipeline word2vec-retrieval \
  --word2vec-model-path ./models/latin_w2v_bamman_lemma300_100_1.model \
  --word2vec-interval 2 \
  --word2vec-order-free \
  --top-k 20 \
  --threshold 0.85
```

### Latin BERT Retrieval Example (Gong-Style)

Latin BERT needs its own subword encoder: download `latin.subword.encoder` from
the [Latin BERT repository](https://github.com/dbamman/latin-bert)
(`models/subword_tokenizer_latin/`) and pass its path:

```bash
locisimiles query.csv source.csv -o results.csv \
  --pipeline latin-bert-retrieval \
  --latin-bert-model ashleygong03/bamman-burns-latin-bert \
  --latin-bert-subword-encoder ./models/latin.subword.encoder \
  --top-k 20 \
  --threshold 0.85
```

### BM25 Retrieval Example

BM25 is the benchmark's best single retriever, and requires no trained model:

```bash
locisimiles query.csv source.csv -o results.csv \
  --pipeline bm25-retrieval \
  --bm25-k1 1.5 \
  --bm25-b 0.75 \
  --top-k 20 \
  --threshold 0.85
```

### BM25 + Lexical Classifier Example (Best Non-Neural)

Combines BM25 retrieval with a trained LogReg/GBDT classifier
(`LexicalClassifierTrainer`) — no neural model required end to end:

```bash
locisimiles query.csv source.csv -o results.csv \
  --pipeline bm25-lexical-two-stage \
  --lexical-classifier-path ./models/lexical_classifier.joblib \
  --top-k 20 \
  --threshold 0.85
```

TF-IDF retrieval (`--pipeline tfidf-retrieval`) and BM25 + cross-encoder
classification (`--pipeline bm25-two-stage`, the benchmark's "best combined"
configuration) are also available; see the [CLI docs](https://julianschelb.github.io/locisimiles/cli/)
for the full set of pipelines and options.

If `--word2vec-model-path` is not provided, the CLI expects a local model at:

`models/latin_w2v_bamman_lemma300_100_1.model`

Word2Vec mode requires pre-lemmatized input in the same CSV format (`seg_id`, `text`).

### Options

- **Input/Output:**
  - `query`: Path to query document CSV file (columns: `seg_id`, `text`)
  - `source`: Path to source document CSV file (columns: `seg_id`, `text`)
  - `-o, --output`: Path to output CSV file for results (required)

- **Models:**
  - `--classification-model`: HuggingFace model for classification (default: xlm-roberta-large-class-lat-intertext-v1)
  - `--embedding-model`: HuggingFace model for embeddings (default: multilingual-e5-large-emb-lat-intertext-v1)
  - `--word2vec-model-path`: Local path to a gensim `.model` file (Word2Vec pipeline)
  - `--lexical-classifier-path`: Local path to a `.joblib` artifact from `LexicalClassifierTrainer` (required for `bm25-lexical-two-stage`)

- **Pipeline Parameters:**
  - `--pipeline`: Select `two-stage`, `word2vec-retrieval`, `latin-bert-retrieval`, `latin-bert-two-stage`, `tfidf-retrieval`, `bm25-retrieval`, `bm25-two-stage`, or `bm25-lexical-two-stage` (default: `two-stage`)
  - `-k, --top-k`: Number of top candidates to retrieve per query segment (default: 10)
  - `-t, --threshold`: Decision threshold for output filtering (default: 0.85)
  - `--word2vec-interval`: Max token gap for Word2Vec bigrams (default: 0)
  - `--word2vec-order-free`: Enable order-insensitive Word2Vec bigrams
  - `--lexical-disable-lemmatize`: Disable CLTK lemmatization for TF-IDF/BM25/lexical-classifier pipelines
  - `--tfidf-ngram-max`: Maximum lemma n-gram size for TF-IDF (default: 1)
  - `--bm25-k1` / `--bm25-b`: BM25 term-frequency saturation / length-normalization parameters (defaults: 1.5 / 0.75)

- **Device:**
  - `--device`: Choose `auto`, `cuda`, `mps`, or `cpu` (default: auto-detect)

- **Other:**
  - `-v, --verbose`: Enable detailed progress output
  - `-h, --help`: Show help message

### Output Format

The CLI saves results to a CSV file with the following columns:
- `query_id`: Query segment identifier
- `query_text`: Query text content
- `source_id`: Source segment identifier
- `source_text`: Source text content
- `similarity`: Cosine similarity score (0-1)
- `probability`: Link confidence (0-1); for multiclass classifiers this is the summed probability of positive classes
- `above_threshold`: "Yes" if probability ≥ threshold, otherwise "No"

When a multiclass classifier returns class metadata, the CLI also writes
`predicted_class_id`, `predicted_label`, and `class_probabilities`.


## Training

LociSimiles also ships trainers for every trainable approach in the
benchmark: `LexicalClassifierTrainer`, `Word2VecTrainer`,
`ClassificationTrainer`, and `EmbeddingTrainer`. The three pair/label
trainers share one input type, `TrainingData`, which bundles a query/source
`Document` pair with a `GroundTruth` of labeled pairs and offers all four of
the paper's negative-sampling methods as chainable methods:

```python
from locisimiles.document import Document
from locisimiles.ground_truth import GroundTruth
from locisimiles.training.data import TrainingData
from locisimiles.training.classification import ClassificationTrainer, ClassificationTrainerConfig

query_doc = Document("query.csv")
source_doc = Document("source.csv")
positives = GroundTruth("known_positives.csv")

data = TrainingData(query_doc, source_doc, positives).sample_random_negatives(n_per_query=5)

config = ClassificationTrainerConfig(
    output_dir="models/classifier",
    label_names={0: "no_match", 1: "cit", 2: "cf"},
)
trainer = ClassificationTrainer(config)
trainer.fit(data=data)
model_path = trainer.save()
```

See the [Training module docs](https://julianschelb.github.io/locisimiles/api/training/) for the full API, including threshold tuning/application for the classifier and all four negative-sampling methods.

## Optional Gradio GUI

The GUI also runs online as the
[Loci Similes Demo](https://huggingface.co/spaces/julian-schelb/Loci-Similes-Demo)
on Hugging Face Spaces (allow about a minute for the first visit after a quiet
spell, while the Space wakes up). Install the optional GUI extra to run it locally:

```bash
pip install locisimiles[gui]
```

Launch the interface from the command line:

```bash
locisimiles-gui
```

In the GUI, choose **Word2Vec Retrieval (Burns-Style)** in Pipeline Configuration to enable Word2Vec controls:

- Word2Vec Model Path: local gensim `.model` file
- Bigram Interval: token gap for bigram generation
- Order-Free Bigrams: optional order-insensitive matching

If the model path is invalid or missing, processing fails with a clear error message.
