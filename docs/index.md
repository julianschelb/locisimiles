# LociSimiles

**A Python package for extracting intertextualities in Latin literature using pre-trained language models.**

LociSimiles enables researchers to detect textual reuse, quotations, and allusions between Latin texts, from verbatim citations to subtle paraphrases and thematic echoes.

!!! tip "Explore the data"
    The [Loci Similes Dataset Explorer](https://www.loci-similes.net/) shows the benchmark in the browser: which authors
    draw on which, the 1,490 expert-verified references with each passage beside its source, English translations,
    word-level annotations, and every published version of the dataset to download.

!!! tip "Try it online"
    Two Hugging Face Spaces run LociSimiles in the browser, without installing anything:

    - [Loci Similes Demo](https://huggingface.co/spaces/julian-schelb/Loci-Similes-Demo): the full GUI. Upload a
      query and a source document and run any of the pipelines.
    - [Latin Intertextuality Classifier](https://huggingface.co/spaces/julian-schelb/latin-intertextuality-classifier):
      enter two passages and get the probability of an intertextual link from the default classifier,
      `xlm-roberta-large-class-lat-intertext-v1`.

    The free Spaces fall asleep after about two days without visitors; the first visit then takes about a minute to
    wake them.

## Quick Start

### Installation

```bash
pip install locisimiles
```

LociSimiles requires Python 3.11 or newer. Or install with development dependencies:

```bash
pip install "locisimiles[dev]"
```

### Basic Usage

```python
from locisimiles import RetrievalPipeline, load_example_query, load_example_source, pretty_print

# Example documents bundled with the package: passages from Jerome and Vergil.
# Load your own CSV files (columns seg_id and text) with Document("texts.csv").
query = load_example_query()
source = load_example_source()

# Create retrieval pipeline
pipeline = RetrievalPipeline(device="cpu")

# Find the five most similar source passages for every query passage
results = pipeline.run(query=query, source=source, top_k=5)
pretty_print(results)
```

## Documentation

- [Getting Started](getting-started.md) - Installation and first steps
- [Examples](examples.md) - Working examples and tutorials
- [CLI Reference](cli.md) - Command-line interface documentation
- [API Reference](api/index.md) - Complete API documentation
- [Development](development.md) - Contributing and development setup
- [Dataset Explorer](https://www.loci-similes.net/) - The benchmark's references, browsable in the browser

## Authors

- **Julian Schelb** - University of Konstanz
- **Michael Wittweiler** - University of Zurich

## Citation

If you use LociSimiles in your research, please cite our paper:

```bibtex
@article{schelb2026locisimiles,
  title={Loci Similes: A Benchmark for Extracting Intertextualities in Latin Literature},
  author={Schelb, Julian and Wittweiler, Michael and Revellio, Marie and Feichtinger, Barbara and Spitz, Andreas},
  journal={arXiv preprint arXiv:2601.07533},
  year={2026}
}
```

## License

This project is licensed under the MIT License.
