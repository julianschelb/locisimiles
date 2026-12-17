# CHANGELOG

<!-- version list -->

## v2.2.0 (2026-12-17)

### Bug Fixes

- Install sentencepiece for the POS filter of the rule-based pipeline
  ([`4230fff`](https://github.com/julianschelb/locisimiles/commit/4230fff2297666f172ae5837b59731fb1ea6bbaf))

- Let the Latin BERT pipelines and the CLI take the subword encoder
  ([`bd06b59`](https://github.com/julianschelb/locisimiles/commit/bd06b599de91ab2881055531573bd6e93ef4f69c))

- Load Latin BERT under transformers 5
  ([`b8509c8`](https://github.com/julianschelb/locisimiles/commit/b8509c8ebe15e1a4bbe46b02b8c9a566b59ef57e))

- Name a working install route for the similarity filter's spaCy model
  ([`5abdbf3`](https://github.com/julianschelb/locisimiles/commit/5abdbf34aeae02ca5854a91a83e54ce120731c88))

- **gui**: Drop the pydantic pin from the gui extra
  ([`f6d6cf9`](https://github.com/julianschelb/locisimiles/commit/f6d6cf91410aed0301cd88152e5027f96dc6a3dd))

- **gui**: Offer SPhilBerta under its canonical model id
  ([`f3f0a6a`](https://github.com/julianschelb/locisimiles/commit/f3f0a6aec2b17c96572b1320555ad215b1e22159))

- **gui**: Require Gradio 6
  ([`7ed1ca7`](https://github.com/julianschelb/locisimiles/commit/7ed1ca73950631a9ba75bdb9e8171ccf4cb55765))

- **gui**: Show pipeline errors in the browser
  ([`89eb4c6`](https://github.com/julianschelb/locisimiles/commit/89eb4c629684012333417ae897a493246818f85c))

### Continuous Integration

- Add a monthly dependabot configuration
  ([`2c69a76`](https://github.com/julianschelb/locisimiles/commit/2c69a76f29d991538cc3fb3f0b802106266be6fb))

- Install the gui extra in the test job
  ([`be6c6f0`](https://github.com/julianschelb/locisimiles/commit/be6c6f0b974639b0097e9e38155295724bd13876))

- Pin astral-sh/ruff-action to v4.1.0, which publishes no v4 tag
  ([`675b174`](https://github.com/julianschelb/locisimiles/commit/675b174e4164f274796a29d4e922099cccf7ee5d))

- Update the GitHub Actions, ruff and the pre-commit hooks
  ([`4fa7c3e`](https://github.com/julianschelb/locisimiles/commit/4fa7c3e47c581bc279f5d208175ab27a20e72202))

### Documentation

- Link the Loci Similes demos on Hugging Face Spaces
  ([`5f29ba4`](https://github.com/julianschelb/locisimiles/commit/5f29ba48e203ce556eb877a61c07b233f80f9292))

- Make the quick starts in the README and the docs runnable
  ([`956c5be`](https://github.com/julianschelb/locisimiles/commit/956c5bebd30358aad051b5d1eb29690efeab767f))

### Features

- Require Python 3.11 or newer and test on Python 3.14
  ([`4103619`](https://github.com/julianschelb/locisimiles/commit/4103619d48e3b4ee22b4bd3ea2bbc71c0f83f5f1))

- Support transformers 5, sentence-transformers 6, datasets 5 and pandas 3
  ([`57de831`](https://github.com/julianschelb/locisimiles/commit/57de8311138e60b4012cbdc148b9bb3699dfe909))

### Refactoring

- **gui**: Drop column_limits, which Gradio 6 does not implement yet
  ([`0bb239b`](https://github.com/julianschelb/locisimiles/commit/0bb239bd811501bfb962f722bf96889d577a8abf))

- **gui**: Use Gradio 6's column_count instead of the deprecated col_count
  ([`104d800`](https://github.com/julianschelb/locisimiles/commit/104d8005a67449266c7b7c93199e2a7a4cc7d2f7))

### Testing

- Run the published models weekly against stored reference outputs
  ([`f9ec243`](https://github.com/julianschelb/locisimiles/commit/f9ec243c8bb0d901bd7c15e393a0500592896cbc))


## v2.1.4 (2026-12-16)

### Bug Fixes

- Keep pyarrow below 26 where cltk holds NumPy below 2, and type the POS model load for current mypy
  ([`4c921c3`](https://github.com/julianschelb/locisimiles/commit/4c921c34db7cf2913592869d4b8266dd201b6543))

### Documentation

- Link the Loci Similes Dataset Explorer from the README, the docs and the package metadata
  ([`f285e9a`](https://github.com/julianschelb/locisimiles/commit/f285e9a8a5942fc0622c243aac546516ee36f2ea))

- Point the Dataset Explorer links to www.loci-similes.net
  ([`784f5c4`](https://github.com/julianschelb/locisimiles/commit/784f5c469a558c3f048e1f04bf43ccb2c300142a))

- Rewrite the Latin BERT tokenizer page in a neutral tone
  ([#22](https://github.com/julianschelb/locisimiles/pull/22),
  [`abe8652`](https://github.com/julianschelb/locisimiles/commit/abe865283866de2e55a43e4090c6147faea17b07))


## v2.1.3 (2026-08-31)

### Bug Fixes

- Use Latin BERT's own subword encoder instead of WordPiece
  ([#21](https://github.com/julianschelb/locisimiles/pull/21),
  [`c5643ce`](https://github.com/julianschelb/locisimiles/commit/c5643ce58e68c548ee4d71eaaf4e5a636405b84d))

### Code Style

- Apply ruff format to the new modules and tests
  ([#21](https://github.com/julianschelb/locisimiles/pull/21),
  [`c5643ce`](https://github.com/julianschelb/locisimiles/commit/c5643ce58e68c548ee4d71eaaf4e5a636405b84d))

- Satisfy ruff and mypy in the new tokenizer and diagnostics modules
  ([#21](https://github.com/julianschelb/locisimiles/pull/21),
  [`c5643ce`](https://github.com/julianschelb/locisimiles/commit/c5643ce58e68c548ee4d71eaaf4e5a636405b84d))


## v2.1.2 (2026-08-25)

### Bug Fixes

- Correct binary-classifier positive-class resolution in ClassificationJudge
  ([#20](https://github.com/julianschelb/locisimiles/pull/20),
  [`785e2ea`](https://github.com/julianschelb/locisimiles/commit/785e2eac055502bc55e6157ed375e471d31a6975))

- Pin CUDA visibility in EmbeddingTrainer to avoid DataParallel crash
  ([#20](https://github.com/julianschelb/locisimiles/pull/20),
  [`785e2ea`](https://github.com/julianschelb/locisimiles/commit/785e2eac055502bc55e6157ed375e471d31a6975))

- Support non-numeric positive labels in IntertextEvaluator.evaluate()
  ([#20](https://github.com/julianschelb/locisimiles/pull/20),
  [`785e2ea`](https://github.com/julianschelb/locisimiles/commit/785e2eac055502bc55e6157ed375e471d31a6975))

- Three defects found by real-data/real-hardware validation
  ([#20](https://github.com/julianschelb/locisimiles/pull/20),
  [`785e2ea`](https://github.com/julianschelb/locisimiles/commit/785e2eac055502bc55e6157ed375e471d31a6975))


## v2.1.1 (2026-08-24)

### Bug Fixes

- Don't trigger PyPI publish when no new release is built
  ([#19](https://github.com/julianschelb/locisimiles/pull/19),
  [`f8a323b`](https://github.com/julianschelb/locisimiles/commit/f8a323b9e619107fad42db856f6b0c364b288b2b))

### Chores

- Apply two-tier section-banner convention across the codebase
  ([#18](https://github.com/julianschelb/locisimiles/pull/18),
  [`fc149b1`](https://github.com/julianschelb/locisimiles/commit/fc149b1dab8ae7c0d0b8e56f1d6a9286fa32e163))


## v2.1.0 (2026-08-24)

### Documentation

- Add end-to-end train-and-evaluate example
  ([#17](https://github.com/julianschelb/locisimiles/pull/17),
  [`abf18f4`](https://github.com/julianschelb/locisimiles/commit/abf18f482d0e4db098c61e011385816f21885132))

### Features

- Add K-fold cross-validation utilities ([#17](https://github.com/julianschelb/locisimiles/pull/17),
  [`abf18f4`](https://github.com/julianschelb/locisimiles/commit/abf18f482d0e4db098c61e011385816f21885132))

- Add opt-in best-checkpoint selection and early stopping
  ([#17](https://github.com/julianschelb/locisimiles/pull/17),
  [`abf18f4`](https://github.com/julianschelb/locisimiles/commit/abf18f482d0e4db098c61e011385816f21885132))

- K-fold cross-validation, checkpoint selection, and a worked training example
  ([#17](https://github.com/julianschelb/locisimiles/pull/17),
  [`abf18f4`](https://github.com/julianschelb/locisimiles/commit/abf18f482d0e4db098c61e011385816f21885132))


## v2.0.0 (2026-08-24)

### Bug Fixes

- Declare datasets as a core dependency for EmbeddingTrainer
  ([#16](https://github.com/julianschelb/locisimiles/pull/16),
  [`2ea92aa`](https://github.com/julianschelb/locisimiles/commit/2ea92aa4d96715a3e43294022551a5fbc5ea8bee))

- Import loss classes directly from sentence_transformers.losses
  ([#16](https://github.com/julianschelb/locisimiles/pull/16),
  [`2ea92aa`](https://github.com/julianschelb/locisimiles/commit/2ea92aa4d96715a3e43294022551a5fbc5ea8bee))

- Use ExhaustiveCandidateGenerator in classification-judge tests
  ([#16](https://github.com/julianschelb/locisimiles/pull/16),
  [`2ea92aa`](https://github.com/julianschelb/locisimiles/commit/2ea92aa4d96715a3e43294022551a5fbc5ea8bee))

### Features

- Add ClassificationTrainer and EmbeddingTrainer, unify training API
  ([#16](https://github.com/julianschelb/locisimiles/pull/16),
  [`2ea92aa`](https://github.com/julianschelb/locisimiles/commit/2ea92aa4d96715a3e43294022551a5fbc5ea8bee))


## v1.8.0 (2026-08-23)

### Features

- Add lexical/BM25/TF-IDF retrieval and classification baselines
  ([#15](https://github.com/julianschelb/locisimiles/pull/15),
  [`1aab521`](https://github.com/julianschelb/locisimiles/commit/1aab52152e60691042f381decb73d53572140ed5))

- Enhance multiclass evaluation and metadata handling in Loci Similes
  ([`c5606b0`](https://github.com/julianschelb/locisimiles/commit/c5606b035120ab119b2f1d5809b185d6228f16e7))


## v1.7.0 (2026-04-24)

### Bug Fixes

- Add blank line for better readability in TestDocumentMethods
  ([`70a3844`](https://github.com/julianschelb/locisimiles/commit/70a38442a375f1d72fd13af12b99edc2aa339a31))

- Improve readability of Document class test cases by formatting long lines
  ([#13](https://github.com/julianschelb/locisimiles/pull/13),
  [`07aac26`](https://github.com/julianschelb/locisimiles/commit/07aac2660b66c7e54f1003b8073c3758ca3959fe))

### Features

- Add head() method to Document class for segment inspection and corresponding tests
  ([#13](https://github.com/julianschelb/locisimiles/pull/13),
  [`07aac26`](https://github.com/julianschelb/locisimiles/commit/07aac2660b66c7e54f1003b8073c3758ca3959fe))

- Enhance Document class with DataFrame conversion methods and serialization support
  ([#13](https://github.com/julianschelb/locisimiles/pull/13),
  [`07aac26`](https://github.com/julianschelb/locisimiles/commit/07aac2660b66c7e54f1003b8073c3758ca3959fe))


## v1.6.0 (2026-04-24)

### Bug Fixes

- Streamline CSV formatting in test_document.py for cleaner input
  ([#14](https://github.com/julianschelb/locisimiles/pull/14),
  [`625e882`](https://github.com/julianschelb/locisimiles/commit/625e882560f92353f969e174259a50a7f13cb433))

### Features

- Implement basic text cleanup methods in Document class
  ([#14](https://github.com/julianschelb/locisimiles/pull/14),
  [`625e882`](https://github.com/julianschelb/locisimiles/commit/625e882560f92353f969e174259a50a7f13cb433))


## v1.5.0 (2026-04-06)

### Features

- Add contextual Latin BERT pipelines for retrieval and two-stage classification
  ([#12](https://github.com/julianschelb/locisimiles/pull/12),
  [`1b84f3b`](https://github.com/julianschelb/locisimiles/commit/1b84f3b066f8e3ff3e7bdc61a0ef536febf718e5))

- Add Latin BERT contextual retrieval pipeline (Gong-style token-level similarity)
  ([#12](https://github.com/julianschelb/locisimiles/pull/12),
  [`1b84f3b`](https://github.com/julianschelb/locisimiles/commit/1b84f3b066f8e3ff3e7bdc61a0ef536febf718e5))

- Add Word2Vec example notebook and update documentation
  ([#12](https://github.com/julianschelb/locisimiles/pull/12),
  [`1b84f3b`](https://github.com/julianschelb/locisimiles/commit/1b84f3b066f8e3ff3e7bdc61a0ef536febf718e5))

- Add Word2Vec generic smoketest example and model training
  ([#12](https://github.com/julianschelb/locisimiles/pull/12),
  [`1b84f3b`](https://github.com/julianschelb/locisimiles/commit/1b84f3b066f8e3ff3e7bdc61a0ef536febf718e5))

- Add Word2Vec retrieval pipeline and candidate generator
  ([#12](https://github.com/julianschelb/locisimiles/pull/12),
  [`1b84f3b`](https://github.com/julianschelb/locisimiles/commit/1b84f3b066f8e3ff3e7bdc61a0ef536febf718e5))

- Enhance pipeline type annotations and improve scoring logic in candidate generators
  ([#12](https://github.com/julianschelb/locisimiles/pull/12),
  [`1b84f3b`](https://github.com/julianschelb/locisimiles/commit/1b84f3b066f8e3ff3e7bdc61a0ef536febf718e5))

- Reorganize imports and enhance Word2Vec and contextual BERT parameter configuration in GUI
  ([#12](https://github.com/julianschelb/locisimiles/pull/12),
  [`1b84f3b`](https://github.com/julianschelb/locisimiles/commit/1b84f3b066f8e3ff3e7bdc61a0ef536febf718e5))


## v1.4.0 (2026-03-15)

### Bug Fixes

- Correct casing of ClassificationPipelineWithCandidateGeneration and update related references
  ([#11](https://github.com/julianschelb/locisimiles/pull/11),
  [`381afcc`](https://github.com/julianschelb/locisimiles/commit/381afccbb8b0fce032de9e42c8d41e897cb10586))

### Features

- Add multi-pipeline model options and update default models/threshold to paper best
  baselinesFeature/additional models ([#11](https://github.com/julianschelb/locisimiles/pull/11),
  [`381afcc`](https://github.com/julianschelb/locisimiles/commit/381afccbb8b0fce032de9e42c8d41e897cb10586))

- Update classification threshold to 0.85 in CLI and GUI components
  ([#11](https://github.com/julianschelb/locisimiles/pull/11),
  [`381afcc`](https://github.com/julianschelb/locisimiles/commit/381afccbb8b0fce032de9e42c8d41e897cb10586))

- Update default models in documentation and examples to xlm-roberta and multilingual-e5
  ([#11](https://github.com/julianschelb/locisimiles/pull/11),
  [`381afcc`](https://github.com/julianschelb/locisimiles/commit/381afccbb8b0fce032de9e42c8d41e897cb10586))


## v1.3.0 (2026-02-27)

### Features

- Update .gitignore and pyproject.toml for Python 3.14 support
  ([#10](https://github.com/julianschelb/locisimiles/pull/10),
  [`bdb7b9e`](https://github.com/julianschelb/locisimiles/commit/bdb7b9ee0ad9110d5b1f02ff8c32b968f8bd9047))


## v1.2.0 (2026-02-25)

### Features

- Add example notebook and data files for Document class features demonstration
  ([#9](https://github.com/julianschelb/locisimiles/pull/9),
  [`939921b`](https://github.com/julianschelb/locisimiles/commit/939921b37cbdffa76b0d9138db546434df567aed))

- Add export methods for Document class to save segments as plain text and CSV
  ([#9](https://github.com/julianschelb/locisimiles/pull/9),
  [`939921b`](https://github.com/julianschelb/locisimiles/commit/939921b37cbdffa76b0d9138db546434df567aed))

- Add statistics method to Document class with corresponding tests
  ([#9](https://github.com/julianschelb/locisimiles/pull/9),
  [`939921b`](https://github.com/julianschelb/locisimiles/commit/939921b37cbdffa76b0d9138db546434df567aed))

- Enhance GUI with support for multiple pipeline configurations and visibility toggling
  ([#8](https://github.com/julianschelb/locisimiles/pull/8),
  [`72d2363`](https://github.com/julianschelb/locisimiles/commit/72d2363512f5757f7ec86edc0fb9afb7f4628127))

- Implement sentencization feature in Document class with comprehensive tests
  ([#9](https://github.com/julianschelb/locisimiles/pull/9),
  [`939921b`](https://github.com/julianschelb/locisimiles/commit/939921b37cbdffa76b0d9138db546434df567aed))


## v1.1.0 (2026-02-18)

### Features

- Add built-in example datasets and loaders for quick experimentation
  ([#7](https://github.com/julianschelb/locisimiles/pull/7),
  [`6809635`](https://github.com/julianschelb/locisimiles/commit/6809635d5d0c3cfacee962ce57a515ed191e11a6))


## v1.0.1 (2026-02-18)

### Bug Fixes

- Enhance release workflow to handle semantic versioning and artifact publishing
  ([#6](https://github.com/julianschelb/locisimiles/pull/6),
  [`ea3461e`](https://github.com/julianschelb/locisimiles/commit/ea3461eedbae664a3d52467fe8b0dd8614ff2ca6))

- Enhance release workflow to handle semantic versioning and artif…
  ([#6](https://github.com/julianschelb/locisimiles/pull/6),
  [`ea3461e`](https://github.com/julianschelb/locisimiles/commit/ea3461eedbae664a3d52467fe8b0dd8614ff2ca6))

### Chores

- Add caching for pip in CI workflow to improve build performance
  ([#6](https://github.com/julianschelb/locisimiles/pull/6),
  [`ea3461e`](https://github.com/julianschelb/locisimiles/commit/ea3461eedbae664a3d52467fe8b0dd8614ff2ca6))

- Add CODEOWNERS file for change approval process
  ([`722c76c`](https://github.com/julianschelb/locisimiles/commit/722c76cccc6d6902b71dfb4ff887554abf7d3614))


## v1.0.0 (2026-02-18)

- Initial Release
