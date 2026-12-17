"""Real-model checks: the published models on the bundled example data.

These tests download about 10 GB of model weights from the Hugging Face Hub and
run them on the CPU, so the default test run deselects them (see ``addopts`` in
pyproject.toml). Run them with ``pytest -m integration``; the weekly Integration
workflow does so to catch breakage from new releases of transformers,
sentence-transformers, the hub or the models themselves.

Scores are compared with reference outputs in ``tests/fixtures/integration``.
After an intended change of a model, rewrite them with
``LOCISIMILES_WRITE_FIXTURES=1 pytest -m integration``.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from locisimiles import load_example_ground_truth, load_example_query, load_example_source
from locisimiles.datasets import _example_path

pytestmark = pytest.mark.integration

FIXTURES = Path(__file__).parent / "fixtures" / "integration"
WRITE_FIXTURES = os.environ.get("LOCISIMILES_WRITE_FIXTURES") == "1"
# Different CPUs and BLAS builds move the scores in the sixth decimal; a changed
# model or a broken tokenizer moves them by far more than this.
TOLERANCE = 1e-3

DEFAULT_CLASSIFIER = "julian-schelb/xlm-roberta-large-class-lat-intertext-v1"
DEFAULT_EMBEDDER = "julian-schelb/multilingual-e5-large-emb-lat-intertext-v1"
SMALL_CLASSIFIER = "julian-schelb/mmbert-small-class-lat-intertext-v1"
SMALL_EMBEDDER = "julian-schelb/multilingual-e5-small-emb-lat-intertext-v1"
# Saved with transformers 5 (tokenizer class TokenizersBackend): they do not
# load with transformers 4, so they show first when the stack goes wrong.
TRANSFORMERS5_CLASSIFIERS = [
    SMALL_CLASSIFIER,
    "julian-schelb/mmbert-base-class-lat-intertext-v1",
    "julian-schelb/modernbert-base-class-lat-intertext-v1",
    "julian-schelb/modernbert-large-class-lat-intertext-v1",
]
POS_MODEL = "enelpol/evalatin2022-pos-open"
HARD_NEGATIVE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@pytest.fixture(scope="module")
def query_doc():
    return load_example_query()


@pytest.fixture(scope="module")
def source_doc():
    return load_example_source()


def _rows(results) -> dict[str, list[list]]:
    """Reduce pipeline results to ``{query_id: [[source_id, candidate, judgment], ...]}``."""
    rows = {}
    for query_id, judgments in results.items():
        rows[str(query_id)] = [
            [
                str(j.segment.id),
                None if j.candidate_score is None else float(j.candidate_score),
                float(j.judgment_score),
            ]
            for j in judgments
        ]
    return rows


def _check(name: str, rows: dict[str, list[list]]) -> None:
    """Compare ``rows`` with the stored reference, or store them."""
    path = FIXTURES / f"{name}.json"
    if WRITE_FIXTURES:
        FIXTURES.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return
    expected = json.loads(path.read_text(encoding="utf-8"))
    assert sorted(rows) == sorted(expected)
    for query_id, expected_rows in expected.items():
        got = rows[query_id]
        # same candidates; ties in the scores may swap neighbours, so compare by id
        assert sorted(r[0] for r in got) == sorted(r[0] for r in expected_rows), query_id
        got_by_id = {r[0]: r for r in got}
        for source_id, candidate, judgment in expected_rows:
            got_row = got_by_id[source_id]
            if candidate is None:
                assert got_row[1] is None
            else:
                assert got_row[1] == pytest.approx(candidate, abs=TOLERANCE), (query_id, source_id)
            assert got_row[2] == pytest.approx(judgment, abs=TOLERANCE), (query_id, source_id)


# ---------- Model ids ----------


def _gui_model_choices() -> tuple[list[str], list[str]]:
    gr = pytest.importorskip("gradio")
    from locisimiles_gui.config_stage import build_config_stage

    with gr.Blocks():
        _step, components = build_config_stage()

    def values(dropdown) -> list[str]:
        return [c[1] if isinstance(c, (tuple, list)) else c for c in dropdown.choices]

    return values(components["embedding_model"]), values(components["classification_model"])


def _model_info(api, model_id: str):
    """``api.model_info``, waiting out the Hub's rate limit for anonymous clients."""
    from huggingface_hub.errors import HfHubHTTPError

    for attempt in range(3):
        try:
            return api.model_info(model_id)
        except HfHubHTTPError as exc:
            status = getattr(exc.response, "status_code", None)
            if status != 429 or attempt == 2:
                raise
            time.sleep(int(exc.response.headers.get("Retry-After", "60")) + 1)
    raise AssertionError("unreachable")


def test_every_offered_model_exists_under_its_canonical_id():
    """The Hub resolves renamed or differently cased ids; the GUI should not rely on that."""
    from huggingface_hub import HfApi

    embedders, classifiers = _gui_model_choices()
    assert DEFAULT_EMBEDDER in embedders
    assert DEFAULT_CLASSIFIER in classifiers
    api = HfApi()
    for model_id in [*embedders, *classifiers, POS_MODEL, HARD_NEGATIVE_MODEL]:
        assert _model_info(api, model_id).id == model_id


# ---------- Pipelines with the default models ----------


@pytest.fixture(scope="module")
def default_two_stage_results(query_doc, source_doc):
    from locisimiles import TwoStagePipeline

    pipeline = TwoStagePipeline(device="cpu")
    return pipeline.run(query=query_doc, source=source_doc, top_k=3)


def test_default_two_stage_pipeline(default_two_stage_results):
    _check("two_stage_default_top3", _rows(default_two_stage_results))


def test_default_two_stage_finds_the_known_links(default_two_stage_results):
    """All ten example links come out above 0.5 with the default models, and nothing else."""
    results = default_two_stage_results
    found = {
        (str(q), str(j.segment.id))
        for q, judgments in results.items()
        for j in judgments
        if j.judgment_score >= 0.5
    }
    gold = {(str(e.query_id), str(e.source_id)) for e in load_example_ground_truth()}
    expected = json.loads((FIXTURES / "two_stage_default_top3.json").read_text(encoding="utf-8"))
    expected_found = {(q, row[0]) for q, rows in expected.items() for row in rows if row[2] >= 0.5}
    assert found == expected_found
    assert found == gold


# ---------- Models saved with transformers 5 ----------


def test_small_embedder_retrieval(query_doc, source_doc):
    from locisimiles import RetrievalPipeline

    pipeline = RetrievalPipeline(embedding_model_name=SMALL_EMBEDDER, device="cpu")
    results = pipeline.run(query=query_doc, source=source_doc, top_k=len(source_doc))
    _check("retrieval_e5_small_all", _rows(results))


@pytest.mark.parametrize("model_id", TRANSFORMERS5_CLASSIFIERS)
def test_classifier_exhaustive(model_id, query_doc, source_doc):
    from locisimiles import ExhaustiveClassificationPipeline

    pipeline = ExhaustiveClassificationPipeline(classification_name=model_id, device="cpu")
    results = pipeline.run(query=query_doc, source=source_doc)
    name = model_id.split("/")[1].replace("-class-lat-intertext-v1", "").replace("-", "_")
    _check(f"exhaustive_{name}", _rows(results))


# ---------- Other model-backed components ----------


def test_rule_based_pipeline_with_pos_filter(query_doc, source_doc):
    from locisimiles import RuleBasedPipeline

    pipeline = RuleBasedPipeline(use_htrg=True, device="cpu")
    results = pipeline.run(query=query_doc, source=source_doc)
    _check("rule_based_htrg", _rows(results))


def test_hard_negative_sampling(query_doc, source_doc):
    from locisimiles.training.data import TrainingData

    data = TrainingData(query_doc, source_doc, load_example_ground_truth())
    sampled = data.sample_hard_negatives(n_per_query=2, device="cpu")
    pairs = sorted(
        [str(e.query_id), str(e.source_id)]
        for e in sampled.ground_truth
        if str(e.label) == "no_match"
    )
    path = FIXTURES / "hard_negatives_minilm.json"
    if WRITE_FIXTURES:
        path.write_text(json.dumps(pairs, indent=1) + "\n", encoding="utf-8")
        return
    assert pairs == json.loads(path.read_text(encoding="utf-8"))


# ---------- Entry points ----------


def test_cli_two_stage_with_small_models(tmp_path):
    out_csv = tmp_path / "results.csv"
    cmd = [
        sys.executable,
        "-m",
        "locisimiles.cli",
        str(_example_path("hieronymus_samples.csv")),
        str(_example_path("vergil_samples.csv")),
        "-o",
        str(out_csv),
        "--classification-model",
        SMALL_CLASSIFIER,
        "--embedding-model",
        SMALL_EMBEDDER,
        "--top-k",
        "3",
        "--threshold",
        "0.5",
        "--device",
        "cpu",
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr[-2000:]
    with out_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 11 * 3
    assert {"query_id", "source_id", "similarity", "probability", "above_threshold"} <= set(rows[0])


def test_gui_two_stage_with_small_models():
    pytest.importorskip("gradio")
    from locisimiles_gui.config_stage import PIPELINE_TWO_STAGE, _process_documents
    from locisimiles_gui.results_stage import _convert_results_to_display

    _status, _walk, results, query = _process_documents(
        str(_example_path("hieronymus_samples.csv")),
        str(_example_path("vergil_samples.csv")),
        PIPELINE_TWO_STAGE,
        SMALL_CLASSIFIER,
        SMALL_EMBEDDER,
        3,
        0.5,
        2,
        4,
        3,
        0.3,
        False,
        False,
        "",
        0,
        False,
        "xlm-roberta-base",
        "",
        256,
        2,
        True,
    )
    assert results is not None
    query_rows, matches = _convert_results_to_display(results, query, 0.5)
    assert len(query_rows) == 11
    assert all(len(rows) == 3 for rows in matches.values())
