"""
Unit tests for locisimiles.cli module.
Tests command-line interface functionality.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from locisimiles.pipeline._types import CandidateJudge


class TestCLIArgumentParsing:
    """Tests for CLI argument parsing."""

    def test_cli_help_output(self, capsys):
        """Test that help text displays correctly."""
        from locisimiles.cli import main

        with patch.object(sys, "argv", ["locisimiles", "--help"]):
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 0

        captured = capsys.readouterr()
        assert "locisimiles" in captured.out
        assert "query" in captured.out
        assert "source" in captured.out
        assert "--output" in captured.out

    def test_cli_missing_required_args(self, capsys):
        """Test error when missing required arguments."""
        from locisimiles.cli import main

        with patch.object(sys, "argv", ["locisimiles"]):
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code != 0


class TestCLIFileValidation:
    """Tests for CLI file validation."""

    def test_cli_missing_query_file(self, temp_dir, capsys):
        """Test error when query file doesn't exist."""
        from locisimiles.cli import main

        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,Source\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(temp_dir / "nonexistent.csv"),
                str(source_csv),
                "-o",
                str(output_path),
            ],
        ):
            result = main()

        assert result == 1
        captured = capsys.readouterr()
        assert "Query file not found" in captured.err

    def test_cli_missing_source_file(self, temp_dir, capsys):
        """Test error when source file doesn't exist."""
        from locisimiles.cli import main

        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(query_csv),
                str(temp_dir / "nonexistent.csv"),
                "-o",
                str(output_path),
            ],
        ):
            result = main()

        assert result == 1
        captured = capsys.readouterr()
        assert "Source file not found" in captured.err


class TestCLIDeviceSelection:
    """Tests for CLI device selection."""

    @patch("locisimiles.cli.TwoStagePipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_device_auto_cpu(self, mock_doc, mock_pipeline, temp_dir, capsys):
        """Test auto device selection falls back to CPU when no GPU."""
        from locisimiles.cli import main

        # Setup mocks
        mock_doc.return_value = MagicMock()
        mock_doc.return_value.__iter__ = MagicMock(return_value=iter([]))
        mock_pipeline_instance = MagicMock()
        mock_pipeline_instance.run.return_value = {}
        mock_pipeline.return_value = mock_pipeline_instance

        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query\n", encoding="utf-8")
        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,Source\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(query_csv),
                str(source_csv),
                "-o",
                str(output_path),
                "--device",
                "auto",
                "-v",
            ],
        ):
            with patch("torch.cuda.is_available", return_value=False):
                with patch("torch.backends.mps.is_available", return_value=False):
                    main()

        captured = capsys.readouterr()
        assert "cpu" in captured.out.lower()

    @patch("locisimiles.cli.TwoStagePipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_device_explicit(self, mock_doc, mock_pipeline, temp_dir):
        """Test explicit device selection is passed to pipeline."""
        from locisimiles.cli import main

        mock_doc.return_value = MagicMock()
        mock_doc.return_value.__iter__ = MagicMock(return_value=iter([]))
        mock_pipeline_instance = MagicMock()
        mock_pipeline_instance.run.return_value = {}
        mock_pipeline.return_value = mock_pipeline_instance

        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query\n", encoding="utf-8")
        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,Source\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(query_csv),
                str(source_csv),
                "-o",
                str(output_path),
                "--device",
                "cpu",
            ],
        ):
            main()

        # Check pipeline was initialized with correct device
        mock_pipeline.assert_called_once()
        call_kwargs = mock_pipeline.call_args[1]
        assert call_kwargs["device"] == "cpu"


class TestCLIOutputGeneration:
    """Tests for CLI output file generation."""

    @patch("locisimiles.cli.TwoStagePipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_output_csv_created(self, mock_doc_class, mock_pipeline_class, temp_dir):
        """Test that output CSV file is created."""
        from locisimiles.cli import main
        from locisimiles.document import TextSegment

        # Create mock query document
        mock_query_doc = MagicMock()
        query_segment = TextSegment("Query text", "q1", row_id=0)
        mock_query_doc.__iter__ = MagicMock(return_value=iter([query_segment]))
        mock_query_doc.__len__ = MagicMock(return_value=1)

        # Create mock source document
        mock_source_doc = MagicMock()
        source_segment = TextSegment("Source text", "s1", row_id=0)
        mock_source_doc.__iter__ = MagicMock(return_value=iter([source_segment]))
        mock_source_doc.__len__ = MagicMock(return_value=1)

        # Configure Document mock to return different docs
        mock_doc_class.side_effect = [mock_query_doc, mock_source_doc]

        # Configure pipeline mock
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {
            "q1": [CandidateJudge(segment=source_segment, candidate_score=0.9, judgment_score=0.8)],
        }
        mock_pipeline_class.return_value = mock_pipeline

        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query text\n", encoding="utf-8")
        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,Source text\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(query_csv),
                str(source_csv),
                "-o",
                str(output_path),
            ],
        ):
            result = main()

        assert result == 0 or result is None
        assert output_path.exists()

    @patch("locisimiles.cli.TwoStagePipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_output_csv_headers(self, mock_doc_class, mock_pipeline_class, temp_dir):
        """Test that output CSV has correct headers."""
        import csv

        from locisimiles.cli import main
        from locisimiles.document import TextSegment

        mock_query_doc = MagicMock()
        query_segment = TextSegment("Query", "q1", row_id=0)
        mock_query_doc.__iter__ = MagicMock(return_value=iter([query_segment]))
        mock_query_doc.__len__ = MagicMock(return_value=1)

        mock_source_doc = MagicMock()
        source_segment = TextSegment("Source", "s1", row_id=0)
        mock_source_doc.__iter__ = MagicMock(return_value=iter([source_segment]))
        mock_source_doc.__len__ = MagicMock(return_value=1)

        mock_doc_class.side_effect = [mock_query_doc, mock_source_doc]

        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {
            "q1": [CandidateJudge(segment=source_segment, candidate_score=0.9, judgment_score=0.8)],
        }
        mock_pipeline_class.return_value = mock_pipeline

        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query\n", encoding="utf-8")
        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,Source\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(query_csv),
                str(source_csv),
                "-o",
                str(output_path),
            ],
        ):
            main()

        # Read output and check headers
        with open(output_path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            headers = next(reader)

        expected_headers = [
            "query_id",
            "query_text",
            "source_id",
            "source_text",
            "similarity",
            "probability",
            "above_threshold",
        ]
        assert headers == expected_headers

    @patch("locisimiles.cli.TwoStagePipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_output_multiclass_columns(self, mock_doc_class, mock_pipeline_class, temp_dir):
        """CLI output should include class metadata when the judge returns it."""
        import csv

        from locisimiles.cli import main
        from locisimiles.document import TextSegment

        mock_query_doc = MagicMock()
        query_segment = TextSegment("Query", "q1", row_id=0)
        mock_query_doc.__iter__ = MagicMock(return_value=iter([query_segment]))
        mock_query_doc.__len__ = MagicMock(return_value=1)

        mock_source_doc = MagicMock()
        source_segment = TextSegment("Source", "s1", row_id=0)
        mock_source_doc.__iter__ = MagicMock(return_value=iter([source_segment]))
        mock_source_doc.__len__ = MagicMock(return_value=1)

        mock_doc_class.side_effect = [mock_query_doc, mock_source_doc]

        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {
            "q1": [
                CandidateJudge(
                    segment=source_segment,
                    candidate_score=0.9,
                    judgment_score=0.8,
                    predicted_class_id=2,
                    predicted_label="cf",
                    class_probabilities={"no_match": 0.2, "cit": 0.1, "cf": 0.7},
                )
            ],
        }
        mock_pipeline_class.return_value = mock_pipeline

        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query\n", encoding="utf-8")
        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,Source\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(query_csv),
                str(source_csv),
                "-o",
                str(output_path),
            ],
        ):
            main()

        with open(output_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        assert rows[0]["predicted_class_id"] == "2"
        assert rows[0]["predicted_label"] == "cf"
        assert "class_probabilities" in rows[0]


class TestCLIVerboseMode:
    """Tests for CLI verbose mode."""

    @patch("locisimiles.cli.TwoStagePipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_verbose_flag(self, mock_doc_class, mock_pipeline_class, temp_dir, capsys):
        """Test verbose output includes expected information."""
        from locisimiles.cli import main

        mock_query_doc = MagicMock()
        mock_query_doc.__iter__ = MagicMock(return_value=iter([]))
        mock_query_doc.__len__ = MagicMock(return_value=1)

        mock_source_doc = MagicMock()
        mock_source_doc.__iter__ = MagicMock(return_value=iter([]))
        mock_source_doc.__len__ = MagicMock(return_value=2)

        mock_doc_class.side_effect = [mock_query_doc, mock_source_doc]

        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {}
        mock_pipeline_class.return_value = mock_pipeline

        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query\n", encoding="utf-8")
        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,S1\ns2,S2\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(query_csv),
                str(source_csv),
                "-o",
                str(output_path),
                "-v",
            ],
        ):
            with patch("torch.cuda.is_available", return_value=False):
                with patch("torch.backends.mps.is_available", return_value=False):
                    main()

        captured = capsys.readouterr()
        # Should see verbose output
        assert "Loading" in captured.out or "device" in captured.out.lower()


class TestCLIPipelineParameters:
    """Tests for CLI pipeline parameters."""

    @patch("locisimiles.cli.TwoStagePipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_topk_parameter(self, mock_doc_class, mock_pipeline_class, temp_dir):
        """Test that top-k parameter is passed to pipeline."""
        from locisimiles.cli import main

        mock_doc_class.return_value = MagicMock()
        mock_doc_class.return_value.__iter__ = MagicMock(return_value=iter([]))
        mock_doc_class.return_value.__len__ = MagicMock(return_value=1)

        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {}
        mock_pipeline_class.return_value = mock_pipeline

        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query\n", encoding="utf-8")
        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,Source\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(query_csv),
                str(source_csv),
                "-o",
                str(output_path),
                "-k",
                "20",
            ],
        ):
            main()

        # Check pipeline.run was called with correct top_k
        mock_pipeline.run.assert_called_once()
        call_kwargs = mock_pipeline.run.call_args[1]
        assert call_kwargs["top_k"] == 20

    @patch("locisimiles.cli.TwoStagePipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_threshold_parameter(self, mock_doc_class, mock_pipeline_class, temp_dir):
        """Test that threshold parameter affects output filtering."""
        import csv

        from locisimiles.cli import main
        from locisimiles.document import TextSegment

        mock_query_doc = MagicMock()
        query_segment = TextSegment("Query", "q1", row_id=0)
        mock_query_doc.__iter__ = MagicMock(return_value=iter([query_segment]))
        mock_query_doc.__len__ = MagicMock(return_value=1)

        mock_source_doc = MagicMock()
        source_segment = TextSegment("Source", "s1", row_id=0)
        mock_source_doc.__iter__ = MagicMock(return_value=iter([source_segment]))
        mock_source_doc.__len__ = MagicMock(return_value=1)

        mock_doc_class.side_effect = [mock_query_doc, mock_source_doc]

        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {
            "q1": [
                CandidateJudge(segment=source_segment, candidate_score=0.9, judgment_score=0.6)
            ],  # judgment_score=0.6
        }
        mock_pipeline_class.return_value = mock_pipeline

        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query\n", encoding="utf-8")
        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,Source\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(query_csv),
                str(source_csv),
                "-o",
                str(output_path),
                "-t",
                "0.7",  # threshold = 0.7, prob = 0.6 → above_threshold = False
            ],
        ):
            main()

        # Read output and check above_threshold column
        with open(output_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        if rows:  # If there are data rows
            assert rows[0]["above_threshold"] == "No"

    @patch("locisimiles.cli.TwoStagePipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_custom_models(self, mock_doc_class, mock_pipeline_class, temp_dir):
        """Test that custom model names are passed to pipeline."""
        from locisimiles.cli import main

        mock_doc_class.return_value = MagicMock()
        mock_doc_class.return_value.__iter__ = MagicMock(return_value=iter([]))
        mock_doc_class.return_value.__len__ = MagicMock(return_value=1)

        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {}
        mock_pipeline_class.return_value = mock_pipeline

        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query\n", encoding="utf-8")
        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,Source\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(query_csv),
                str(source_csv),
                "-o",
                str(output_path),
                "--classification-model",
                "custom/classifier",
                "--embedding-model",
                "custom/embedder",
            ],
        ):
            main()

        # Check pipeline was initialized with custom models
        mock_pipeline_class.assert_called_once()
        call_kwargs = mock_pipeline_class.call_args[1]
        assert call_kwargs["classification_name"] == "custom/classifier"
        assert call_kwargs["embedding_model_name"] == "custom/embedder"

    @patch("locisimiles.cli.Word2VecRetrievalPipeline")
    @patch("locisimiles.cli.TwoStagePipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_word2vec_pipeline_selection(
        self,
        mock_doc_class,
        mock_two_stage_pipeline,
        mock_word2vec_pipeline,
        temp_dir,
    ):
        """Selecting --pipeline word2vec-retrieval should use the Word2Vec pipeline."""
        from locisimiles.cli import main

        mock_doc_class.return_value = MagicMock()
        mock_doc_class.return_value.__iter__ = MagicMock(return_value=iter([]))
        mock_doc_class.return_value.__len__ = MagicMock(return_value=1)

        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {}
        mock_word2vec_pipeline.return_value = mock_pipeline

        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query\n", encoding="utf-8")
        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,Source\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"
        model_path = temp_dir / "latin.model"
        model_path.write_text("stub", encoding="utf-8")

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(query_csv),
                str(source_csv),
                "-o",
                str(output_path),
                "--pipeline",
                "word2vec-retrieval",
                "--word2vec-model-path",
                str(model_path),
                "--word2vec-interval",
                "2",
                "--word2vec-order-free",
            ],
        ):
            main()

        mock_two_stage_pipeline.assert_not_called()
        mock_word2vec_pipeline.assert_called_once()
        call_kwargs = mock_word2vec_pipeline.call_args[1]
        assert call_kwargs["model_path"] == model_path
        assert call_kwargs["interval"] == 2
        assert call_kwargs["order_free"] is True

    def _run_cli(self, temp_dir, extra_argv):
        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query\n", encoding="utf-8")
        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,Source\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"

        from locisimiles.cli import main

        with patch.object(
            sys,
            "argv",
            ["locisimiles", str(query_csv), str(source_csv), "-o", str(output_path), *extra_argv],
        ):
            return main()

    @patch("locisimiles.cli.TfidfRetrievalPipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_tfidf_pipeline_selection(self, mock_doc_class, mock_tfidf_pipeline, temp_dir):
        """Selecting --pipeline tfidf-retrieval should use TfidfRetrievalPipeline."""
        mock_doc_class.return_value = MagicMock()
        mock_doc_class.return_value.__iter__ = MagicMock(return_value=iter([]))
        mock_doc_class.return_value.__len__ = MagicMock(return_value=1)
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {}
        mock_tfidf_pipeline.return_value = mock_pipeline

        exit_code = self._run_cli(
            temp_dir, ["--pipeline", "tfidf-retrieval", "--tfidf-ngram-max", "2"]
        )

        assert exit_code == 0
        mock_tfidf_pipeline.assert_called_once()
        call_kwargs = mock_tfidf_pipeline.call_args[1]
        assert call_kwargs["ngram_range"] == (1, 2)
        assert call_kwargs["lemmatize"] is True

    @patch("locisimiles.cli.BM25RetrievalPipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_bm25_retrieval_pipeline_selection(
        self, mock_doc_class, mock_bm25_pipeline, temp_dir
    ):
        """Selecting --pipeline bm25-retrieval should use BM25RetrievalPipeline."""
        mock_doc_class.return_value = MagicMock()
        mock_doc_class.return_value.__iter__ = MagicMock(return_value=iter([]))
        mock_doc_class.return_value.__len__ = MagicMock(return_value=1)
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {}
        mock_bm25_pipeline.return_value = mock_pipeline

        exit_code = self._run_cli(
            temp_dir,
            [
                "--pipeline",
                "bm25-retrieval",
                "--bm25-k1",
                "1.2",
                "--bm25-b",
                "0.5",
                "--lexical-disable-lemmatize",
            ],
        )

        assert exit_code == 0
        mock_bm25_pipeline.assert_called_once()
        call_kwargs = mock_bm25_pipeline.call_args[1]
        assert call_kwargs["k1"] == 1.2
        assert call_kwargs["b"] == 0.5
        assert call_kwargs["lemmatize"] is False

    @patch("locisimiles.cli.BM25TwoStagePipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_bm25_two_stage_pipeline_selection(
        self, mock_doc_class, mock_bm25_two_stage, temp_dir
    ):
        """Selecting --pipeline bm25-two-stage should use BM25TwoStagePipeline."""
        mock_doc_class.return_value = MagicMock()
        mock_doc_class.return_value.__iter__ = MagicMock(return_value=iter([]))
        mock_doc_class.return_value.__len__ = MagicMock(return_value=1)
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {}
        mock_bm25_two_stage.return_value = mock_pipeline

        exit_code = self._run_cli(temp_dir, ["--pipeline", "bm25-two-stage"])

        assert exit_code == 0
        mock_bm25_two_stage.assert_called_once()

    @patch("locisimiles.cli.BM25LexicalTwoStagePipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_bm25_lexical_two_stage_pipeline_selection(
        self, mock_doc_class, mock_lexical_pipeline, temp_dir
    ):
        """Selecting --pipeline bm25-lexical-two-stage should use BM25LexicalTwoStagePipeline."""
        mock_doc_class.return_value = MagicMock()
        mock_doc_class.return_value.__iter__ = MagicMock(return_value=iter([]))
        mock_doc_class.return_value.__len__ = MagicMock(return_value=1)
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {}
        mock_lexical_pipeline.return_value = mock_pipeline

        artifact_path = temp_dir / "classifier.joblib"
        artifact_path.write_text("stub", encoding="utf-8")

        exit_code = self._run_cli(
            temp_dir,
            [
                "--pipeline",
                "bm25-lexical-two-stage",
                "--lexical-classifier-path",
                str(artifact_path),
            ],
        )

        assert exit_code == 0
        mock_lexical_pipeline.assert_called_once()
        assert mock_lexical_pipeline.call_args[1]["artifact_path"] == str(artifact_path)

    def test_cli_bm25_lexical_two_stage_requires_artifact_path(self, temp_dir, capsys):
        """--pipeline bm25-lexical-two-stage without --lexical-classifier-path should error."""
        exit_code = self._run_cli(temp_dir, ["--pipeline", "bm25-lexical-two-stage"])
        assert exit_code == 1
        captured = capsys.readouterr()
        assert "--lexical-classifier-path" in captured.err


class TestCLIErrorHandling:
    """Tests for CLI error handling."""

    @patch("locisimiles.cli.TwoStagePipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_pipeline_error(self, mock_doc_class, mock_pipeline_class, temp_dir, capsys):
        """Test that pipeline errors are handled gracefully."""
        from locisimiles.cli import main

        mock_doc_class.return_value = MagicMock()
        mock_doc_class.return_value.__len__ = MagicMock(return_value=1)

        mock_pipeline_class.side_effect = Exception("Model loading failed")

        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query\n", encoding="utf-8")
        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,Source\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(query_csv),
                str(source_csv),
                "-o",
                str(output_path),
            ],
        ):
            result = main()

        # Should return error code
        assert result == 1
        captured = capsys.readouterr()
        assert "Error" in captured.err or "error" in captured.err.lower()


class TestCLIContextualPipelines:
    """Tests for contextual Latin BERT CLI pipeline routing."""

    @patch("locisimiles.cli.LatinBertRetrievalPipeline")
    @patch("locisimiles.cli.TwoStagePipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_contextual_retrieval_pipeline_selection(
        self,
        mock_doc_class,
        mock_two_stage_pipeline,
        mock_contextual_pipeline,
        temp_dir,
    ):
        """Selecting contextual retrieval should initialize LatinBertRetrievalPipeline."""
        from locisimiles.cli import main

        mock_doc_class.return_value = MagicMock()
        mock_doc_class.return_value.__iter__ = MagicMock(return_value=iter([]))
        mock_doc_class.return_value.__len__ = MagicMock(return_value=1)

        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {}
        mock_contextual_pipeline.return_value = mock_pipeline

        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query\n", encoding="utf-8")
        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,Source\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(query_csv),
                str(source_csv),
                "-o",
                str(output_path),
                "--pipeline",
                "latin-bert-retrieval",
                "--latin-bert-model",
                "dummy/model",
                "--latin-bert-max-length",
                "128",
                "--latin-bert-subword-encoder",
                "latin.subword.encoder",
            ],
        ):
            main()

        mock_two_stage_pipeline.assert_not_called()
        mock_contextual_pipeline.assert_called_once()
        call_kwargs = mock_contextual_pipeline.call_args[1]
        assert call_kwargs["model_name"] == "dummy/model"
        assert call_kwargs["max_length"] == 128
        assert call_kwargs["subword_encoder_path"] == Path("latin.subword.encoder")

    @patch("locisimiles.cli.LatinBertTwoStagePipeline")
    @patch("locisimiles.cli.Document")
    def test_cli_contextual_two_stage_selection(
        self,
        mock_doc_class,
        mock_contextual_two_stage,
        temp_dir,
    ):
        """Selecting contextual two-stage should initialize LatinBertTwoStagePipeline."""
        from locisimiles.cli import main

        mock_doc_class.return_value = MagicMock()
        mock_doc_class.return_value.__iter__ = MagicMock(return_value=iter([]))
        mock_doc_class.return_value.__len__ = MagicMock(return_value=1)

        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = {}
        mock_contextual_two_stage.return_value = mock_pipeline

        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query\n", encoding="utf-8")
        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,Source\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(query_csv),
                str(source_csv),
                "-o",
                str(output_path),
                "--pipeline",
                "latin-bert-two-stage",
                "--classification-model",
                "custom/classifier",
            ],
        ):
            main()

        mock_contextual_two_stage.assert_called_once()
        call_kwargs = mock_contextual_two_stage.call_args[1]
        assert call_kwargs["classification_name"] == "custom/classifier"
        assert call_kwargs["subword_encoder_path"] is None

    @patch("locisimiles.cli.Document")
    def test_cli_contextual_model_conflict_errors(self, mock_doc_class, temp_dir, capsys):
        """Contextual pipelines should reject conflicting model source flags."""
        from locisimiles.cli import main

        mock_doc_class.return_value = MagicMock()

        query_csv = temp_dir / "query.csv"
        query_csv.write_text("seg_id,text\nq1,Query\n", encoding="utf-8")
        source_csv = temp_dir / "source.csv"
        source_csv.write_text("seg_id,text\ns1,Source\n", encoding="utf-8")
        output_path = temp_dir / "output.csv"
        model_dir = temp_dir / "local-model"
        model_dir.mkdir()

        with patch.object(
            sys,
            "argv",
            [
                "locisimiles",
                str(query_csv),
                str(source_csv),
                "-o",
                str(output_path),
                "--pipeline",
                "latin-bert-retrieval",
                "--latin-bert-model",
                "custom/model",
                "--latin-bert-model-path",
                str(model_dir),
            ],
        ):
            result = main()

        assert result == 1
        captured = capsys.readouterr()
        assert "provide only one contextual model source" in captured.err.lower()
