"""Tests for gene_finder.utils.export_figures."""

import tempfile
import unittest
from unittest.mock import patch

import plotly.graph_objects as go

from gene_finder.utils.export_figures import save_figures


class TestSaveFigures(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def _make_fig(self, height=None):
        fig = go.Figure(data=[go.Scatter(x=[1, 2], y=[3, 4])])
        if height is not None:
            fig.update_layout(height=height)
        return fig

    @patch.object(go.Figure, "write_image")
    def test_saves_valid_figures(self, mock_write):
        figs = {"chart_a": self._make_fig(), "chart_b": self._make_fig()}
        result = save_figures(figs, self.tmpdir)
        self.assertEqual(mock_write.call_count, 2)
        self.assertIsNotNone(result)
        self.assertTrue(result.endswith("figures"))

    @patch.object(go.Figure, "write_image")
    def test_skips_none_values(self, mock_write):
        figs = {"real": self._make_fig(), "empty": None}
        result = save_figures(figs, self.tmpdir)
        mock_write.assert_called_once()
        self.assertIsNotNone(result)

    @patch.object(go.Figure, "write_image")
    def test_skips_non_figure_objects(self, mock_write):
        figs = {"bad": "not a figure", "good": self._make_fig()}
        result = save_figures(figs, self.tmpdir)
        mock_write.assert_called_once()
        self.assertIsNotNone(result)

    @patch.object(go.Figure, "write_image")
    def test_report_prefix_in_filename(self, mock_write):
        figs = {"chart": self._make_fig()}
        save_figures(figs, self.tmpdir, report_prefix="bench")
        call_args = mock_write.call_args
        filepath = call_args[0][0]
        self.assertIn("bench_chart.png", filepath)

    @patch.object(go.Figure, "write_image")
    def test_no_prefix_filename(self, mock_write):
        figs = {"chart": self._make_fig()}
        save_figures(figs, self.tmpdir, report_prefix="")
        call_args = mock_write.call_args
        filepath = call_args[0][0]
        self.assertIn("chart.png", filepath)

    @patch.object(go.Figure, "write_image")
    def test_custom_format(self, mock_write):
        figs = {"chart": self._make_fig()}
        save_figures(figs, self.tmpdir, fmt="svg")
        filepath = mock_write.call_args[0][0]
        self.assertIn("chart.svg", filepath)
        self.assertEqual(mock_write.call_args[1].get("format"), "svg")

    def test_empty_dict_returns_none(self):
        result = save_figures({}, self.tmpdir)
        self.assertIsNone(result)

    def test_all_none_returns_none(self):
        result = save_figures({"a": None, "b": None}, self.tmpdir)
        self.assertIsNone(result)

    @patch.object(go.Figure, "write_image", side_effect=RuntimeError("kaleido not found"))
    def test_write_image_failure_continues(self, mock_write):
        figs = {"a": self._make_fig(), "b": self._make_fig()}
        result = save_figures(figs, self.tmpdir)
        self.assertEqual(mock_write.call_count, 2)
        self.assertIsNone(result)  # No successful saves

    @patch.object(go.Figure, "write_image")
    def test_custom_subdirectory(self, mock_write):
        figs = {"chart": self._make_fig()}
        result = save_figures(figs, self.tmpdir, subdirectory="pdfs")
        self.assertIn("pdfs", result)

    @patch.object(go.Figure, "write_image")
    def test_figure_height_passed(self, mock_write):
        figs = {"chart": self._make_fig(height=800)}
        save_figures(figs, self.tmpdir)
        call_kwargs = mock_write.call_args[1]
        self.assertEqual(call_kwargs.get("height"), 800)

    @patch.object(go.Figure, "write_image")
    def test_default_height_when_not_set(self, mock_write):
        figs = {"chart": self._make_fig()}  # No explicit height
        save_figures(figs, self.tmpdir)
        call_kwargs = mock_write.call_args[1]
        self.assertEqual(call_kwargs.get("height"), 400)  # Default fallback

    @patch.object(go.Figure, "write_image")
    def test_custom_width(self, mock_write):
        figs = {"chart": self._make_fig()}
        save_figures(figs, self.tmpdir, width=1200)
        call_kwargs = mock_write.call_args[1]
        self.assertEqual(call_kwargs.get("width"), 1200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
