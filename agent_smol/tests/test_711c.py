"""7_11c: output checks for a ranked table (blank ranks next to ranked rows, tied ranks the task never allows) and for
numbers saved as formatted text ('0.02%', '$655.24', '24,799,876') when the task asks for numbers."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import support  # noqa: E402

try:
    import pandas as pd

    HAVE_STACK = True
except ImportError:
    HAVE_STACK = False


def out_dir(files: dict) -> pathlib.Path:
    out = pathlib.Path(tempfile.mkdtemp())
    for name, content in files.items():
        (out / name).write_text(content, encoding="utf-8")
    return out


def frames(out: pathlib.Path) -> dict:
    return {p.name: pd.read_csv(p) for p in out.glob("*.csv")}


TASK = "For each date, sort by signal descending and assign `alpha_rank` from 1 through 3. Save decimal returns."


@unittest.skipUnless(HAVE_STACK, "pandas needed")
class RankCover(unittest.TestCase):
    def test_blank_ranks_flagged_and_hold(self):
        out = out_dir({"alpha_panel.csv": "asof_date,ticker,final_signal,alpha_rank\n"
                       "2024-01-31,A,0.3,1\n2024-01-31,B,0.1,2\n2024-01-31,C,-0.2,3\n"
                       "2024-02-29,A,,\n2024-02-29,B,,\n2024-02-29,C,,\n"})
        found = support.rank_cover_problems(frames(out), TASK)
        self.assertEqual(len(found), 1)
        self.assertIn("2024-02-29", found[0])
        self.assertTrue(support.holds_finish(found[0]))

    def test_tied_ranks_flagged_unless_task_allows(self):
        out = out_dir({"rankings.csv": "scenario,ticker,rank_sell\nbase,A,1\nbase,B,2\nbase,C,2\n"
                       "stress,A,1\nstress,B,2\nstress,C,3\n"})
        found = support.rank_cover_problems(frames(out), TASK)
        self.assertEqual(len(found), 1)
        self.assertIn("scenario base", found[0])
        self.assertTrue(support.holds_finish(found[0]))
        self.assertEqual(support.rank_cover_problems(frames(out), TASK + " Ties share the same rank."), [])

    def test_clean_and_summary_columns_pass(self):
        out = out_dir({"r.csv": "asof_date,ticker,alpha_rank,best_rank,worst_rank\n"
                       "2024-01-31,A,1,1,2\n2024-01-31,B,2,1,3\n2024-01-31,C,3,2,3\n"
                       "2024-02-29,A,2,1,1\n2024-02-29,B,1,1,1\n2024-02-29,C,3,1,1\n"})
        self.assertEqual(support.rank_cover_problems(frames(out), TASK), [])

    def test_spec_problems_reports_it(self):
        out = out_dir({"alpha_panel.csv": "asof_date,ticker,alpha_rank\n2024-01-31,A,1\n2024-01-31,B,\n"
                       "2024-01-31,C,2\n"})
        self.assertTrue(any("every row of a ranked table gets a rank 1..N" in p
                            for p in support.spec_problems(out, TASK)))


@unittest.skipUnless(HAVE_STACK, "pandas needed")
class FormattedText(unittest.TestCase):
    def test_percent_and_dollar_text_flagged(self):
        out = out_dir({"fund.csv": "ticker,premium_discount,closing_price,volume\nSPY,0.02%,$655.24,\"24,799,876\"\n"
                       "XLK,0.01%,$134.91,\"9,812,001\"\n"})
        found = support.formatted_text_problems(out, "Treat percentages as decimal ratios; dollars are numeric.")
        self.assertEqual(len(found), 1)  # one finding per file
        self.assertIn("premium_discount", found[0])
        self.assertTrue(all(support.holds_finish(p) for p in found))

    def test_plain_numbers_and_labels_pass(self):
        out = out_dir({"fund.csv": "ticker,premium_discount,closing_price,id\nSPY,0.0002,655.24,12\nXLK,0.0001,134.91,13\n"})
        self.assertEqual(support.formatted_text_problems(out, "Use decimal ratios."), [])

    def test_no_number_wording_no_check(self):
        out = out_dir({"fund.csv": "ticker,share\nSPY,2%\nXLK,1%\n"})
        self.assertEqual(support.formatted_text_problems(out, "Write the table as shown."), [])


if __name__ == "__main__":
    unittest.main()
