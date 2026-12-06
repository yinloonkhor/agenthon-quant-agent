"""7_12: numbers saved as JSON strings."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import support  # noqa: E402


class NumberStrings(unittest.TestCase):
    def test_decimal_strings_are_flagged(self) -> None:
        found = support.json_number_string_problems({"caar.json": {"by_day": {"-1": "-0.00047340", "0": "0.00057649"}}})
        self.assertEqual(len(found), 1)
        self.assertIn("are saved as JSON strings; save JSON numbers", found[0])
        self.assertTrue(support.is_hold(found[0]) if hasattr(support, "is_hold") else
                        any(m in found[0] for m in support.HOLD_MARKS))

    def test_text_fields_and_real_numbers_pass(self) -> None:
        data = {"schema_version": "2.0", "ticker": "1.5", "tenor_label": "0.25", "value": 0.0123, "note": "rate 1.5",
                "rows": [{"cusip_id": "12.34", "x": 1.0}], "one": "3.5"}
        self.assertEqual(support.json_number_string_problems({"r.json": data}), [])


if __name__ == "__main__":
    unittest.main()
