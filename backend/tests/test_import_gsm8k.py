"""GSM8K converter rules (no network) and the offline analyst's note on non-monotonic curves."""
import importlib.util
from pathlib import Path

from app.agent.offline import _peak_note

_spec = importlib.util.spec_from_file_location(
    "import_gsm8k", Path(__file__).resolve().parents[1] / "scripts" / "import_gsm8k_leaderboard.py")
gsm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gsm)


def test_answer_extraction_matches_harness_rule():
    assert gsm.extract("48/2 = <<48/2=24>>24 clips in May.\n#### 72") == "72"
    assert gsm.extract(" So the total is 1,234 dollars.\n#### 1,234\n\nQuestion:") == "1234"   # commas removed
    assert gsm.extract("#### -5") == "-5"
    assert gsm.extract("The answer is 18.") == ""          # no '####': no answer, scored as wrong
    assert gsm.extract("#### 3\n#### 4") == "3"             # first match, as in the harness


def test_digit_groups():
    assert gsm.digit_group("7") == gsm.digit_group("42") == "GSM8K, 1-2 digit answer"
    assert gsm.digit_group("-120") == "GSM8K, 3 digit answer"
    assert gsm.digit_group("18000") == "GSM8K, 4+ digit answer"
    assert gsm.digit_group("12.5") == "GSM8K, 1-2 digit answer"


def test_peak_note_for_curve_that_falls_again():
    models = ["a", "b", "c", "d"]
    assert _peak_note({"values": [0.1, 0.2, 0.3, 0.4], "monotonic": True}, models) == ""
    note = _peak_note({"values": [0.01, 0.08, 0.16, 0.08], "monotonic": False}, models)
    assert "peaks at c" in note and "falls" in note
