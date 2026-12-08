"""BIG-bench log converter helpers (no network, no log files needed)."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "import_bigbench", Path(__file__).resolve().parents[1] / "scripts" / "import_bigbench_logs.py")
bb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bb)


def test_targets_accept_dict_or_repr():
    assert bb.targets_of({"targets": {"110": {"exact_str_match": 0.0}}}) == ["110"]
    assert bb.targets_of({"targets": "{'1886': {'exact_str_match': 0.0}}"}) == ["1886"]
    assert bb.targets_of({"targets": ["7"]}) == ["7"]


def test_final_question_keeps_only_last_block():
    prompt = ("\nQ: What is 1 plus 2?\n  choice: 3\n  choice: house\nA: 3\n\n"
              "Q: What is 888 plus 998?\n  choice: 1886\n  choice: banana\n  choice: 5382\nA: ")
    assert bb.final_question(prompt) == "What is 888 plus 998? (choices: 1886, banana, 5382)"
    assert bb.final_question("Q: What is 4 plus 4?\nA: ") == "What is 4 plus 4?"
