import json
import unittest
from pathlib import Path
from audit_results import audit, summary
from scripts.run_local_repair_search import compare_progress, select_ranked_candidates
from scripts.manual_local_repair import build_edited_message, replay_contains_edit


def compare(old, new, success=False):
    return compare_progress(summary(dict(states=old.split(), success=False)),
                            summary(dict(states=new.split(), success=success)))["reason"]


class TestReplay(unittest.TestCase):
    def test_aggregate(self):
        data = Path(__file__).resolve().parents[1] / "examples/results.json"
        report = audit(json.loads(data.read_text()))
        self.assertEqual(report["attempts"], 13)
        self.assertEqual(report["outcomes"], dict(answer_success=3, progress_only=2, no_progress=3))
        self.assertEqual(report["reason_changes"], [(5, 1, "completed_count_increased", "task_newly_successful")])

    def test_success_priority(self):
        self.assertEqual(compare("achieved missed", "partial achieved", True), "task_newly_successful")

    def test_noncontiguous_frontier(self):
        self.assertEqual(compare("achieved missed", "partial achieved"), "achieved_frontier_increased")

    def test_regression_priority(self):
        self.assertEqual(compare("missed missed achieved", "achieved achieved missed"), "achieved_frontier_regressed")

    def test_partial(self):
        self.assertEqual(compare("achieved missed", "achieved partial"), "next_milestone_partial_improved")

    def test_count(self):
        self.assertEqual(compare("missed achieved", "achieved achieved"), "completed_count_increased")

    def test_ranking(self):
        payload = {"adjudication_stage": {"root_cause_candidates": [{"rank": 2}, {"rank": 1}]}}
        self.assertEqual(select_ranked_candidates(payload, 1), [{"rank": 1}])

    def test_branch(self):
        msg = {"response": {"chat_message": {"source": "A", "content": "old"}}}
        changed = build_edited_message(msg, "new")
        session = {"current_session": 1, "message_history": {
            "0": [{"timestamp": 13, "message": msg}],
            "1": [{"timestamp": 41, "message": changed}]}}
        self.assertTrue(replay_contains_edit(session, "new"))
        self.assertFalse(replay_contains_edit(session, "old"))
        self.assertEqual(msg["response"]["chat_message"]["content"], "old")

    def test_empty(self):
        self.assertFalse(replay_contains_edit({}, "replacement"))
