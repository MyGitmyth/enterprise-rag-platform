import importlib.util
import unittest
from pathlib import Path

def load_evaluation_run():
    path=Path(__file__).resolve().parents[1]/"evaluation"/"run.py"
    spec=importlib.util.spec_from_file_location("evaluation_run",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

evaluation_run=load_evaluation_run()

class ReciprocalRankTests(unittest.TestCase):
    def test_rank_one_scores_one(self):
        self.assertEqual(evaluation_run.reciprocal_rank(["leave.md","security.md"],"leave.md"),1.0)
    def test_rank_three_scores_a_third(self):
        retrieved=["security.md","travel.md","leave.md"]
        self.assertAlmostEqual(evaluation_run.reciprocal_rank(retrieved,"leave.md"),1/3)
    def test_miss_scores_zero(self):
        self.assertEqual(evaluation_run.reciprocal_rank(["security.md","travel.md"],"leave.md"),0.0)
        self.assertEqual(evaluation_run.reciprocal_rank([],"leave.md"),0.0)
    def test_first_match_wins_when_source_repeats(self):
        retrieved=["security.md","leave.md","leave.md"]
        self.assertAlmostEqual(evaluation_run.reciprocal_rank(retrieved,"leave.md"),1/2)
    def test_mrr_averages_answerable_rows_only(self):
        rows=[{"expected_source":"leave.md","reciprocal_rank":1.0},
              {"expected_source":"travel.md","reciprocal_rank":1/3},
              {"expected_source":"security.md","reciprocal_rank":0.0},
              {"expected_source":None,"reciprocal_rank":None}]
        self.assertAlmostEqual(evaluation_run.mean_reciprocal_rank(rows),(1+1/3)/3)
    def test_mrr_with_no_answerable_rows_is_zero(self):
        rows=[{"expected_source":None,"reciprocal_rank":None}]
        self.assertEqual(evaluation_run.mean_reciprocal_rank(rows),0.0)

if __name__=="__main__":
    unittest.main()
