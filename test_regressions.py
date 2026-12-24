"""Regression checks for augmentation pairing, preprocessing leakage and ZIP contracts."""
from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.model_selection import StratifiedKFold

from package_submission import FILES
from run_experiments import LABELS, augmented_fusion_training
from run_final_analysis import mix_branches
from run_ocr_quality_gate import expert_models, oof_base
from run_reproduction import source_files


class RegressionTests(unittest.TestCase):
    def test_augmented_rows_keep_modalities_and_labels_paired(self):
        text = csr_matrix([[1, 2], [3, 4], [5, 6]])
        image = np.asarray([[10.], [20.], [30.]])
        aug = image + 1
        y = np.asarray(LABELS)
        features, labels = augmented_fusion_training(text, image, aug, y, weight=.5)
        self.assertEqual(features.shape, (6, 3))
        np.testing.assert_array_equal(features.toarray()[:, :2], np.tile(text.toarray(), (2, 1)))
        np.testing.assert_array_equal(features.toarray()[:, 2], np.r_[image[:, 0], aug[:, 0]] * .5)
        np.testing.assert_array_equal(labels, np.tile(y, 2))

    def test_augmented_rows_reject_unpaired_input(self):
        with self.assertRaises(ValueError):
            augmented_fusion_training(csr_matrix(np.ones((3, 2))), np.ones((3, 2)),
                                      np.ones((2, 2)), np.asarray(LABELS))

    def test_oof_vocabularies_exclude_each_held_out_fold(self):
        y = np.tile(np.asarray(LABELS), 6)
        splits = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
        markers = ["holdalpha", "uniquebeta", "raregamma"]
        documents = np.asarray(["common document category " + label for label in y], dtype=object)
        for (_, held_out), marker in zip(splits, markers):
            documents[held_out] = [documents[i] + " " + marker for i in held_out]
        captured = []

        def capture():
            models = expert_models()
            captured.append(models)
            return models

        with patch("run_ocr_quality_gate.expert_models", side_effect=capture):
            probs = oof_base(documents, documents, np.arange(len(y)*2).reshape(-1, 2), y, 42, folds=3)
        self.assertEqual(len(captured), 3)
        for models, marker in zip(captured, markers):
            for model in models[:2]:
                union = model.named_steps["tfidf"]
                word = dict(union.transformer_list)["word"]
                char = dict(union.transformer_list)["char"]
                self.assertNotIn(marker, word.vocabulary_)
                self.assertNotIn(marker[:5], char.vocabulary_)
        for p in probs:
            np.testing.assert_allclose(p.sum(axis=1), 1.)

    def test_submission_includes_reproduction_inputs(self):
        self.assertTrue({Path(".gitignore"), Path("test_regressions.py"),
                         Path("artifacts/probability_ensemble_test_predictions.csv"),
                         Path("artifacts/final_ablation_table.tex"),
                         Path("artifacts/final_case_analysis.tex"),
                         Path("artifacts/quality_gate_summary.tex")} <= set(FILES))
        self.assertEqual(len(FILES), len(set(FILES)))
        self.assertTrue(all(p.is_file() for p in source_files(Path(__file__).resolve().parent)))

    def test_ablated_probabilities_renormalize_remaining_weights(self):
        probabilities = {"a": np.asarray([[.8, .1, .1]]), "b": np.asarray([[.1, .8, .1]])}
        np.testing.assert_allclose(mix_branches(probabilities, {"b": .25}), probabilities["b"])
        np.testing.assert_allclose(mix_branches(probabilities, {"a": .5, "b": .25}),
                                   np.asarray([[.5666666666666667, .3333333333333333, .1]]))


if __name__ == "__main__":
    unittest.main()
