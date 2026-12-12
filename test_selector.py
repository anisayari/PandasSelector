import unittest

import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pandas_selector import PandasSelector


class SelectorTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {"age": [20, 40], "a": ["x", "y"], "weight": [55.5, 65.5]},
            index=[19, 3],
        )

    def test_select_names_and_dtype_in_input_order(self):
        selector = PandasSelector(columns=["weight"], dtype="int64")
        pd.testing.assert_frame_equal(
            selector.fit_transform(self.frame), self.frame[["age", "weight"]]
        )

    def test_scalar_name_is_exact_and_preserves_vector_index(self):
        result = PandasSelector(columns="age").transform(self.frame)
        pd.testing.assert_series_equal(result, self.frame["age"])

    def test_no_matches_keeps_row_index(self):
        result = PandasSelector(dtype="complex128").transform(self.frame)
        pd.testing.assert_frame_equal(result, self.frame.iloc[:, :0])

    def test_missing_integer_and_string_labels(self):
        with self.assertRaisesRegex(KeyError, "42, unknown"):
            PandasSelector(columns=[42, "unknown"]).transform(self.frame)
        result = PandasSelector(columns=[42, "a"], inverse=True).transform(self.frame)
        pd.testing.assert_frame_equal(result, self.frame[["age", "weight"]])

    def test_duplicate_labels_select_once_per_position(self):
        frame = pd.DataFrame([[2, 0.1, 4]], columns=[0, 0, 1])
        pd.testing.assert_frame_equal(
            PandasSelector(columns=0).transform(frame), frame.iloc[:, :2]
        )
        pd.testing.assert_series_equal(
            PandasSelector(dtype="float64").transform(frame), frame.iloc[:, 1]
        )

    def test_multiindex_requires_a_complete_column_label(self):
        frame = self.frame.copy()
        frame.columns = pd.MultiIndex.from_tuples(
            [("person", "age"), ("person", "name"), ("size", "weight")]
        )
        result = PandasSelector(columns=("person", "age")).transform(frame)
        pd.testing.assert_series_equal(result, frame.iloc[:, 0])
        multiple = PandasSelector(columns=[("size", "weight"), ("person", "age")])
        pd.testing.assert_frame_equal(multiple.transform(frame), frame.iloc[:, [0, 2]])
        with self.assertRaises(KeyError):
            PandasSelector(columns="person").transform(frame)

    def test_tuple_sequences_and_flat_tuple_labels(self):
        selector = PandasSelector(columns=("age", "weight"))
        pd.testing.assert_frame_equal(selector.transform(self.frame), self.frame.iloc[:, [0, 2]])
        frame = self.frame.copy()
        frame.columns = [("age", "weight"), "a", "weight"]
        pd.testing.assert_series_equal(selector.transform(frame), frame.iloc[:, 0])

    def test_one_shot_selector_cannot_silently_change_between_calls(self):
        selector = PandasSelector(columns=iter(["age"]))
        for _ in range(2):
            with self.assertRaisesRegex(TypeError, "reusable"):
                selector.transform(self.frame)

    def test_two_dimensional_input_for_sklearn(self):
        pipeline = make_pipeline(
            PandasSelector(columns="age", return_vector=False), StandardScaler()
        )
        self.assertEqual(clone(pipeline).fit_transform(self.frame).tolist(), [[-1.0], [1.0]])

    def test_reordered_numeric_labels_cannot_silently_change_predictions(self):
        frame = pd.DataFrame({0: [0, 1, 2, 3], 1: [0, 100, 0, 100]})
        pipeline = make_pipeline(
            PandasSelector(columns=[0, 1], return_vector=False), LinearRegression()
        ).fit(frame, [0, 1, 2, 3])
        expected = pipeline.predict(frame)
        self.assertEqual(pipeline.predict(frame[[1, 0]]).tolist(), expected.tolist())
        self.assertEqual(expected.round().tolist(), [0, 1, 2, 3])

    def test_feature_names_and_refit_follow_the_training_schema(self):
        selector = PandasSelector(columns=["weight", "age"], return_vector=False)
        with self.assertRaises(NotFittedError):
            selector.get_feature_names_out()
        selector.fit(self.frame)
        self.assertEqual(selector.n_features_in_, 3)
        self.assertEqual(selector.feature_names_in_.tolist(), self.frame.columns.tolist())
        self.assertEqual(selector.get_feature_names_out().tolist(), ["age", "weight"])
        with self.assertRaisesRegex(ValueError, "match"):
            selector.get_feature_names_out(["weight", "a", "age"])
        reordered = self.frame[["weight", "age"]].assign(other=2)
        pd.testing.assert_frame_equal(selector.transform(reordered), self.frame[["age", "weight"]])
        self.assertFalse(hasattr(clone(selector), "n_features_in_"))
        selector.set_params(columns=[1]).fit(self.frame.set_axis([1, 2, 3], axis=1))
        self.assertFalse(hasattr(selector, "feature_names_in_"))
        self.assertEqual(selector.get_feature_names_out().tolist(), ["x0"])
        self.assertEqual(selector.get_feature_names_out(["age", "a", "weight"]).tolist(), ["age"])
        with self.assertRaisesRegex(ValueError, "one name"):
            selector.get_feature_names_out(["age"])

    def test_dtype_and_inverse_selection_drift_fail_before_prediction(self):
        with self.assertRaisesRegex(ValueError, "changed since fit"):
            selector = PandasSelector(dtype="float64").fit(self.frame)
            selector.transform(self.frame.astype({"age": "float64", "weight": "int64"}))
        with self.assertRaisesRegex(ValueError, "changed since fit"):
            selector = PandasSelector(columns="a", inverse=True).fit(self.frame)
            selector.transform(self.frame.assign(added=1))

    def test_duplicate_labels_can_be_reused_but_not_ambiguously_reordered(self):
        frame = self.frame.copy()
        frame.columns = ["a", "a", "b"]
        selector = PandasSelector(columns="a").fit(frame)
        pd.testing.assert_frame_equal(selector.transform(frame.copy()), frame.iloc[:, :2])
        for order in [[0, 2, 1], [1, 0, 2]]:
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                selector.transform(frame.iloc[:, order])

    def test_multiindex_reordering_keeps_exact_training_labels(self):
        frame = self.frame.copy()
        frame.columns = pd.MultiIndex.from_tuples(
            [("person", "age"), ("person", "name"), ("size", "weight")]
        )
        selector = PandasSelector(columns=[("person", "age"), ("size", "weight")]).fit(frame)
        pd.testing.assert_frame_equal(selector.transform(frame.iloc[:, ::-1]), frame.iloc[:, [0, 2]])
        self.assertEqual(selector.get_feature_names_out().tolist(), ["x0", "x2"])

    def test_pipeline_feature_names_and_index_are_kept(self):
        pipeline = make_pipeline(
            PandasSelector(columns=["age", "weight"], return_vector=False), StandardScaler()
        ).fit(self.frame)
        self.assertEqual(pipeline.get_feature_names_out().tolist(), ["age", "weight"])
        selector = pipeline[0]
        if hasattr(selector, "set_output"):
            selector.set_output(transform="pandas")
            pd.testing.assert_frame_equal(selector.transform(self.frame), self.frame[["age", "weight"]])

    def test_rejects_non_dataframe(self):
        with self.assertRaises(TypeError):
            PandasSelector().transform([[1, 2]])
