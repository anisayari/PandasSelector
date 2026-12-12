import pickle
import unittest
from itertools import permutations

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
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

    def test_intervals_cannot_impersonate_numeric_features_in_a_fitted_model(self):
        frame = pd.DataFrame({1: [-10., 30., -10., 30.], 2: [0., 1., 2., 3.]})
        pipeline = make_pipeline(
            PandasSelector(dtype="float64", return_vector=False), LinearRegression()
        ).fit(frame, [0, 1, 2, 3])
        pipeline = pickle.loads(pickle.dumps(pipeline))
        # Both integers fall into the first interval. A containment lookup
        # would silently feed the model the first feature twice.
        incompatible = frame.set_axis(pd.IntervalIndex.from_breaks([0, 5, 10]), axis=1)
        with self.assertRaisesRegex(ValueError, "changed since fit"):
            pipeline.predict(incompatible)
        self.assertEqual(pipeline.predict(frame[[2, 1]]).round().tolist(), [0, 1, 2, 3])

    def test_typed_column_labels_are_not_parsed_from_strings(self):
        for columns, text in [
            (pd.date_range("2025-01-01", periods=3), "2025-01"),
            (pd.date_range("2025-01-01", periods=3), "2025-01-01"),
            (pd.period_range("2025-01", periods=3, freq="M"), "2025-01"),
            (pd.timedelta_range(pd.Timedelta(days=1), periods=3), "1d"),
        ]:
            with self.subTest(columns=columns, text=text):
                frame = self.frame.set_axis(columns, axis=1)
                selector = PandasSelector(columns=text)
                with self.assertRaises(KeyError):
                    selector.fit(frame)
                with self.assertRaises(KeyError):
                    selector.check_condition(frame, text)
                pd.testing.assert_frame_equal(
                    PandasSelector(columns=text, inverse=True).fit_transform(frame), frame
                )
                typed = PandasSelector(columns=columns[0]).fit(frame)
                self.assertTrue(typed.check_condition(frame, columns[0]))
                pd.testing.assert_series_equal(typed.transform(frame.iloc[:, ::-1]), frame.iloc[:, 0])

    def test_inference_cannot_convert_strings_or_numbers_to_different_feature_labels(self):
        for trained, incoming in [
            (["2025-01-01", "2025-01-02", "2025-01-03"], pd.date_range("2025-01-01", periods=3)),
            (["1d", "2d", "3d"], pd.timedelta_range(pd.Timedelta(days=1), periods=3)),
            (["2025-01", "2025-02", "2025-03"], pd.period_range("2025-01", periods=3, freq="M")),
            ([1, 0, "x"], [True, False, "x"]),
            ([("group", 1), "x", "y"], [("group", True), "x", "y"]),
        ]:
            with self.subTest(trained=trained):
                selector = PandasSelector(inverse=True).fit(self.frame.set_axis(trained, axis=1))
                with self.assertRaisesRegex(ValueError, "changed since fit"):
                    selector.transform(self.frame.set_axis(incoming, axis=1))

    def test_specialized_indexes_after_pickling_and_reordering(self):
        for columns in [
            pd.IntervalIndex.from_breaks([0, 5, 10, 15]),
            pd.date_range("2025-03-29", periods=3, tz="Europe/Paris"),
            pd.CategoricalIndex(["a", "b", "c"], ordered=True),
            pd.MultiIndex.from_tuples([("a", 1), ("a", float("nan")), ("b", 2)]),
            pd.Index([2**53 + 1, 2**53 + 3, 2**53 + 5]),
            pd.Index([True, False, "c"], dtype=object),
        ]:
            with self.subTest(columns=columns):
                frame = self.frame.set_axis(columns, axis=1)
                selected = PandasSelector(columns=[columns[2], columns[1]])
                fitted = pickle.loads(pickle.dumps(clone(selected).fit(frame)))
                for order in permutations(range(3)):
                    actual = fitted.transform(frame.iloc[:, list(order)])
                    pd.testing.assert_frame_equal(actual, frame.iloc[:, [1, 2]], check_freq=False)

    def test_nullable_features_and_repeated_row_index_in_column_transformer(self):
        frame = pd.DataFrame({
            "x": pd.array([1, None, 3], dtype="Int64"),
            "y": pd.array([None, 5, 6], dtype="Int64"),
            "other": ["one", "two", "three"],
        }, index=[21, 21, 17])
        selector = PandasSelector(dtype="Int64", return_vector=False)
        transformer = ColumnTransformer([("numeric", selector, ["x", "y", "other"])])
        if not hasattr(transformer, "set_output"):
            self.skipTest("Pandas output requires scikit-learn 1.2 or newer")
        transformer.set_output(transform="pandas").fit(frame)
        expected = frame[["x", "y"]].add_prefix("numeric__")
        pd.testing.assert_frame_equal(transformer.transform(frame.iloc[:, ::-1]), expected)
