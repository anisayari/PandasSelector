import unittest

import pandas as pd
from sklearn.base import clone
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

    def test_rejects_non_dataframe(self):
        with self.assertRaises(TypeError):
            PandasSelector().transform([[1, 2]])
