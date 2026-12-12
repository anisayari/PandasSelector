from collections.abc import Iterator

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class PandasSelector(TransformerMixin, BaseEstimator):
    """Select DataFrame columns by name or dtype in the order seen at fit."""

    def __init__(self, dtype=None, columns=None, inverse=False,
                 return_vector=True):
        self.dtype = dtype
        self.columns = columns
        self.inverse = inverse
        self.return_vector = return_vector

    def _labels(self, columns):
        if self.columns is None:
            return []
        # A generator would silently select nothing on the second transform.
        if isinstance(self.columns, Iterator):
            raise TypeError("Pass reusable column labels, for example list(iterator)")
        if isinstance(self.columns, tuple):
            if isinstance(columns, pd.MultiIndex) or self.columns in columns:
                return [self.columns]
        if not pd.api.types.is_list_like(self.columns):
            return [self.columns]
        return self.columns

    def check_condition(self, x, col):
        """Check a single, uniquely named column."""
        cond = (self.dtype is not None and x[col].dtype == self.dtype) or (
            col in self._labels(x.columns)
        )
        return self.inverse ^ cond

    def _selection(self, x):
        if not isinstance(x, pd.DataFrame):
            raise TypeError("Input is not a pandas DataFrame")

        labels = list(self._labels(x.columns))
        # A MultiIndex accepts partial keys in __contains__. Column selection
        # needs full labels, otherwise a name can include unrelated subcolumns.
        columns = x.columns.to_flat_index() if isinstance(x.columns, pd.MultiIndex) else x.columns
        if not self.inverse:
            missing = [label for label in labels if label not in columns]
            if missing:
                raise KeyError("Missing columns: " + ", ".join(map(str, missing)))

        # Use a positional mask so duplicate labels select each column once.
        mask = columns.isin(labels)
        if self.dtype is not None:
            mask |= (x.dtypes == self.dtype).to_numpy()
        if self.inverse:
            mask = ~mask

        return mask

    def fit(self, x, y=None):
        """Learn the selected feature order, including non-string labels."""
        mask = self._selection(x)
        self.n_features_in_ = x.shape[1]
        self._input_columns = x.columns.copy(deep=True)
        self._selection_mask = mask.copy()
        self._selected_dtypes = x.dtypes.iloc[mask].copy()
        if self.n_features_in_ and all(isinstance(name, str) for name in x.columns):
            self.feature_names_in_ = x.columns.to_numpy(dtype=object, copy=True)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    def _align(self, x, mask):
        result = x.iloc[:, mask]
        if not hasattr(self, "_selection_mask"):
            # Keep supporting direct one-off transform calls without fit.
            return result
        expected = self._input_columns[self._selection_mask]
        if self._input_columns.has_duplicates or x.columns.has_duplicates:
            # There is no reliable label-based permutation for repeated names.
            if (not self._input_columns.equals(x.columns) or
                    not (mask == self._selection_mask).all() or
                    not self._selected_dtypes.equals(result.dtypes)):
                raise ValueError("Duplicate column labels require the original schema and selected dtypes")
            return result
        if result.columns.equals(expected):
            return result
        if len(result.columns) == len(expected):
            # Comparing complete tuple labels avoids partial MultiIndex matches.
            indices = result.columns.to_flat_index().get_indexer(expected.to_flat_index())
            if (indices >= 0).all():
                return result.iloc[:, indices]
        raise ValueError("Selected columns changed since fit. Check column names and dtypes or refit the selector")

    def get_feature_names_out(self, input_features=None):
        """Return names in fitted output order, using x0, x1, ... for unnamed inputs."""
        check_is_fitted(self, "n_features_in_")
        learned = getattr(self, "feature_names_in_", None)
        if input_features is None:
            names = learned if learned is not None else ["x%d" % i for i in range(self.n_features_in_)]
        else:
            if isinstance(input_features, str):
                raise ValueError("input_features must be a sequence of feature names")
            names = list(input_features)
            if len(names) != self.n_features_in_ or not all(isinstance(name, str) for name in names):
                raise ValueError("input_features must provide one name per input column")
            if learned is not None and names != learned.tolist():
                raise ValueError("input_features must match feature_names_in_")
        return pd.Index(names, dtype=object).to_numpy()[self._selection_mask]

    def transform(self, x):
        """Select in input order before fit, or in training order after fit."""
        result = self._align(x, self._selection(x))
        if self.return_vector and result.shape[1] == 1:
            return result.iloc[:, 0]
        return result
