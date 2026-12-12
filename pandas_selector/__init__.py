from collections.abc import Iterator

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class PandasSelector(TransformerMixin, BaseEstimator):
    """Select DataFrame columns by name or dtype, preserving input order."""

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

    def fit(self, x, y=None):
        return self

    def transform(self, x):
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

        result = x.iloc[:, mask]
        if self.return_vector and result.shape[1] == 1:
            return result.iloc[:, 0]
        return result
