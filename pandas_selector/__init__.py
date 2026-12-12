from collections.abc import Iterator
from numbers import Integral

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

_BOOLEAN = object()


def _label_key(label):
    # Python otherwise treats True as 1 and False as 0, even inside tuples.
    if isinstance(label, tuple):
        return tuple(_label_key(part) for part in label)
    return (_BOOLEAN, bool(label)) if pd.api.types.is_bool(label) else label


def _exact_index(labels):
    # Plain object lookup prevents interval containment, partial date lookup
    # and implicit conversion from strings to timestamps or periods.
    return pd.Index([_label_key(label) for label in labels], dtype=object, tupleize_cols=False)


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
            if isinstance(columns, pd.MultiIndex) or _label_key(self.columns) in _exact_index(columns):
                return [self.columns]
        if not pd.api.types.is_list_like(self.columns):
            return [self.columns]
        return self.columns

    def check_condition(self, x, col):
        """Check a single, uniquely named column."""
        key = _label_key(col)
        try:
            position = _exact_index(x.columns).get_loc(key)
        except KeyError:
            raise KeyError(col) from None
        if not isinstance(position, Integral):
            raise ValueError("check_condition requires a uniquely named column")
        cond = (self.dtype is not None and x.dtypes.iloc[position] == self.dtype) or (
            key in _exact_index(self._labels(x.columns))
        )
        return self.inverse ^ cond

    def _selection(self, x):
        if not isinstance(x, pd.DataFrame):
            raise TypeError("Input is not a pandas DataFrame")

        labels = list(self._labels(x.columns))
        columns = _exact_index(x.columns)
        requested = _exact_index(labels)
        if not self.inverse:
            missing = [labels[i] for i, key in enumerate(requested) if key not in columns]
            if missing:
                raise KeyError("Missing columns: " + ", ".join(map(str, missing)))

        # Use a positional mask so duplicate labels select each column once.
        mask = columns.isin(requested)
        if self.dtype is not None:
            mask |= (x.dtypes == self.dtype).to_numpy()
        if self.inverse:
            mask = ~mask

        return mask, columns

    def fit(self, x, y=None):
        """Learn the selected feature order, including non-string labels."""
        mask, _ = self._selection(x)
        self.n_features_in_ = x.shape[1]
        self._input_columns = x.columns.copy(deep=True)
        self._selection_mask = mask.copy()
        self._selected_dtypes = x.dtypes.iloc[mask].copy()
        if self.n_features_in_ and all(isinstance(name, str) for name in x.columns):
            self.feature_names_in_ = x.columns.to_numpy(dtype=object, copy=True)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    def _align(self, x, mask, incoming):
        if not hasattr(self, "_selection_mask"):
            # Keep supporting direct one-off transform calls without fit.
            return x.iloc[:, mask]
        trained = _exact_index(self._input_columns)
        if trained.has_duplicates or incoming.has_duplicates:
            # There is no reliable label-based permutation for repeated names.
            if (not trained.equals(incoming) or
                    not (mask == self._selection_mask).all() or
                    not self._selected_dtypes.equals(x.dtypes.iloc[mask])):
                raise ValueError("Duplicate column labels require the original schema and selected dtypes")
            return x.iloc[:, mask]

        # Resolve against the original frame and materialize the result once.
        # Each expected label must correspond to one selected input position.
        expected = trained[self._selection_mask]
        if len(expected) == mask.sum():
            positions = incoming.get_indexer(expected)
            if (positions >= 0).all() and mask[positions].all() and pd.Index(positions).is_unique:
                return x.iloc[:, positions]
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
        mask, incoming = self._selection(x)
        result = self._align(x, mask, incoming)
        if self.return_vector and result.shape[1] == 1:
            return result.iloc[:, 0]
        return result
