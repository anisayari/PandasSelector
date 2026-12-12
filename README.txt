PandasSelector
==============

Select columns in a scikit-learn pipeline without losing the DataFrame index.
Install with `python -m pip install .`, then use, for example,

    from pandas_selector import PandasSelector
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipeline = make_pipeline(
        PandasSelector(columns=["height", "weight"], return_vector=False),
        StandardScaler(),
    )
    scaled = pipeline.fit_transform(frame)

Selection includes columns matching either the given labels or the exact
`dtype`, in the training frame's order. A single label is accepted. Missing requested
labels raise KeyError. With `inverse=True`, matching columns are excluded
and absent labels are ignored.

After `fit`, the selector restores training order even if inference columns
arrive in a different order. If the set of selected labels changes, for
example when two dtypes are swapped, transformation fails before passing the
wrong features to the next estimator. Refit the pipeline when the intended
schema changes. Calling `transform` directly without fitting keeps the
original one-off behavior and uses input order.

The selector compares complete column keys. For a timestamp, period,
duration or interval, pass the actual key, for example
`PandasSelector(columns=pd.Timestamp("2025-01-01"))`. A partial date,
a date string or a number inside an interval does not select that column.
Boolean labels are distinct from integers, including in tuple keys.
This prevents several training features from being routed to the same
input position when inference uses a different kind of index.

For repeated labels, preserve the original column order and selected
dtypes. Reordering two columns with identical names and identical dtypes
cannot be detected. Give them distinct labels where possible.

Use `get_feature_names_out()` after fitting to inspect the selected names.
For non-string labels, the default names follow scikit-learn's positional
convention (`x0`, `x1`, ...) or you can pass one name per original column.

For MultiIndex columns, use a complete tuple label such as
`columns=("person", "age")`, or a list of tuples for multiple columns.
On a plain index a tuple is a sequence unless it is itself a column label.
Use a list instead of a one-shot iterator so repeated transforms agree.

A single selected column returns a Series by default. Pass
`return_vector=False` for estimators requiring two dimensions. Zero matches
produce an empty DataFrame with the original index.

Run the tests with `python -m unittest -v`.
