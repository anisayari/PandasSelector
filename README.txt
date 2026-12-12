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
