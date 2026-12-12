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
`dtype`, in the input order. A single label is accepted. Missing requested
labels raise KeyError. With `inverse=True`, matching columns are excluded
and absent labels are ignored.

For MultiIndex columns, use a complete tuple label such as
`columns=("person", "age")`, or a list of tuples for multiple columns.
On a plain index a tuple is a sequence unless it is itself a column label.
Use a list instead of a one-shot iterator so repeated transforms agree.

A single selected column returns a Series by default. Pass
`return_vector=False` for estimators requiring two dimensions. Zero matches
produce an empty DataFrame with the original index.

Run the tests with `python -m unittest -v`.
