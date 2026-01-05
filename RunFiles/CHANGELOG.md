# Changelog

### Added
- **`to_scalar` helper for safe logging / CSV export**
  - Introduced (and reused across scripts) a small utility function `to_scalar(x)` that converts:
    - torch tensors → Python floats (via `detach().cpu().numpy()`)
    - numpy scalars → Python floats
    - 1-length arrays/lists → Python floats
    - longer sequences → left as-is (to avoid silently corrupting vector values)
  - Used primarily to make DataFrame row writes robust when mixing torch / numpy / python values.

### Fixed
- **scikit-learn compatibility**
  - Updated all `KFold` usages to the new keyword-based API  
    (`KFold(n_splits=..., shuffle=..., random_state=...)`) to support recent sklearn versions.
  - Fixed `DataConversionWarning` by ensuring regression targets are passed as 1D arrays using `y.ravel()`.

- **Regressor handling**
  - Made evaluation scripts robust to different `regressors` tuple formats:
    - `(name, prototype)`  
    - `(name, regP, regF)`
  - When only a prototype is provided, separate P/F regressors are cloned and fitted independently.
  - Ensured regressors are **fitted per fold** and reused consistently for prediction, preventing `NotFittedError`.

- **Tensor / NumPy interoperability**
  - Removed unsafe `torch.tensor(existing_tensor)` patterns (which trigger warnings and can copy incorrectly).
  - Standardized conversion of tensors, numpy arrays, and lists via `to_scalar` when persisting outputs.

- **DataFrame row assignment**
  - Fixed `ValueError: setting an array element with a sequence` by:
    - Converting model outputs to Python scalars (via `to_scalar`) before insertion.
    - Writing DataFrame rows as Python lists instead of heterogeneous NumPy arrays.

- **Sequence length bugs**
  - Prevented accidental overwriting of `seq_len` after handling `alg == 'all'` cases.

### Affected files
- `RunFiles/pred_eval.py`
- `RunFiles/pred_eval_no_alg.py`
- `RunFiles/pred_eval_no_biases.py`
- `RunFiles/pred_eval_no_conf.py`
- `RunFiles/pred_eval_only_alg.py`
- `RunFiles/pred_eval_only_biases.py`
- `RunFiles/pred_eval_only_conf.py`
- `RunFiles/pred_y.py`
- `RunFiles/pred_y_no_alg.py`
- `RunFiles/pred_y_no_biases.py`
- `RunFiles/pred_y_no_conf.py`
- `RunFiles/pred_y_only_alg.py`
- `RunFiles/pred_y_only_biases.py`
- `RunFiles/pred_y_only_conf.py`
- `RunFiles/config.py`

### Notes
- No changes were made to experimental logic or evaluation semantics — changes are focused on robustness and runtime stability.
- `pred_y_onto.py` remains skipped/blocked due to missing `DataFiles/ontoExperimentData/` in the current dataset layout.
