# Perp export display helpers

This source extension provides plain-language descriptions and currency display
for local status exports. It removes the original display's runtime import and
private run-directory defaults. Invalid and nonfinite currency values display as
`unavailable`; finite values keep the original formatting.

Run the focused check from this directory with Python 3.11 or later:

```console
python -B check_display.py
```

The check passed on Windows Python 3.14 in a fresh copy. It imports the display,
checks malformed values and verifies that runtime and ledger modules stay
unloaded. It creates no window and reads no export files. Python's Tkinter module
must be available for the display import. No extra Python package is required.

The included `core.py` supplies asset descriptions and retains the original
research arithmetic and policy functions. Two input guards now reject malformed
nested candle and margin mappings with `ValueError`. A separate fresh-folder
check passed fifteen malformed mapping cases and valid candle, margin and zero
boundaries. To run that focused check:

```console
python -B check_shapes.py
```

Source comparison confirmed that only `candles` and `margin` changed; all other
functions and constants remain unchanged. The original display check was not
repeated after this repair. These checks establish import/format and input-shape
behavior. They do not validate strategy performance or the full engine. No
ledger, runtime worker, market client, fee receipt or experiment book is included.

The original fourteen-file group received explicit private review dispositions:
eleven source/config/test/documentation files were read; three private frozen
experiment and fee documents were excluded without opening their contents.
Original ledger/recovery suites were read and remain unexecuted under the current
no-replay scope. Frozen rules, canonical source and running experiments are
unchanged. This check does not qualify the native window, file readers, strategy
performance or a complete paper-trading application.

The display's sample directories live under `perp_comparisons/sample-exports`.
No sample export is supplied. Original source attribution is the project's
`kalshi_perp_comparisons` package. The included source had no license header;
the accompanying proprietary publication terms apply to this export.
