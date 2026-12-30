---
name: write-tests
description: Write or change FuelLib tests. Use when adding a test, fixing a bug, adding or changing a property prediction, or when tests/test_accuracy.py fails.
---

# Write FuelLib tests

Test behavior through the public interface: `Fuel`, `Fuel.comps`, `Fuel.mix`, a `correlate` function, or the `fl` command. Add to the existing `tests/test_*.py` file for the module, and write new tests in pytest style, even in files that still use `unittest.TestCase`.

## What to assert

The expected value must be able to disagree with the code. In order of preference:

1. **A relation that must hold**: mass fractions sum to 1, a mixture of one compound has that compound's property, a mixture density lies between those of its compounds, a round trip such as `comps.x2y` after `comps.y2x` returns its input.
2. **A value from an independent source**: a worked example or table in the paper, or a measurement. Name the source and its equation or table in the docstring.

A number copied from FuelLib's own output only shows that the code has not changed. That is the job of the accuracy baselines, so keep such numbers out of the other tests.

## How to write it

- Name the test for the behavior (`test_density_decreases_with_temperature`), and state it in the docstring.
- Compare magnitudes in explicit units: `value.to("kg/m^3").magnitude == pytest.approx(...)`. If the default tolerance is too tight, say why in a comment, e.g. the rounding of the published value.
- Pass `use_ref_props=False` when testing a GCM or correlation. Otherwise measured reference values can replace the predictions under test.
- Use `@pytest.mark.parametrize` for tests that differ only in inputs and expected values.
- Use a small fuel such as `heptane` or `heptane_decane`, and a `posf*` fuel only when the behavior needs many compounds.
- Give each piece of logic one test at the layer that owns it. A `Fuel.comps` or `Fuel.mix` wrapper needs at most one case showing that it passes its arguments through.
- See every new test fail once: write it before the fix, or break the code briefly.

## Accuracy baselines

`tests/test_accuracy.py` compares the error of each prediction against measurements with the error stored in `tests/baseline_predictions/mixture_baseline.csv`. It fails when an error grows, and passes when errors shrink or stay the same.

Never run `generate_baseline.py` or edit the CSV on your own initiative, even if the new values are correct. Baselines change over two PRs:

1. **The change**, with the old baselines. If the accuracy test fails, leave it failing, so that CI records what moved. List each affected fuel and property in the PR with its baseline and new error (the test prints both), and explain the cause.
2. **The new baselines**, only when a maintainer asks for them. Regenerate just the affected rows, e.g. `python tests/baseline_predictions/generate_baseline.py -f decane -p density`, and put nothing else in the PR.

## Done when

- The new tests pass, and each has been seen failing.
- The full `pytest` run passes, or the only failures are accuracy regressions listed in the PR.
