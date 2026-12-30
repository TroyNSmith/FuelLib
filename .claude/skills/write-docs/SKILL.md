---
name: write-docs
description: Write or change FuelLib documentation, in docs/*.rst or in docstrings. Use when adding or changing a public function, an equation, a literature reference, a CLI option, or a tutorial.
---

# Write FuelLib docs

**Equations live in `docs/`. Docstrings cite the literature.** Every function that computes something has its equation in `docs/`, and no docstring contains one. A change to the math in `fuellib/` therefore changes a page in the same PR.

## Which page

| Change | Page |
|---|---|
| Correlation or mixture rule (`correlate`) | `correlations.rst` |
| GCM property or method (`gcm`) | `group_contribution_methods.rst` |
| Distillation model | `simulation_distillation.rst` |
| How reference data and predictions are combined | `prediction_framework.rst` |
| Reference compounds | `reference_compounds.rst` |
| Units, GCM registry, or a new public module | `source_code.rst` |
| `fl` command | `tutorials_cli.rst`, or the tutorial for that command |
| Comparison with measurements | `validation.rst` |

## Docstrings

Use Google style, without types in `Args:` (they come from the annotations), and with the unit in `Returns:`. Ruff checks the structure. Cite the source in short form, `Author et al. (year) eq. (N)`:

```python
def flash_point_alqaheem(fuel: "Fuel") -> types.Quantity1D:
    """Calculate component flash points.

    Alqaheem and Riazi (2017) eq. (18).

    Args:
        fuel: Fuel object.

    Returns:
        Flash point of each compound in K.
    """
```

## A property section in `correlations.rst`

Sections follow this order. Copy the "Flash point" section as a model.

1. The `Fuel` method that wraps the function, and what its `correlation`, `mixing_rule`, or `basis` argument selects:
   ``Wrapped by :meth:`fuel.comps.rho <fuellib.fuel.components.Components.rho>`.``
2. `.. autofunction:: fuellib.correlate.components.<name>` with `:noindex:`, once per function. The indexed entry is the generated API page.
3. A sentence that introduces the equation and cites its source.
4. The equation in `.. math::`, matching the code term by term, including constants.
5. Every new symbol, the units an empirical equation expects (e.g. "provided :math:`p_{c,i}` in bar"), and the range of validity.

Add a new property to the table at the top of its part of the page as well.

## Notation

- A tilde marks a molar property: `\tilde{C}_{p,i}` is in J/mol/K, `C_{p,i}` in J/kg/K.
- The subscript `i` is a compound, and `j` or `k` a second compound or a group. A mixture property has no subscript: `\rho_i`, `\rho`.
- Put words in subscripts in italics: `T_{\textit{flash},i}`.
- Reuse the symbols already defined on the page: `Y_i` (mass fraction), `X_i` (mole fraction), `M_{w,i}`, `T_{r,i}`, `p_{v,i}`.
- Pages use the symbols of the equations, and code uses the names listed in `contributing.rst` (`temp`, `yi`, `tc`).

## References

- Add the BibTeX entry to `docs/refs.bib`, with a key of the form `author_firsttitleword_year`, e.g. `alqaheem_flash_2017`. Search the file first, since the paper may already be there. Take the entry from the DOI, never from memory.
- Cite with ``Boehm et al.\ :footcite:p:`boehm_blend_2022` ``. The `\ ` removes the space before the number.
- A page that cites anything ends with a "References" section containing `.. footbibliography::`.

## Examples

- Link code with roles: `:func:`, `:meth:`, `:class:`, `:attr:`, `:mod:`. Link pages with `:doc:` and labeled sections with `:ref:`.
- Print quantities with their units using Pint's compact format: `f"{fuel.comps.tc:~P.2f}"`.
- A tutorial page shows the same code as its script in `tutorials/`. Change both, and run the script.
- A `>>>` example in a docstring runs as a test.

## Done when

- `sphinx-build -M html docs docs/_build -W --keep-going` succeeds. `-W` turns warnings, such as an unknown citation or a broken directive, into errors.
- `git ls-files | xargs codespell` passes.
- You have compared each equation you touched with both the code and the source. If you can't open the source, say so in the PR.
- `CHANGELOG.md` has an entry.
