# Contributing to this project

Glad that you are considering contributing!
Contributions of all kinds are welcome: bug reports, documentation improvements,
examples, and code contributions.

## Reporting bugs and requesting features

Please open a GitHub issue and include:

- A clear description of the problem or request
- Your OS, Python version, and compiler (if relevant)
- Steps to reproduce the issue
- Error messages or stack traces, if any

Minimal reproducible examples are greatly appreciated.

## Development workflow

1. Fork the repository on GitHub
2. Create a new branch from `main`
3. Make your changes
4. Run tests locally
5. Open a pull request (PR) to `main`

Please keep PRs focused on a single issue or feature.

## Code formatting and style

These guidelines apply to human contributors and AI agents, including when
writing examples. See also the [repository rules](AGENTS.md).

1. **Use explicit imports and consistent aliases.** Follow the import targets
   and aliases in [dependency.py](axionbloch/dependency.py). Import project
   quantities by name, such as `from axionbloch.dependency import ppm`.
   Avoid wildcard imports.
2. **Capitalize acronyms in names.** Use `FWHM` instead of `fwhm` in variable
   and function names.
3. **Use Astropy quantities for physical values where practical.** Import
   `from astropy import units as unit` and write `duration = 1 * unit.hour`
   and `rate = 0.1 * unit.Hz`, including in configuration dictionaries.
   When a numerical routine needs plain numbers, convert explicitly with
   `rate.to_value(unit.Hz)` and document the units of any saved values.

We use pre-commit to enforce formatting:

- Python: Black, Ruff
- C/C++: clang-format

Please install hooks before contributing:
```bash
pre-commit install
```
