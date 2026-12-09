# AxionBloch repository rules

1. **Use explicit imports and consistent aliases.** In Python code, including examples, name the dependencies you use. For packages and symbols listed in [dependency.py](axionbloch/dependency.py), follow the same aliases and import targets. For example, use `from astropy import units as unit` and write `200 * unit.MHz`. Import project-defined quantities by name, such as `from axionbloch.dependency import ppm`. Avoid wildcard imports in new code.

2. **Capitalize acronyms in names.** Use uppercase letters for acronyms in variable and function names. For example, use `FWHM` instead of `fwhm`.
