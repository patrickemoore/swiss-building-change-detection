# Contributing

This is a finished course project, so it is not looking for new features, but bug reports and
fixes are welcome.

1. Open an issue that describes the problem and how to reproduce it.
2. For a fix, install the development tools:

   ```bash
   uv pip install -e ".[dev,notebook]"
   pre-commit install
   ```

3. Make sure these pass before you push. The [README](README.md#development) lists every check, and [Testing](README.md#testing) the tests.

   ```bash
   ruff check
   ruff format --check
   mypy
   pytest
   ```
