"""Makes the repository root importable during test collection.

`python -m pytest` prepends the current directory to sys.path; the bare
`pytest` command does not. pytest imports this file before collecting tests
and inserts its directory into sys.path, so `import apex` resolves under
either invocation. No test behaviour depends on anything here.
"""
