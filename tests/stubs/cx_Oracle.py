"""Minimal cx_Oracle stub so master's application code imports in tests.

cx-Oracle 8.3.0 (deprecated, superseded by python-oracledb) ships no pip wheel
for this platform and its sdist requires the Oracle client libraries to build,
so it cannot be installed in this dev environment. The framework imports
``cx_Oracle`` at module level but only calls ``cx_Oracle.connect()`` at
runtime — never in tests — so this stub makes ``import cx_Oracle`` succeed and
makes a mistaken ``connect()`` fail loudly.
"""


def connect(*args, **kwargs):
    raise RuntimeError(
        "cx_Oracle stub: Oracle connections are unavailable in tests"
    )


# Any other cx_Oracle attribute the import chain might reference.
__version__ = "0.0.0-stub"
