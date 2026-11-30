"""Shared pytest setup.

Use matplotlib's non-interactive "Agg" backend for every test. On Windows the
default Tk backend can crash Python when the dashboard tests create figures in
a background thread.
"""

import matplotlib

matplotlib.use("Agg")
