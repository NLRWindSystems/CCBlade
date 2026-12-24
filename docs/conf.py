project = "CCBlade"
author = "NREL WISDEM Team"
copyright = "2013-2026, NREL"
version = release = "2.0"

extensions = ["sphinx.ext.autodoc", "sphinx.ext.autosummary", "sphinx.ext.mathjax", "sphinx.ext.napoleon", "sphinx.ext.viewcode", "sphinxcontrib.bibtex"]
bibtex_bibfiles = ["references.bib"]
autodoc_member_order = "bysource"
autosummary_generate = False
numfig = True
exclude_patterns = ["_build"]
html_theme = "alabaster"
