Installation
------------

CCBlade needs Python 3.10 or newer, ``numpy`` and ``scipy``.  The OpenMDAO components need ``openmdao``.  From a copy of the repository:

.. code-block:: bash

   $ pip install .

This compiles the core, for which a C++ compiler is needed: Visual Studio or its Build Tools on Windows, the command line tools of Xcode on macOS, gcc or clang on Linux.  With conda everything, including the compiler, comes from conda-forge:

.. code-block:: bash

   $ conda env create -f environment.yml
   $ conda activate ccblade
   $ pip install . --no-build-isolation --no-deps

Run the tests with:

.. code-block:: bash

   $ pip install ".[test]"
   $ pytest
