Installation
============

RapidFuzz can be installed with ``pip`` or ``conda``. Python 3.11 or later is required.

using pip
---------

RapidFuzz can be installed with ``pip``:

.. code-block:: sh

   pip install rapidfuzz

Pre-built binaries (wheels) are available for the common platforms, so no compiler is needed. If the C++ extension
can not be built on your platform, RapidFuzz falls back to a pure Python implementation. See :doc:`guides/python_fallback` for the differences between the two.

.. raw:: html

   <div class="admonition error">
     <p class="admonition-title">failure "ImportError: DLL load failed"</p>
     <p>
     On Windows this means the Visual C++ runtime is missing or outdated. Install the latest
     <a class="reference external" href="https://support.microsoft.com/en-us/help/2977003/the-latest-supported-visual-c-downloads">Visual C++ redistributable</a>.</p>
   </div>


using conda
-----------

RapidFuzz can be installed with ``conda``:

.. code-block:: sh

   conda install -c conda-forge rapidfuzz


from git
--------

RapidFuzz can be built directly from the GitHub repository. This requires a C++17 capable compiler.

.. code-block:: sh

   git clone --recursive https://github.com/rapidfuzz/rapidfuzz.git
   cd rapidfuzz
   pip install .
