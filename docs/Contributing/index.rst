Contributing
============

Interested in contributing to RapidFuzz? Want to report a bug?
Before you do, please read the following guidelines.

Submission context
-------------------

Got a question or problem?
^^^^^^^^^^^^^^^^^^^^^^^^^^

For questions, please open an issue in the
`issue tracker <https://github.com/rapidfuzz/rapidfuzz/issues>`__.
Before doing so, please check the documentation and search existing issues,
since your question might already be answered there.


Found a bug?
^^^^^^^^^^^^

If you found a bug in the source code, you can help us by submitting an issue
to the `issue tracker <https://github.com/rapidfuzz/rapidfuzz/issues>`__
in our GitHub repository. Even better, you can submit a Pull Request with a fix.
However, before doing so, please read the :ref:`submission-guidelines`.

Please briefly describe how you ran into the problem: what you were doing and
roughly what kind of input caused it. One or two sentences are enough. This
helps us prioritize fixes that affect real users.

Found a security issue?
^^^^^^^^^^^^^^^^^^^^^^^

Please do not open a public issue. Follow the instructions in
`SECURITY.md <https://github.com/rapidfuzz/RapidFuzz/blob/main/SECURITY.md>`__
instead.

Missing a feature?
^^^^^^^^^^^^^^^^^^

You can request a new feature by submitting an issue to our GitHub Repository.
If you would like to implement a new feature, please submit an issue with a
proposal for your work first, to be sure that it is of use for everyone.
Please consider what kind of change it is:

* For a **major feature**, first open an issue and outline your proposal so
  that it can be discussed. This will also allow us to better coordinate our
  efforts, prevent duplication of work, and help you to craft the change so
  that it is successfully accepted into the project.

* **Small features and bugs** can be crafted and directly submitted as a Pull
  Request. However, there is no guarantee that your feature will make it into
  ``main``, as it's always a matter of opinion whether it benefits the
  overall functionality of the project.

.. _submission-guidelines:

Submission guidelines
---------------------

Submitting an issue
^^^^^^^^^^^^^^^^^^^

Before you submit an issue, please search the issue tracker, maybe an issue for
your problem already exists and the discussion might inform you of workarounds
readily available.

Submitting a pull request
^^^^^^^^^^^^^^^^^^^^^^^^^

RapidFuzz is maintained in spare time, so review time is limited. To help us
spend it where it matters:

* **Explain the real-world context.** For bug fixes, describe how the problem
  shows up in actual usage. Documentation and typo fixes don't need this.

* **Hypothetical edge cases may be closed.** Fixes for problems that were found
  through automated analysis or tooling and that have no realistic trigger
  (for example, passing values far outside any practical range) may be closed
  without a detailed review. This is not a judgement on whether the issue is
  technically correct. If you later run into it in practice, comment on the
  pull request with a short description of the situation and we will
  happily take another look.

* **Crashes and incorrect results always get a look.** If plausible input leads
  to a crash, memory corruption or wrong results, please report it even if you
  found it with a tool.

* **AI-assisted contributions** are welcome, as long as a human has reviewed
  and understood the change and can answer questions about it. Please mention
  it if a substantial part of the change was generated.

* **Keep changes focused.** One fix or feature per pull request, with tests
  where it makes sense.

