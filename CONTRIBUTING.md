# Contributing Guide For BLIP-3D

This page lists the operational governance model of this project, as well as the recommendations and requirements for how to best contribute to BLIP-3D. We strive to obey these as best as possible. As always, thanks for contributing – we hope these guidelines make it easier and shed some light on our approach and processes.

# Governance Model

## Community Based

The intent and goal of open sourcing this project is to increase the contributor and user base. The governance model is one where new project leads (`admins`) will be added to the project based on their contributions and efforts, a so-called "do-acracy" or "meritocracy" similar to that used by all Apache Software Foundation projects.

# Getting started

Read the [README](README.md) for what the project contains and how to install, train, and generate. Clone the repository with its submodule:

```bash
git clone --recursive https://github.com/SalesforceAIResearch/BLIP-3D.git
```

Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

# Issues, requests & ideas

Use the [GitHub Issues](https://github.com/SalesforceAIResearch/BLIP-3D/issues) page to submit issues, enhancement requests, and discuss ideas.

Report security vulnerabilities through the [security process](SECURITY.md). Do not disclose a vulnerability in a public GitHub issue before it has been addressed.

### Bug Reports and Fixes
-  If you find a bug, please search for it in the [Issues](https://github.com/SalesforceAIResearch/BLIP-3D/issues), and if it isn't already tracked, [create a new issue](https://github.com/SalesforceAIResearch/BLIP-3D/issues/new). Include the command or configuration, the expected and observed behavior, and enough environment details to reproduce the problem. Even if an Issue is closed, feel free to comment and add details, it will still be reviewed.
-  Issues that have already been identified as a bug (note: able to reproduce) will be labelled `bug`.
-  If you'd like to submit a fix for a bug, [send a Pull Request](#creating-a-pull-request) and mention the Issue number.
  -  Describe how you checked the fix.

### New Features
-  If you'd like to add new functionality to this project, describe the problem you want to solve in a [new Issue](https://github.com/SalesforceAIResearch/BLIP-3D/issues/new).
-  Issues that have been identified as a feature request will be labelled `enhancement`.
-  If you'd like to implement the new feature, please wait for feedback from the project maintainers before spending too much time writing the code. In some cases, `enhancement`s may not align well with the project objectives at the time.

### Tests, Documentation, Miscellaneous
-  If you'd like to improve the documentation, you have an alternative implementation of something that may have advantages over the way it's currently done, or you have any other change, we would be happy to hear about it.
  -  If it's a trivial change, go ahead and [send a Pull Request](#creating-a-pull-request) with the changes you have in mind.
  -  If not, [open an Issue](https://github.com/SalesforceAIResearch/BLIP-3D/issues/new) to discuss the idea first.

If you're new to our project and looking for some way to make your first contribution, look for Issues labelled `good first contribution`.

# Contribution Checklist

- [x] Clean, simple, well styled code
- [x] Commits should be atomic and messages must be descriptive. Related issues should be mentioned by Issue number.
- [x] Comments
  - Module-level & function-level comments.
  - Comments on complex blocks of code or algorithms (include references to sources).
- [x] Checks
  - Document the command, configuration, and result you used to check the change.
  - This repository does not ship a separate test suite.
- [x] Dependencies
  - Minimize the number of dependencies.
  - Prefer Apache 2.0, BSD-3, MIT, ISC, and MPL licenses.
  - Third-party components keep their own licenses; see [Third-Party Notices](THIRD_PARTY_NOTICES.md).
- [x] Reviews
  - Changes must be approved via peer code review.

# Creating a Pull Request

1. **Ensure the bug/feature was not already reported** by searching on GitHub under [Issues](https://github.com/SalesforceAIResearch/BLIP-3D/issues). If none exists, create a new issue so that other contributors can keep track of what you are trying to add or fix and offer suggestions (or let you know if there is already an effort in progress).
2. **Clone** the forked repo to your machine, including the `third_party/TRELLIS.2` submodule (`git clone --recursive`).
3. **Create** a new branch to contain your work (e.g. `git switch -c fix-issue-11`).
4. **Commit** changes to your own branch.
5. **Push** your work back up to your fork.
6. **Submit** a Pull Request against the `main` branch and refer to the issue(s) you are fixing. Try not to pollute your pull request with unintended changes. Keep it simple and small.
7. **Sign** the Salesforce CLA (you will be prompted to do so when submitting the Pull Request).

> **NOTE**: Be sure to [sync your fork](https://docs.github.com/articles/syncing-a-fork) before making a pull request.

# Contributor License Agreement ("CLA")

In order to accept your pull request, we need you to submit a CLA. You only need to do this once to work on any of Salesforce's open source projects.

Complete your CLA here: <https://cla.salesforce.com/sign-cla>

# License

BLIP-3D project code is released under the [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](LICENSE.txt). Contributions are accepted under that license. The TRELLIS.2 submodule and vendored ROAD/Uni3D code retain their own licenses and notices; see [Third-Party Notices](THIRD_PARTY_NOTICES.md).
