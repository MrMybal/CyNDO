# GitHub Actions

CPU builds run on Linux and Windows and use the pinned CyNNL 0.4.0 revision
declared in `workflows/ci.yml`. CyNNL is private: add a repository Actions
secret named `CYNNL_READ_TOKEN` with **Contents: read** access to
`MrMybal/CyNNL`. Use a dedicated fine-grained token; do not commit credentials.
The checkout does not persist the dependency credential. If the secret is
absent, the access job emits a warning and both CPU jobs are explicitly
skipped; a successful documentation/security run does not mean CPU tests ran.
After adding the secret, rerun the complete workflow.

The documentation and Gitleaks jobs run independently of that dependency.
Documentation is generated from the local CyDoc 0.2.0 archive and lockfile.
Gitleaks scans the tracked snapshot, nested archives and all fetched Git history.

Pull requests from forks do not receive private repository secrets; their CPU
jobs are skipped and require trusted validation or local tests. Do not expose the token to
untrusted code or switch these builds to `pull_request_target`.
