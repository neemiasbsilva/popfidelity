# Security policy

popfidelity is a library and a command line. It runs no server and stores no
credentials of its own.

## What to watch for

- **API keys.** The elicitation backends read keys from environment variables or a
  local `.env` file (see `.env.example`). `.env` is ignored by git; never commit it
  or paste keys into a configuration file.
- **Billable calls.** A configuration that names a hosted model starts paid requests
  when you run `popfidelity elicit`. Use `--dry-run` and `--limit` first.
- **Records.** Elicitation records store prompts and model answers. They contain no
  keys, but they may contain survey context you consider sensitive.
- **Downloads.** `fetch.py` scripts in `examples/` download public survey data over
  HTTPS from the sources their READMEs name.

## Reporting a vulnerability

Report it privately through GitHub's **Report a vulnerability** form on the
repository's Security tab. Please include the version, the steps to reproduce and
the impact you expect. You will get an answer within two weeks. Supported
versions are the latest release and the main branch.
