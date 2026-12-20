# nutpieR

## Architecture

R validates inputs, runs BridgeStan’s Makefile and calls Rust via extendr.
Rust loads the compiled model and runs parallel nuts-rs chains
against BridgeStan or a custom density kernel. Keep R calls on the main thread.
Use the chain ID, never worker scheduling order, to assign initial positions.

## Design constraints

- Prefer public BridgeStan and nuts-rs APIs over reimplementing their behavior.
  Keep R-side checks where upstream would silently accept mistakes, like
  misspelled parameter names in `init`.
- Never patch a user's `BRIDGESTAN` source tree. The vendored Rust crate is
  separate; see [binding maintenance](src/rust/patches/README.md).
- Keep `STAN_THREADS=true` even without `reduce_sum`: parallel chains need
  thread-local autodiff. On macOS keep core TBB isolated from RcppParallel
  without installing a process-wide allocator.
- Reusing a shared library path can silently load an old model. Changes to
  source, includes, flags or the BridgeStan installation must invalidate the
  cache. Compile fresh when dependencies can't be tracked reliably.
- On interrupt, stop the compiler process tree or join sampling workers
  before returning control to R. Check that a second call works.

## Development and testing

- Run `devtools::test()` in R, or `cargo check --locked` in `src/rust` for
  Rust-only feedback. See [tests/README.md](tests/README.md) for optional suites.
- Set `DEBUG=1` for incremental builds. Unset it for release installs and
  benchmarks. Time compilation and
  sampling separately. For sampler changes, compare paired seeds across varied
  posteriordb models. Check R-hat and ESS even when there are no divergences.
- Test progress changes in a terminal and the actual RStudio and Positron R
  consoles, not just their terminal tabs. Check resizing and interruption.

## Release notes and PRs

- Match recent `NEWS.md` entries. Explain what users gain and any setup or
  migration they need.
- Start PRs with a short TL;DR, then group changes by theme. Use **Testing**
  for findings that matter to users, not a checklist of routine checks.
