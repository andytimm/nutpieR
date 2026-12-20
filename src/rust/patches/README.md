# Maintaining the BridgeStan Rust patch

`src/rust/Cargo.toml` selects the vendored crate here via `[patch.crates-io]`.
This patch does not apply to the BridgeStan source tree used to compile models.

- Ship pre-generated bindings so users don't need libclang. Restrict dynamic
  lookups to `bs_.*`: otherwise Windows system headers introduce CRT symbols
  the loader tries to resolve from the model DLL.
- Preserve the OS trust store for downloads (`RootCerts::PlatformVerifier` in
  `src/download.rs`) so locally trusted proxy certificates work (#30).
- Keep the vendored manifests and generated bindings on Rust edition 2021.

## Updating the C API

In a temporary copy of the new crate, restore both upstream's bindgen build
dependency and its binding-generation `build.rs`. The vendored build script
only copies a file. Restrict bindgen to `bs_.*`, generate edition-2021 bindings,
and inspect the required symbols against `src/bridgestan.h`. Copy the resulting
`bindings.rs` to the vendored crate's `src/pregenerated_bindings.rs`. Keep the
copy-only build script and update the Cargo patch path and lockfile.

The loader requires every generated symbol. When adding one, test an older
compiled model and document when users need to recompile.
