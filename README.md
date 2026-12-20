# nutpieR

R bindings for the [nuts-rs](https://github.com/pymc-devs/nuts-rs) NUTS sampler, using [BridgeStan](https://github.com/roualdes/bridgestan) for Stan model evaluation. The R equivalent of the official [nutpie](https://github.com/pymc-devs/nutpie) (Python).

R is not in the hot loop -- parallel chains run entirely in Rust.

## Installation

Precompiled binaries are available from R-universe (no Rust toolchain needed):

```r
install.packages("nutpieR",
  repos = c("https://andytimm.r-universe.dev", "https://cloud.r-project.org"))
```

(CRAN is included so the imports — `digest`, `jsonlite`, `posterior` — resolve;
the andytimm.r-universe.dev repo only hosts `nutpieR` itself.)

Or install from source (requires a [Rust toolchain](https://rustup.rs/)):

```r
remotes::install_github("andytimm/nutpieR")
```

### System requirements

- **C++ toolchain** (same as what Stan needs — Stan models are compiled to C++ at runtime via BridgeStan):
  - Windows: [Rtools](https://cran.r-project.org/bin/windows/Rtools/)
  - macOS: Xcode Command Line Tools (`xcode-select --install`)
  - Linux: `build-essential` (Debian/Ubuntu) or equivalent
- **Rust**: `rustc >= 1.88` and `cargo` ([install via rustup](https://rustup.rs/)) — only needed when installing from source

### Using a local BridgeStan build

By default nutpieR downloads BridgeStan 2.9.0 (Stan 2.39). To use newer
Stan functions, point `BRIDGESTAN` at a trusted BridgeStan source tree
with the matching Stan submodules and compiler, for example:

```r
Sys.setenv(BRIDGESTAN = path.expand("~/code/bridgestan"))
model <- nutpie_compile_model("model.stan")
Sys.unsetenv("BRIDGESTAN")  # use the default for future compilations
```

Use a writable, separate checkout for each revision. nutpieR runs its
Makefile, which writes build artifacts, but does not patch its sources.
Recompile older models after upgrading: the bindings require the 2.9 C API.

## Usage

```r
library(nutpieR)

# Compile a Stan model (inline here for a runnable demo; .stan files work too)
model <- nutpie_compile_model(code = "
  data { int<lower=0> N; array[N] int<lower=0,upper=1> y; }
  parameters { real<lower=0,upper=1> theta; }
  model { theta ~ beta(1, 1); y ~ bernoulli(theta); }
")

# Sample
draws <- nutpie_sample(
  model,
  data = list(N = 10, y = c(0, 1, 0, 0, 0, 0, 0, 0, 0, 1)),
  num_draws = 1000,
  num_chains = 4,
  seed = 604
)

# Returns a posterior::draws_array -- works with all posterior/bayesplot tools
posterior::summarize_draws(draws)
```

After sampling:

```r
dim(draws)                          # (num_draws, num_chains, n_params)
posterior::variables(draws)
attr(draws, "num_warmup")
nutpie_diagnostics(draws)           # divergences, treedepth, energy, ...
```

In practice, you'll usually compile from a `.stan` file:

```r
model <- nutpie_compile_model(stan_file = "my_model.stan")
```

### Diagnostics

```r
# Sampler diagnostics (divergences, treedepth, energy, etc.)
nutpie_diagnostics(draws)

# Access warmup draws (if save_warmup = TRUE)
dat <- list(N = 10, y = c(0, 1, 0, 0, 0, 0, 0, 0, 0, 1))
draws <- nutpie_sample(model, data = dat, save_warmup = TRUE)
nutpie_warmup_draws(draws)
nutpie_warmup_diagnostics(draws)
```

### Progress reporting

The current CRAN release of `cli` (3.6.6) uses the original progress bar.
To try per-chain bars, install the development version and restart R:

```r
pak::pak("r-lib/cli")
```

Per-chain bars require `cli >= 3.6.6.9000` and an ANSI-capable terminal,
the RStudio Console (RStudio 2026.06.0+242 or later), or the Positron R
Console. For Positron, `cli` checks `.Platform$GUI == "Positron"` rather
than a build number. Run `cli::is_ansi_tty()` in the console to check
support. Custom `chain_format` strings keep the original progress bar.

### Sampling parameters

```r
draws <- nutpie_sample(
  model,
  data = dat,
  num_draws = 1000,       # post-warmup draws per chain
  num_warmup = 1000,      # warmup draws per chain
  num_chains = 4,         # number of chains
  cores = 4,              # parallel cores
  seed = 604,             # RNG seed
  max_treedepth = 10,     # maximum tree depth
  target_accept = 0.8,    # target acceptance rate
  refresh = 100,          # progress every N draws (0 = off)
  save_warmup = FALSE,    # save warmup draws?
  store_divergences = FALSE,  # store divergence details?
  store_mass_matrix = FALSE   # store mass matrix?
)
```

### Experimental WALNUTS

WALNUTS adapts integration steps within each trajectory. It is opt-in and is
not a guaranteed speed improvement:

```r
draws <- nutpie_sample(model, data = dat, walnuts = TRUE)
# Optional endpoint criterion and micro-step adaptation:
draws <- nutpie_sample(model, data = dat,
  walnuts = list(energy_criterion = "endpoint", target_macro_steps = 15))
```

Ordinary NUTS remains the default. In broad posteriorDB checks, default WALNUTS
was not generally more efficient and mixed poorly on some models, including
runs with no divergences. Check R-hat and ESS, and compare with ordinary NUTS.
Use ESS per second and `n_gradients` to compare work; WALNUTS tree steps are not
gradient counts. Effective controls are saved in `attr(draws, "sampler_config")`.
See `?nutpie_sample` for controls and cost limits.

### Draw-based diagonal mass matrix adaptation

Use `adaptation = "draw_diag"` to adapt the diagonal mass matrix from draw
variances instead of the default `"diag"` gradient-based estimate:

```r
draws <- nutpie_sample(model, data = data, adaptation = "draw_diag")
```

Both diagonal strategies default to 400 warmup draws; set `num_warmup` to
override this. Gradients are still required for NUTS and initialization.

### Low-rank mass matrix adaptation

For models with correlated parameters, nutpieR supports low-rank modified mass
matrix adaptation from nuts-rs. This captures posterior correlations more
effectively than the default diagonal mass matrix, and can significantly improve
sampling efficiency on challenging geometries.

```r
draws <- nutpie_sample(
  model,
  data = dat,
  adaptation = "low_rank",               # enable low-rank adaptation
  mass_matrix_gamma = 1e-5,              # regularisation (default)
  mass_matrix_eigval_cutoff = 2.0        # eigenvalue cutoff (default)
)
```

(`low_rank_modified_mass_matrix = TRUE` still works but is deprecated.)
When `num_warmup` is omitted, nutpieR matches nuts-rs's adaptation-specific
defaults: 400 warmup draws for diagonal adaptation and 800 for low-rank.

### Bring Your Own Density Kernel

Bring Your Own Density Kernel is an experimental feature which allows you to attach a custom density kernel, which often provides significant (several times) speedups. A density kernel is a small shared library that computes a model’s unconstrained log density and full gradient. It replaces BridgeStan density evaluation, but continues to use the underlying nuts-rs NUTS sampler.

To write your own kernel, I'd suggest starting with the kernel-writing guide at
[`inst/examples/density-kernel/README.md`](inst/examples/density-kernel/README.md). As simple kernel writing and validation is quite well-handled by modern LLMs, this documentation more than others in the package is optimized for LLM consumption.

## How it works

nutpieR compiles Stan models via the BridgeStan Rust crate and samples using the nuts-rs NUTS sampler. During sampling, Rust calls the compiled Stan shared library directly through BridgeStan's C ABI -- R is not involved in the sampling loop. Sampling workers run entirely in Rust using native threads.

Results are transferred from Rust to R via Apache Arrow and returned as a `posterior::draws_array`.

Compiled artifacts are cached, matching cmdstanr's convention -- repeat calls return in <1s. See `?nutpie_compile_model` for cache controls and `?nutpie_clear_cache` to invalidate.

## License

MIT
