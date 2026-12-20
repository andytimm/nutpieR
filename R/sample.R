#' Sample from a Stan model using the NUTS sampler
#'
#' Runs the nuts-rs NUTS sampler on a compiled Stan model. Uses upstream's
#' default soft gradient clipping (`gradient_clipping = 1e10`), which changes
#' integration for extreme gradients without changing the model log density.
#'
#' @param model A `"nutpie_model"` object from [nutpie_compile_model()], a
#'   path to a compiled shared library, or a bound
#'   `"nutpie_density_kernel_model"`. A bound kernel model uses the data
#'   attached with [nutpie_attach_density_kernel()], so `data` must be omitted.
#' @param data Model data. Can be:
#'   - A named list (will be converted to JSON via [jsonlite::toJSON()])
#'   - A JSON string
#'   - A path to a `.json` file
#'   - `NULL` for models with no data block
#'
#'   Named-list data use `jsonlite::toJSON(auto_unbox = TRUE, digits = NA)`.
#'   Scalar values are therefore unboxed, while explicit dimensions are kept.
#'   Because ordinary length-one vectors and scalars are indistinguishable in
#'   R, use `I(3)` or `array(3, dim = 1)` for a one-element vector, and use
#'   `matrix(3, nrow = 1, ncol = 1)` (or an explicitly dimensioned array) for
#'   a one-by-one matrix. The same rule preserves other singleton axes;
#'   `numeric(0)` is serialized as `[]`. JSON strings and files are passed
#'   through without singleton rewriting. No automatic inference is attempted
#'   for an ordinary length-one vector.
#' @param num_draws Number of post-warmup draws per chain.
#' @param num_warmup Number of warmup (tuning) draws per chain. Must be
#'   positive (at least `1`); zero warmup is not supported by nuts-rs
#'   adaptation. `NULL` (the default) uses the nuts-rs adaptation-specific
#'   default: `400` for `adaptation = "diag"` or `"draw_diag"` and `800` for
#'   `adaptation = "low_rank"`. An explicit value always takes precedence.
#' @param num_chains Number of parallel chains.
#' @param seed Random seed for reproducibility.
#' @param max_treedepth Maximum tree depth for NUTS. A complete tree at
#'   depth `d` takes `2^d - 1` leapfrog steps. This is the ordinary depth cap;
#'   `extra_doublings` can extend a trajectory after a turning point. Default
#'   `NULL` keeps the nuts-rs default (currently 10).
#' @param mindepth Minimum tree depth for NUTS. Absent an earlier divergence,
#'   this requires at least `2^mindepth - 1` leapfrog steps. Default `NULL`
#'   keeps the nuts-rs default (currently 0).
#' @param target_accept Target acceptance probability for step size adaptation.
#'   Default `NULL` keeps the nuts-rs default (currently 0.8).
#' @param max_energy_error Energy-error threshold above which a leapfrog step
#'   is treated as a divergence. Default `NULL` keeps the nuts-rs default.
#' @param extra_doublings Number of additional tree doublings allowed after a
#'   turning point is reached. Default `NULL` keeps the nuts-rs default
#'   (currently 0).
#' @param refresh How often to print text progress updates, in draws per chain.
#'   Set to `0` to suppress progress output. Default is `100`.
#' @param progress Progress rendering mode. `"auto"` uses a `cli` progress bar
#'   in interactive sessions (outside knitr), otherwise the line-oriented text
#'   log. `"cli"` shows a compact sampler-aware bar, `"text"` prints
#'   line-oriented updates (one line per chain, every `refresh` draws), and
#'   `"none"` suppresses progress. `refresh = 0` always disables progress.
#'   In non-interactive scripts, use `"text"` for live log output; forced
#'   `"cli"` output may only render the final summary.
#'   With the default `chain_format`, `"auto"`/`"cli"` show per-chain rows
#'   on ANSI-capable consoles with `cli >= 3.6.6.9000`, keeping the same
#'   aggregate rough ETA. Short panes use one bar; per-chain rows return when
#'   the pane has room again. If height is unknown at startup, at most four
#'   chains get separate rows. For the RStudio Console, use RStudio 2026.06.0+242
#'   or later. For the Positron R Console, `cli` checks that
#'   `.Platform$GUI == "Positron"`, not the IDE version. Run `cli::is_ansi_tty()`
#'   in the console to check support. Set `options(cli.progress_multiline = FALSE)`
#'   to keep the aggregate single bar. `cli` 3.6.6 and earlier retain that bar;
#'   no upgrade is required or installed automatically. Custom `chain_format`
#'   values keep the existing aggregate layout. `"text"` and `"none"` are unchanged.
#' @param chain_format A format string controlling what the status field of the
#'   progress bar shows. Use `{token}` placeholders. Available tokens for
#'   `"cli"` mode: `{div}` (post-warmup divergence count, red when positive),
#'   `{grad}` (grad/draw, accented once it crosses the high-gradient
#'   threshold), `{spread}` (percent-range spread across chains, e.g.
#'   `spread 23-78%`, shown only once chains diverge enough), `{draws}`
#'   (per-chain draw range), `{spark}` (gap-from-leader sparkline), `{lag}`
#'   (slow chain indicator), `{step}` (min step size), `{tdepth}` (estimated
#'   latest treedepth, prefixed with `~`). The aggregate bar's default is
#'   `"{div} | {grad} | {spread}"`. An explicit format string keeps the
#'   aggregate layout instead of per-chain rows. For `"text"` mode, the
#'   supported tokens are `{chain}`, `{phase}`, `{pct}`, `{draws}`, `{total}`,
#'   `{elapsed}`, `{div}`, `{grad}`, `{tdepth}`; `{draws}` is the current chain's
#'   phase-relative draw count, not a range across chains. `NULL` uses the
#'   mode-appropriate default.
#' @param init Initial values for each chain. Single entry point that
#'   dispatches on the input shape:
#'   \describe{
#'     \item{`NULL` (default)}{Each chain starts from a Uniform(-2, 2) draw on
#'       the unconstrained scale (nuts-rs default).}
#'     \item{Scalar numeric `x`}{Each chain starts from a Uniform(-x, x) draw
#'       on the unconstrained scale. `x = 0` starts every chain at the origin.
#'       Must be non-negative.}
#'     \item{Named list, e.g. `list(mu = 0, sigma = 1)`}{Constrained values
#'       used to start each chain. If fully specified, every chain starts at
#'       the same point. If partial (some parameters missing), each chain
#'       gets its own random fill for the missing parameters (per-chain seeds
#'       derived from `seed`).}
#'     \item{List of `num_chains` named lists}{One constrained start per
#'       chain. Each element may be partial.}
#'     \item{Function `function(chain_id) ...`}{Called once per chain with
#'       `chain_id` in `1:num_chains`; must return a (possibly partial)
#'       named list of constrained parameter values.}
#'     \item{Character path(s)}{A JSON file path, or a character vector of
#'       `num_chains` JSON file paths (CmdStan-style). Parsed values are
#'       treated as constrained named lists.}
#'   }
#'   BridgeStan validates explicit starts against the model and retries random
#'   initialization up to 100 times. When one parameter bounds another, supply
#'   both together: randomly filling the second may never satisfy the bounds.
#'   Seeded random starts can differ from nutpieR versions before 1.10.0.
#'   No jitter is applied; starting points are used exactly (after any
#'   random fill for partial constrained inits). Use [nutpie_unconstrain()] to
#'   inspect unconstrained coordinates, not to supply `init`: numeric `init`
#'   specifies a uniform radius, not an unconstrained starting position.
#'
#'   Per-chain starts are assigned in output chain order: element `i` of a
#'   list of starts, or the result of `function(chain_id)` with `chain_id = i`,
#'   initializes output chain `i`, regardless of parallel scheduling.
#' @param init_mean Deprecated. Scalar or numeric vector on the unconstrained
#'   scale, with ±0.5 uniform jitter per chain. Use
#'   `init = function(chain_id) ...`, `init = <scalar>` for Uniform(-x, x), or
#'   `init = <named list>` instead. Will be removed in a future version.
#' @param save_warmup If `TRUE`, warmup draws and diagnostics are attached as
#'   attributes. Retrieve them with [nutpie_warmup_draws()].
#' @param cores Number of CPU cores to use for parallel sampling. Defaults to
#'   `min(num_chains, parallel::detectCores())`.
#' @param store_divergences If `TRUE`, store detailed information about each
#'   divergent transition (start/end positions, momentum, gradient). Surfaces
#'   as list columns on diagnostics, only present when at least one draw
#'   diverged. Default `FALSE`.
#' @param store_mass_matrix If `TRUE`, store inverse mass matrix updates in
#'   diagnostics. Because adaptation occurs during warmup, these diagnostics
#'   require `save_warmup = TRUE`; otherwise warmup storage is skipped and no
#'   mass-matrix values are available to carry forward. Surfaces as a numeric
#'   matrix `(n_draws * n_chains, ndim_unc)` when uniform-width; falls back to a
#'   list of vectors when widths differ. Default `FALSE`.
#' @param store_unconstrained If `TRUE`, store the unconstrained position at
#'   each draw on diagnostics (`unconstrained_draw`). Surfaces as a numeric
#'   matrix `(n_draws * n_chains, ndim_unc)` when uniform-width; falls back
#'   to a list of vectors when widths differ. For high-dimensional models
#'   this can rival the draws matrix in size. Default `FALSE`.
#' @param store_gradient If `TRUE`, store the log-density gradient at each
#'   draw on diagnostics (`gradient`). Same shape profile as
#'   `store_unconstrained`. Default `FALSE`.
#' @param pars An optional character vector of block-level parameter names
#'   (e.g. `"beta"`, `"sigma"`). When supplied, only these parameters (or
#'   all parameters *except* these, depending on `include`) are returned in the
#'   output draws. By default (`NULL`), all parameters are returned. Parameter
#'   names should be the Stan block names, not indexed names — e.g. `"beta"`
#'   will match `beta`, `beta[1]`, `beta[2]`, etc. When the kept set excludes
#'   the entire transformed-parameter and/or generated-quantities blocks,
#'   those slices are skipped at sample time (see `NEWS.md` for benchmarks).
#'   R-hat and ESS reported by [nutpie_diagnostics()] then cover only the
#'   variables retained in the returned draws.
#' @param include Logical (default `TRUE`). If `TRUE`, `pars` specifies the
#'   parameters to *keep* (whitelist). If `FALSE`, `pars` specifies parameters
#'   to *exclude* (blacklist). Ignored when `pars` is `NULL`.
#' @param adaptation Mass matrix adaptation strategy. One of:
#'   \describe{
#'     \item{`"diag"` (default)}{Diagonal mass matrix adaptation using
#'       both draws and gradients.}
#'     \item{`"draw_diag"`}{Diagonal mass matrix adaptation using draw
#'       variances instead of the gradient-based estimate. Gradients are still
#'       required for NUTS and the initial mass matrix.}
#'     \item{`"low_rank"` / `"low-rank"`}{Low-rank modified mass matrix
#'       adaptation. Captures posterior correlations and can improve
#'       efficiency on models with strongly correlated parameters.}
#'   }
#'   Matches the Python nutpie `adaptation=` API.
#' @param low_rank_modified_mass_matrix Deprecated. If `TRUE`, equivalent to
#'   `adaptation = "low_rank"`. Will be removed in a future release.
#' @param mass_matrix_gamma Regularisation parameter for low-rank mass matrix
#'   adaptation. Only used when `adaptation = "low_rank"`; ignored otherwise.
#'   Default `NULL` keeps the nuts-rs default (currently `1e-5`).
#' @param mass_matrix_eigval_cutoff Eigenvalue cutoff for low-rank mass matrix.
#'   Only eigenvalues strictly below `1/cutoff` or strictly above `cutoff`
#'   are retained in the low-rank correction. Only used when
#'   `adaptation = "low_rank"`; ignored otherwise. Default `NULL` keeps the
#'   nuts-rs default (currently `2.0`).
#' @param walnuts Experimental within-orbit adaptive step sizes (WALNUTS).
#'   `NULL` (default) keeps ordinary NUTS. `TRUE` or `list()` enables WALNUTS
#'   with upstream defaults. A named list overrides any of these controls:
#'   \describe{
#'     \item{`max_step_halvings`}{Maximum micro-step halvings after the first
#'       attempt, from 0 to 63 (default 8). Exhausting attempts is a divergence.}
#'     \item{`max_error`}{Positive finite energy-error tolerance (default 0.5).
#'       Replaces the ordinary `max_energy_error` divergence threshold.}
#'     \item{`min_micro_steps`}{Positive integer micro steps in the first
#'       attempt of each macro step (default 1).}
#'     \item{`energy_criterion`}{`"max_min"` (default) measures the energy range
#'       within a macro step; `"endpoint"` uses the absolute endpoint difference.}
#'     \item{`target_macro_steps`}{Positive finite target for adapting
#'       `min_micro_steps` during warmup; `NULL` (default) disables this adaptation.}
#'     \item{`max_min_micro_steps`}{Positive integer upper bound for adapted
#'       `min_micro_steps` (default 1024). Must be at least `min_micro_steps`
#'       when `target_macro_steps` is set.}
#'     \item{`max_leapfrog_steps`}{Optional positive integer limit on accepted
#'       micro steps per draw (default `NULL`, no limit). Rejected attempts and
#'       reversibility checks require extra gradient evaluations, so this is
#'       not a strict gradient-evaluation budget.}
#'   }
#'   Integer controls other than `max_step_halvings` are limited to
#'   `.Machine$integer.max`; combinations that overflow upstream's unsigned
#'   64-bit micro-step count are rejected. With WALNUTS, `max_treedepth` and
#'   `mindepth` refer to macro steps, not individual micro steps. The effective
#'   controls are recorded in `sampler_config`. This API is experimental and
#'   may change. Default WALNUTS can adapt or mix poorly on some models, even
#'   without divergences. Check R-hat and ESS and compare with ordinary NUTS.
#' @return A `posterior::draws_array` with dimensions
#'   `(num_draws, num_chains, n_params)`. Sampler diagnostics are attached
#'   as an attribute and can be retrieved with [nutpie_diagnostics()]; see
#'   `?nutpie_diagnostics` for the chain / draw indexing convention (1-indexed,
#'   phase-relative). The `"sampling_time"` attribute is elapsed seconds for
#'   the native sampling call, including sampler work, progress callbacks, and
#'   native result extraction, but excluding R setup and result assembly. The
#'   attributes `"num_warmup"` and `"num_draws"` record the sampling
#'   configuration (accessible via `attr(draws, "num_warmup")` etc.). The
#'   `"sampler_config"` attribute is a JSON string capturing the
#'   *effective* `nuts-rs` settings used (including any defaults that were
#'   left unspecified by the caller, and exposing `num_warmup` to match the
#'   function argument name); parse with [jsonlite::fromJSON()].
#' @examples
#' \dontrun{
#' model <- nutpie_compile_model(code = "
#'   data { int<lower=0> N; array[N] int<lower=0,upper=1> y; }
#'   parameters { real<lower=0,upper=1> theta; }
#'   model { theta ~ beta(1, 1); y ~ bernoulli(theta); }
#' ")
#'
#' draws <- nutpie_sample(
#'   model,
#'   data = list(N = 10, y = c(0, 1, 0, 0, 0, 0, 0, 0, 0, 1)),
#'   num_draws = 1000, num_chains = 4, seed = 604
#' )
#'
#' dim(draws)                       # (num_draws, num_chains, n_params)
#' posterior::variables(draws)
#' posterior::summarize_draws(draws)
#' nutpie_diagnostics(draws)
#' }
#' @export
nutpie_sample <- function(model, data = NULL, num_draws = 1000L,
                          num_warmup = NULL, num_chains = 4L, seed = NULL,
                          max_treedepth = NULL, mindepth = NULL,
                          target_accept = NULL, max_energy_error = NULL,
                          extra_doublings = NULL,
                          refresh = 100L,
                          progress = c("auto", "cli", "text", "none"),
                          chain_format = NULL,
                          init = NULL,
                          init_mean = NULL,
                          save_warmup = FALSE, cores = NULL,
                          pars = NULL, include = TRUE,
                          store_divergences = FALSE,
                          store_mass_matrix = FALSE,
                          store_unconstrained = FALSE,
                          store_gradient = FALSE,
                          adaptation = c("diag", "low_rank", "low-rank", "draw_diag"),
                          low_rank_modified_mass_matrix = FALSE,
                          mass_matrix_gamma = NULL,
                          mass_matrix_eigval_cutoff = NULL,
                          walnuts = NULL) {
  # Fail before doing any model/data work when a stale macOS allocator is
  # already present. Opening a model can load that allocator, so check again
  # immediately after bs_open() below.
  gate_progress_for_tbb("none")
  walnuts_json <- resolve_walnuts(walnuts)
  kernel_bound <- inherits(model, "nutpie_density_kernel_model")
  if (kernel_bound && !is.null(data)) {
    stop("Do not supply `data` for a bound kernel model; use nutpie_attach_density_kernel() to rebind.", call. = FALSE)
  }
  lib_path <- if (kernel_bound) model$lib_path else resolve_model(model)
  data_json <- if (kernel_bound) model$data_json else resolve_data(data)
  cfg <- resolve_sample_config(
    seed = seed,
    adaptation = adaptation,
    low_rank_modified_mass_matrix = low_rank_modified_mass_matrix,
    progress = progress,
    save_warmup = save_warmup,
    include = include,
    store_divergences = store_divergences,
    store_mass_matrix = store_mass_matrix,
    store_unconstrained = store_unconstrained,
    store_gradient = store_gradient,
    num_draws = num_draws,
    num_warmup = num_warmup,
    num_chains = num_chains,
    refresh = refresh,
    cores = cores,
    max_treedepth = max_treedepth,
    mindepth = mindepth,
    extra_doublings = extra_doublings,
    target_accept = target_accept,
    max_energy_error = max_energy_error,
    mass_matrix_gamma = mass_matrix_gamma,
    mass_matrix_eigval_cutoff = mass_matrix_eigval_cutoff
  )
  seed <- cfg$seed
  adaptation <- cfg$adaptation
  progress <- cfg$progress
  save_warmup <- cfg$save_warmup
  include <- cfg$include
  store_divergences <- cfg$store_divergences
  store_mass_matrix <- cfg$store_mass_matrix
  store_unconstrained <- cfg$store_unconstrained
  store_gradient <- cfg$store_gradient
  num_draws <- cfg$num_draws
  num_warmup <- cfg$num_warmup
  num_chains <- cfg$num_chains
  refresh <- cfg$refresh
  cores <- cfg$cores
  max_treedepth <- cfg$max_treedepth
  mindepth <- cfg$mindepth
  extra_doublings <- cfg$extra_doublings
  target_accept <- cfg$target_accept
  max_energy_error <- cfg$max_energy_error
  mass_matrix_gamma <- cfg$mass_matrix_gamma
  mass_matrix_eigval_cutoff <- cfg$mass_matrix_eigval_cutoff

  handle <- if (kernel_bound) {
    # Keep the reference realization used at binding, including transformed data.
    bs_ndim_unc(model$bs_ptr) # Check the session-local pointer before metadata/init.
    model$bs_ptr
  } else {
    bs_open(lib_path, data_json, as.integer(seed))
  }
  gate_progress_for_tbb("none")
  init_resolved <- resolve_init(init, init_mean, handle, num_chains,
                                seed = seed)

  flags <- resolve_constrain_flags(handle, pars, include)
  constrain_names <- constrain_names_for_flags(handle, flags$include_tp,
                                               flags$include_gq)
  keep_indices <- resolve_keep_indices(constrain_names, pars, include)

  resolved_progress <- resolve_progress_mode(progress, refresh)
  chain_format <- validate_chain_format(chain_format, resolved_progress)

  call_sample_stan <- function(progress_callback) {
    started <- proc.time()[["elapsed"]]
    raw <- sample_stan(
      handle,
      num_draws,
      num_warmup,
      num_chains,
      as.integer(seed),
      init_resolved$positions,
      init_resolved$jitter,
      save_warmup,
      cores,
      store_divergences,
      store_mass_matrix,
      store_unconstrained,
      store_gradient,
      adaptation,
      opt_double(max_treedepth, "max_treedepth"),
      opt_double(mindepth, "mindepth"),
      opt_double(target_accept, "target_accept"),
      opt_double(max_energy_error, "max_energy_error"),
      opt_double(extra_doublings, "extra_doublings"),
      opt_double(mass_matrix_gamma, "mass_matrix_gamma"),
      opt_double(mass_matrix_eigval_cutoff, "mass_matrix_eigval_cutoff"),
      keep_indices,
      flags$include_tp,
      flags$include_gq,
      protect_progress_callback(progress_callback),
      kernel = if (kernel_bound) model$kernel_ptr else NULL,
      walnuts = walnuts_json
    )
    check_sampling_interrupt(raw, progress_callback)
    list(raw = raw, sampling_time = proc.time()[["elapsed"]] - started)
  }

  sample_result <- switch(
    resolved_progress,
    "cli" = {
      progress_callback <- make_cli_progress_callback(
        num_chains, num_warmup, num_draws,
        chain_format = chain_format, num_cores = cores
      )
      on.exit(finish_progress_callback(progress_callback, success = FALSE), add = TRUE)
      sample_result <- call_sample_stan(progress_callback)
      finish_progress_callback(progress_callback)
      sample_result
    },
    "text" = {
      progress_callback <- make_text_progress_callback(
        num_chains, num_warmup, num_draws,
        refresh = refresh,
        chain_format = chain_format
      )
      # Start banner: the cli bar carries its own header, but text mode has no
      # frame, so announce the run from R (the Rust-side banner is gone).
      message(sprintf(
        "Sampling %d chain%s, %s draws each (%s warmup)",
        num_chains, if (num_chains == 1L) "" else "s",
        format_draw_count(num_draws), format_draw_count(num_warmup)
      ))
      on.exit(finish_progress_callback(progress_callback), add = TRUE)
      sample_result <- call_sample_stan(progress_callback)
      finish_progress_callback(progress_callback)
      sample_result
    },
    call_sample_stan(NULL)
  )
  raw <- sample_result$raw
  sampling_time <- as.double(sample_result$sampling_time)
  draws <- assemble_sample_result(
    raw,
    num_draws = num_draws,
    num_warmup = num_warmup,
    num_chains = num_chains,
    save_warmup = save_warmup
  )
  attr(draws, "variables_filtered") <- !is.null(pars)
  attr(draws, "sampling_time") <- as.double(sampling_time)
  maybe_print_sampling_summary(
    draws,
    resolved_progress = resolved_progress,
    sampling_time = sampling_time,
    num_chains = num_chains
  )
  warn_on_expand_errors(raw$expand_errors %||% 0L)

  draws
}

check_sampling_interrupt <- function(result, callback = NULL) {
  if (isTRUE(result$interrupted)) {
    finish_progress_callback(callback, success = FALSE)
    rlang::interrupt()
  }
}

assemble_sample_result <- function(raw, num_draws, num_warmup, num_chains,
                                   save_warmup) {
  draws <- matrix_to_draws_array(raw$draws, num_draws, num_chains)
  attr(draws, "diagnostics") <- reindex_diagnostics(raw$diagnostics,
                                                    num_warmup, "sample")
  attr(draws, "num_chains") <- num_chains
  attr(draws, "num_warmup") <- num_warmup
  attr(draws, "num_draws") <- num_draws
  attr(draws, "sampler_config") <- rename_sampler_config(raw$sampler_config)

  if (save_warmup && !is.null(raw$warmup_draws)) {
    warmup <- matrix_to_draws_array(raw$warmup_draws, num_warmup, num_chains)
    attr(draws, "warmup_draws") <- warmup
    attr(draws, "warmup_diagnostics") <- reindex_diagnostics(
      raw$warmup_diagnostics, num_warmup, "warmup"
    )
  }
  draws
}

maybe_print_sampling_summary <- function(draws, resolved_progress, num_chains,
                                         sampling_time) {
  if (!resolved_progress %in% c("cli", "text")) return(invisible(NULL))
  print_sampling_diagnostic_summary(
    attr(draws, "diagnostics"),
    num_chains = num_chains,
    elapsed = sampling_time,
    max_treedepth = progress_max_treedepth(attr(draws, "sampler_config"))
  )
}

progress_max_treedepth <- function(sampler_config_json) {
  # Use the sampler's effective maxdepth for %-at-cap advice, falling back to
  # nuts-rs's documented default only when the config is unreadable.
  out <- 10L
  tryCatch(
    {
      cfg <- jsonlite::fromJSON(sampler_config_json, simplifyVector = TRUE)
      if (!is.null(cfg$maxdepth)) {
        out <- as.integer(cfg$maxdepth)
      }
    },
    error = function(e) NULL
  )
  out
}

warn_on_expand_errors <- function(n_expand_errors) {
  if (n_expand_errors <= 0L) return(invisible(NULL))
  warning(
    n_expand_errors, " draw(s) had transformed parameters or generated ",
    "quantities that could not be computed. nutpieR preserved any lower-level ",
    "values that could be safely recomputed and filled unavailable outputs ",
    "with NaN. Check transformed-parameter and generated-quantities code for ",
    "invalid function domains, rejected values, or violated output bounds.",
    call. = FALSE
  )
}

resolve_sample_config <- function(seed, adaptation, low_rank_modified_mass_matrix,
                                  progress, save_warmup, include,
                                  store_divergences, store_mass_matrix,
                                  store_unconstrained, store_gradient,
                                  num_draws, num_warmup, num_chains, refresh,
                                  cores, max_treedepth, mindepth,
                                  extra_doublings, target_accept,
                                  max_energy_error, mass_matrix_gamma,
                                  mass_matrix_eigval_cutoff) {
  if (is.null(seed)) {
    seed <- sample.int(.Machine$integer.max, 1L)
  } else {
    seed <- check_count(seed, "seed", min = 0L, max = .Machine$integer.max)
  }

  adaptation <- match.arg(adaptation, c("diag", "low_rank", "low-rank", "draw_diag"))
  if (identical(adaptation, "low-rank")) adaptation <- "low_rank"
  progress <- match.arg(progress, c("auto", "cli", "text", "none"))

  low_rank_modified_mass_matrix <- check_flag(
    low_rank_modified_mass_matrix, "low_rank_modified_mass_matrix"
  )
  if (low_rank_modified_mass_matrix) {
    warning(
      "`low_rank_modified_mass_matrix` is deprecated; use ",
      "`adaptation = \"low_rank\"` instead. ",
      "`low_rank_modified_mass_matrix` will be removed in a future version.",
      call. = FALSE
    )
    adaptation <- "low_rank"
  }

  if (is.null(num_warmup)) {
    num_warmup <- if (identical(adaptation, "low_rank")) 800L else 400L
  }

  num_draws <- check_count(num_draws, "num_draws", min = 1L)
  num_warmup <- check_count(num_warmup, "num_warmup", min = 1L)
  num_chains <- check_count(num_chains, "num_chains", min = 1L)
  refresh <- check_count(refresh, "refresh", min = 0L)
  if (is.null(cores)) {
    cores <- min(num_chains, parallel::detectCores())
    if (is.na(cores)) cores <- 1L
  }
  cores <- check_count(cores, "cores", min = 1L)

  tuning <- validate_tuning_options(
    adaptation = adaptation,
    max_treedepth = max_treedepth,
    mindepth = mindepth,
    extra_doublings = extra_doublings,
    target_accept = target_accept,
    max_energy_error = max_energy_error,
    mass_matrix_gamma = mass_matrix_gamma,
    mass_matrix_eigval_cutoff = mass_matrix_eigval_cutoff
  )

  c(
    list(
      seed = seed,
      adaptation = adaptation,
      progress = progress,
      save_warmup = check_flag(save_warmup, "save_warmup"),
      include = check_flag(include, "include"),
      store_divergences = check_flag(store_divergences, "store_divergences"),
      store_mass_matrix = check_flag(store_mass_matrix, "store_mass_matrix"),
      store_unconstrained = check_flag(store_unconstrained, "store_unconstrained"),
      store_gradient = check_flag(store_gradient, "store_gradient"),
      num_draws = num_draws,
      num_warmup = num_warmup,
      num_chains = num_chains,
      refresh = refresh,
      cores = cores
    ),
    tuning
  )
}

validate_tuning_options <- function(adaptation, ...) {
  values <- list(...)
  specs <- list(
    max_treedepth = list(type = "count", min = 1L, applies = "all"),
    mindepth = list(type = "count", min = 0L, applies = "all"),
    extra_doublings = list(type = "count", min = 0L, applies = "all"),
    target_accept = list(type = "probability", applies = "all"),
    max_energy_error = list(type = "positive", applies = "all"),
    mass_matrix_gamma = list(type = "positive", applies = "low_rank"),
    mass_matrix_eigval_cutoff = list(type = "positive", applies = "low_rank")
  )
  lapply(names(specs), function(name) {
    spec <- specs[[name]]
    if (!identical(spec$applies, "all") && !identical(spec$applies, adaptation)) {
      return(NULL)
    }
    check_tuning_option(values[[name]], name, spec)
  }) |>
    stats::setNames(names(specs))
}

check_tuning_option <- function(x, name, spec) {
  switch(spec$type,
    count = check_optional_count(x, name, min = spec$min),
    positive = check_optional_positive(x, name),
    probability = check_optional_probability(x, name),
    stop("Unknown sampler option type: ", spec$type, call. = FALSE)
  )
}

check_flag <- function(x, name) {
  if (!is.logical(x) || length(x) != 1L || is.na(x)) {
    stop(sprintf("`%s` must be TRUE or FALSE.", name), call. = FALSE)
  }
  x
}

opt_double <- function(x, name) {
  if (is.null(x)) return(NULL)
  if (!is.numeric(x) || length(x) != 1L || !is.finite(x)) {
    stop(sprintf("`%s` must be NULL or a single finite number.", name),
         call. = FALSE)
  }
  as.double(x)
}

check_count <- function(x, name, min = 0L, max = NULL) {
  if (length(x) != 1L) {
    stop(sprintf("`%s` must be a single integer; got length %d.",
                 name, length(x)), call. = FALSE)
  }
  if (!is.numeric(x) || !is.finite(x)) {
    stop(sprintf("`%s` must be a finite integer.", name), call. = FALSE)
  }
  if (is.null(max)) {
    max <- .Machine$integer.max
  }
  # Bounds-check before the integer cast: values outside the i32 range
  # coerce to `NA` via `as.integer()`, which would otherwise produce a
  # confusing "missing value where TRUE/FALSE needed" error from the
  # whole-number check below.
  if (x < min) {
    stop(sprintf("`%s` must be >= %d; got %s.", name, min, format(x)),
         call. = FALSE)
  }
  if (x > max) {
    stop(sprintf("`%s` must be <= %d; got %s.", name, max, format(x)),
         call. = FALSE)
  }
  if (x != as.integer(x)) {
    stop(sprintf("`%s` must be a whole number; got %s.", name, format(x)),
         call. = FALSE)
  }
  as.integer(x)
}

check_optional_count <- function(x, name, min = 0L, max = NULL) {
  if (is.null(x)) return(NULL)
  check_count(x, name, min = min, max = max)
}

check_optional_positive <- function(x, name) {
  if (is.null(x)) return(NULL)
  x <- opt_double(x, name)
  if (x <= 0) {
    stop(sprintf("`%s` must be > 0; got %s.", name, format(x)),
         call. = FALSE)
  }
  x
}

check_optional_probability <- function(x, name) {
  if (is.null(x)) return(NULL)
  x <- opt_double(x, name)
  if (x <= 0 || x >= 1) {
    stop(sprintf("`%s` must be in (0, 1); got %s.", name, format(x)),
         call. = FALSE)
  }
  x
}

resolve_model <- function(model) {
  if (inherits(model, "nutpie_model")) {
    return(private_tbb_model(model$lib_path))
  }
  if (is.character(model) && length(model) == 1L) {
    if (!file.exists(model)) {
      stop("Model library not found: ", model, call. = FALSE)
    }
    return(private_tbb_model(normalizePath(model)))
  }
  stop(
    "`model` must be a nutpie_model object or path to a compiled library.",
    call. = FALSE
  )
}

resolve_data <- function(data) {
  if (is.null(data)) {
    return("")
  }
  if (is.character(data) && length(data) == 1L) {
    # Check if it's a file path
    if (file.exists(data) && grepl("\\.json$", data, ignore.case = TRUE)) {
      return(paste(readLines(data, warn = FALSE), collapse = "\n"))
    }
    # Assume it's a JSON string
    return(data)
  }
  if (is.list(data)) {
    if (!requireNamespace("jsonlite", quietly = TRUE)) {
      stop("Package 'jsonlite' is required to convert list data to JSON.",
           call. = FALSE)
    }
    return(jsonlite::toJSON(data, auto_unbox = TRUE, digits = NA))
  }
  stop("`data` must be NULL, a JSON string, a .json file path, or a named list.",
       call. = FALSE)
}
