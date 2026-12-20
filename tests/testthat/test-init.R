resolve_normal_init <- function(init = NULL, chains = 2, seed = 42, init_mean = NULL) {
  skip_if(is.null(test_models$normal), "Normal model not compiled")
  nutpieR:::resolve_init(
    init = init, init_mean = init_mean, handle = open_normal_handle(),
    num_chains = chains, seed = seed
  )
}

sample_with_init <- function(init, chains = 1, draws = 10, ...) {
  skip_if(is.null(test_models$normal), "Normal model not compiled")
  nutpie_sample(
    test_models$normal, data = normal_data(), init = init,
    num_draws = draws, num_chains = chains, seed = 42, refresh = 0, ...
  )
}

test_that("a complete constrained list broadcasts one position and samples", {
  init <- list(mu = 0.5, sigma = 1)
  expect_equal(resolve_normal_init(init, chains = 4)$positions, list(c(0.5, 0)))
  draws <- sample_with_init(init, chains = 2, draws = 100)
  expect_s3_class(draws, "draws_array")
  expect_equal(posterior::niterations(draws), 100)
})

test_that("init functions receive one-based chain IDs", {
  init <- function(chain_id) list(mu = chain_id - 2, sigma = 1)
  positions <- resolve_normal_init(init, chains = 3)$positions
  expect_equal(positions, list(c(-1, 0), c(0, 0), c(1, 0)))
  draws <- sample_with_init(init, chains = 3, draws = 50)
  expect_s3_class(draws, "draws_array")
  expect_equal(posterior::nchains(draws), 3)
})

test_that("partial init fills missing parameters per chain using only the sampler seed", {
  init <- list(sigma = 1)
  positions <- resolve_normal_init(init, chains = 4)$positions
  expect_length(positions, 4)
  expect_length(unique(vapply(positions, `[`, numeric(1), 1L)), 4)
  expect_equal(vapply(positions, `[`, numeric(1), 2L), rep(0, 4))

  invisible(stats::runif(10))
  expect_identical(resolve_normal_init(init, chains = 4)$positions, positions)
  expect_false(identical(resolve_normal_init(init, chains = 4, seed = 123)$positions, positions))
})

test_that("per-chain lists are unconstrained in chain order", {
  init <- list(
    list(mu = -2, sigma = 0.5),
    list(mu = 0, sigma = 1),
    list(mu = 2, sigma = 4)
  )
  expect_equal(
    resolve_normal_init(init, chains = 3)$positions,
    list(c(-2, log(0.5)), c(0, 0), c(2, log(4)))
  )
})

test_that("a JSON file supplies constrained values", {
  tmp <- tempfile(fileext = ".json")
  on.exit(unlink(tmp))
  jsonlite::write_json(list(mu = 1, sigma = 2), tmp, auto_unbox = TRUE)
  expect_equal(resolve_normal_init(tmp)$positions, list(c(1, log(2))))
})

test_that("zero broadcasts the origin and a positive radius gives bounded starts", {
  expect_equal(resolve_normal_init(0)$positions, list(c(0, 0)))
  positions <- resolve_normal_init(2, chains = 3)$positions
  expect_length(positions, 3)
  expect_length(unique(positions), 3)
  expect_true(all(abs(unlist(positions)) <= 2))
})

test_that("finite parameter values must also give a finite log density", {
  expect_error(resolve_normal_init(list(mu = 1e200, sigma = 1)))
})

test_that("partial init skips generated quantities", {
  bad_gq_model <- tryCatch(
    nutpie_compile_model(code = "
      parameters {
        real mu;
        real<lower=0> sigma;
      }
      model { }
      generated quantities {
        int<lower=0,upper=0> bad = 1;
      }
    "),
    error = function(e) NULL
  )
  skip_if(is.null(bad_gq_model), "Bad-GQ model failed to compile")

  handle <- nutpieR:::bs_open(bad_gq_model$lib_path, "", 0L)
  resolved <- nutpieR:::resolve_init(
    init = list(sigma = 1), init_mean = NULL,
    handle = handle, num_chains = 2, seed = 42
  )
  expect_length(resolved$positions, 2L)
})

test_that("sampling rejects invalid init arguments", {
  init <- list(mu = 0, sigma = 1)
  expect_error(sample_with_init(list(nonexistent = 0)), "Unknown parameter")
  expect_error(suppressWarnings(sample_with_init(init, init_mean = 0)), "Supply either")
  expect_error(sample_with_init(list(init, init), chains = 3))
  expect_error(sample_with_init(-1), "non-negative")
  expect_error(sample_with_init(function() init), "at least one argument")
  expect_error(sample_with_init(function(chain_id) "not a list"), "named list")
})

test_that("deprecated init_mean broadcasts scalars and jitters unconstrained positions", {
  for (mean in list(0.5, c(0.5, 1))) {
    expect_warning(resolved <- resolve_normal_init(init_mean = mean), "init_mean.*deprecated")
    expect_equal(resolved$positions, list(rep_len(mean, 2)))
    expect_true(resolved$jitter)
  }
  expect_error(
    suppressWarnings(resolve_normal_init(init_mean = c(0.1, 0.2, 0.3))),
    "does not match model dimension"
  )
})
