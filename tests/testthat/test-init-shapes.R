test_that("full and partial inits preserve constrained shapes and dependent bounds", {
  skip_if(is.null(test_models$normal), "Normal model not compiled")
  model <- nutpie_compile_model(code = "
    parameters {
      simplex[3] p;
      corr_matrix[2] R;
      cholesky_factor_corr[2] L;
      vector[1] v;
      row_vector[1] w;
      array[2, 3] real a;
      matrix[3, 2] m;
      real lo;
      real<lower=lo, upper=lo + 1> x;
    }
    model {}")
  handle <- nutpieR:::bs_open(model$lib_path, "{}", 0L)
  roundtrip <- function(init) {
    starts <- nutpieR:::resolve_init(init, NULL, handle, 2L, 42L)
    lapply(starts$positions, function(z) nutpieR:::bs_param_constrain_block(handle, z))
  }

  init <- list(
    p = c(0.2, 0.3, 0.5), R = matrix(c(1, -0.4, -0.4, 1), 2),
    L = matrix(c(1, 0.6, 0, 0.8), 2), v = 3, w = -4,
    a = array(1:6, c(2, 3)), m = matrix(7:12, 3), lo = 10, x = 10.25
  )
  expect_equal(roundtrip(init), list(unlist(init, use.names = FALSE)))

  # Do not round an interior start onto the upper bound during JSON encoding.
  init$lo <- 0
  init$x <- 1 - .Machine$double.eps
  expect_lt(tail(roundtrip(init)[[1]], 1), 1)

  # Stan randomizes omitted values before applying the supplied bounds.
  # With lo = 10 no random x could fall in [10, 11].
  init$x <- NULL
  partial <- roundtrip(init)
  expect_length(partial, 2L)
  for (values in partial) {
    expect_equal(head(values, -1), unlist(init, use.names = FALSE))
    expect_gt(tail(values, 1), init$lo)
    expect_lt(tail(values, 1), init$lo + 1)
  }
  expect_false(identical(partial[[1]], partial[[2]]))
})
