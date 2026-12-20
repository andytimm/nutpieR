#' Evaluate `expr` under a locally-set RNG seed, restoring the caller's global
#' RNG state on exit. Lets functions that need randomness be driven by an
#' explicit seed without leaking any RNG advancement back to the caller.
#' @noRd
with_local_seed <- function(seed, expr) {
  old_exists <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  if (old_exists) {
    old <- get(".Random.seed", envir = globalenv(), inherits = FALSE)
  }
  on.exit({
    if (old_exists) {
      assign(".Random.seed", old, envir = globalenv())
    } else if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) {
      rm(".Random.seed", envir = globalenv())
    }
  }, add = TRUE)
  set.seed(seed)
  expr
}

#' Resolve the `init` argument into sampler-ready positions.
#'
#' Returns `list(positions = NULL | list of numeric vectors, jitter = logical)`.
#' - `positions = NULL` means "use sampler default" (Uniform(-2, 2) per chain).
#' - Otherwise, `positions` has length 1 (broadcast) or `num_chains`, and each
#'   inner vector is an unconstrained parameter vector (length `ndim_unc`).
#' `init_mean` is kept as a soft-deprecated alias — when supplied it emits a
#' warning and is routed through the numeric-vector-on-unconstrained-space
#' path with jitter. `seed` drives reproducibility of any random fill used by
#' partial constrained inits and numeric-scalar Uniform(-x, x) draws.
#' @noRd
resolve_init <- function(init, init_mean, handle, num_chains, seed) {
  if (!is.null(init_mean)) {
    if (!is.null(init)) {
      stop("Supply either `init` or `init_mean`, not both.", call. = FALSE)
    }
    warning(
      "`init_mean` is deprecated; use `init = function(chain_id) ...`, ",
      "`init = <scalar>` for Uniform(-x, x), or `init = <named list>`. ",
      "`init_mean` will be removed in a future version.",
      call. = FALSE
    )
    if (!is.numeric(init_mean)) {
      stop("`init_mean` must be a numeric vector.", call. = FALSE)
    }
    ndim <- bs_ndim_unc(handle)
    vec <- if (length(init_mean) == 1L) {
      rep(as.numeric(init_mean), ndim)
    } else {
      as.numeric(init_mean)
    }
    if (length(vec) != ndim) {
      stop("`init_mean` length (", length(vec),
           ") does not match model dimension (", ndim, ").", call. = FALSE)
    }
    return(list(positions = list(vec), jitter = TRUE))
  }

  if (is.null(init)) {
    return(list(positions = NULL, jitter = TRUE))
  }

  seeds <- with_local_seed(seed, sample.int(.Machine$integer.max, num_chains))
  if (is.numeric(init) && length(init) == 1L) {
    if (!is.finite(init) || init < 0) {
      stop("`init` scalar must be a non-negative finite number.", call. = FALSE)
    }
    if (init == 0) seeds <- seeds[1L]
    positions <- lapply(seeds, function(s) bs_param_initialize(handle, "{}", s, init))
    return(list(positions = positions, jitter = FALSE))
  }

  if (is.function(init)) {
    if (!length(formals(init))) {
      stop("`init` function must accept at least one argument (chain_id).", call. = FALSE)
    }
    init <- lapply(seq_len(num_chains), function(i) {
      value <- init(i)
      if (!is.list(value) || is.null(names(value))) {
        stop("`init` function must return a named list for chain_id = ", i, call. = FALSE)
      }
      value
    })
  }
  if (is.character(init)) {
    if (!length(init) %in% c(1L, num_chains)) {
      stop("When `init` is a character vector, its length must be 1 or num_chains.", call. = FALSE)
    }
    init <- if (length(init) == 1L) jsonlite::fromJSON(init) else as.list(init)
  }
  if (!is.list(init)) {
    stop("`init` must be NULL, a scalar numeric, a function, a named list, a ",
         "list of named lists, or a JSON path.", call. = FALSE)
  }

  # The last element of each Stan block carries its extents, including
  # singleton dimensions that auto-unboxing a numeric value would lose.
  blocks <- bs_block_names(handle)
  bases <- sub("\\..*$", "", blocks)
  last <- !duplicated(bases, fromLast = TRUE)
  dims <- lapply(strsplit(blocks[last], ".", fixed = TRUE), function(x) as.integer(x[-1L]))
  names(dims) <- bases[last]
  if (is_single_named_param_list(init)) {
    if (all(names(dims) %in% names(init))) seeds <- seeds[1L]
    init <- rep(list(init), length(seeds))
  } else if (length(init) != num_chains) {
    stop("`init` must have length ", num_chains, " (num_chains), got ", length(init), ".", call. = FALSE)
  }
  positions <- lapply(seq_along(init), function(i) {
    values <- init[[i]]
    if (is.character(values)) values <- jsonlite::fromJSON(values)
    if (!is.list(values) || !is_single_named_param_list(values)) {
      stop("Each per-chain `init` element must be a named list of parameter values.", call. = FALSE)
    }
    json <- init_json(values, dims)
    bs_param_initialize(handle, json, seeds[i], 2)
  })
  list(positions = positions, jitter = FALSE)
}

init_json <- function(values, dims) {
  # Stan ignores unknown names. Don't silently randomize misspelled starts.
  bad <- setdiff(names(values), names(dims))
  if (length(bad)) {
    stop("Unknown parameter(s): ", paste(bad, collapse = ", "),
         "\nAvailable: ", paste(names(dims), collapse = ", "), call. = FALSE)
  }
  if (anyDuplicated(names(values))) stop("Duplicate parameter names in `init`.", call. = FALSE)
  for (name in names(values)) {
    x <- values[[name]]
    shape <- dims[[name]]
    if (!is.numeric(x) || any(!is.finite(x))) {
      stop("Parameter '", name, "' must contain finite numeric values.", call. = FALSE)
    }
    if (length(x) != prod(shape)) {
      stop("Parameter '", name, "' has ", length(x), " values but expected ",
           prod(shape), ".", call. = FALSE)
    }
    values[[name]] <- if (length(shape)) array(as.numeric(x), shape) else jsonlite::unbox(as.numeric(x))
  }
  # Preserve interior starts one ULP from a constraint boundary.
  as.character(jsonlite::toJSON(values, digits = I(17)))
}

#' Heuristic: a list is a "single param list" if it is named and no element is
#' itself a list-of-lists. (Users should not declare top-level Stan params that
#' are lists.)
#' @noRd
is_single_named_param_list <- function(x) {
  if (!is.list(x)) return(FALSE)
  nms <- names(x)
  if (is.null(nms) || any(nms == "")) return(FALSE)
  any_nested_named_list <- any(vapply(x, function(el) {
    is.list(el) && !is.null(names(el)) && all(names(el) != "")
  }, logical(1)))
  !any_nested_named_list
}

# nutpie_unconstrain() transforms a complete point without evaluating the density.
flat_overlay <- function(user_list, block_names) {
  if (length(block_names) == 0L) return(numeric(0))

  bases <- sub("\\..*$", "", block_names)
  unique_bases <- unique(bases)

  user_names <- names(user_list)
  bad <- setdiff(user_names, unique_bases)
  if (length(bad) > 0L) {
    stop("Unknown parameter(s): ", paste(bad, collapse = ", "),
         "\nAvailable: ", paste(unique_bases, collapse = ", "),
         call. = FALSE)
  }

  missing <- setdiff(unique_bases, user_names)
  if (length(missing)) {
    stop("Missing required parameter(s): ", paste(missing, collapse = ", "), call. = FALSE)
  }
  out <- numeric(length(block_names))
  idx_by_base <- split(seq_along(bases), bases)
  for (base in user_names) {
    idx <- idx_by_base[[base]]
    flat <- as.numeric(user_list[[base]])
    if (length(flat) != length(idx)) {
      stop("Parameter '", base, "' has ", length(flat),
           " values but expected ", length(idx), ".", call. = FALSE)
    }
    out[idx] <- flat
  }
  out
}
