# Censored time endpoint of the primary mixed-effects analysis. Use explicit
# problem and problem/solver-seed effects, as in the integral equations. The
# formerly compressed block covariance failed sparse-solver validation.
# TimeCell supplies Normal(0, prior_sd^2) method/scale log-hazard deviations;
# it regularizes the observed cells with no attainments.
fit_time_model <- function(data, prior_sd = 3,
    initial_variances = c(.15, .32, .02, .05, .05), fixed_variances = NULL,
    control = coxme::coxme.control(iter.max = 100)) {
  stopifnot(length(initial_variances) == 5L, all(initial_variances > 0),
            is.finite(prior_sd), prior_sd > 0,
            all(is.finite(data$TotalTime) & data$TotalTime >= 0),
            all(data$OptimalReached %in% c(0, 1)))
  fixed <- if (is.null(fixed_variances)) c(rep(list(NULL), 5), list(prior_sd^2)) else {
    stopifnot(length(fixed_variances) == 5L, all(fixed_variances > 0))
    as.list(c(fixed_variances, prior_sd^2))
  }
  # coxme discards optim's convergence code. Capture it in a private copy of
  # the fitting environment, without changing the installed package namespace.
  fit_cox <- coxme::coxme
  fitting_environment <- new.env(parent = environment(fit_cox))
  optimizer_status <- NULL
  fitting_environment$optim <- function(...) {
    result <- stats::optim(...)
    optimizer_status <<- result[c("convergence", "message", "counts")]
    result
  }
  fitting_environment$coxme.fit <- getFromNamespace("coxme.fit", "coxme")
  environment(fitting_environment$coxme.fit) <- fitting_environment
  environment(fit_cox) <- fitting_environment
  warnings <- character()
  fit <- withCallingHandlers(fit_cox(
    survival::Surv(TotalTime, OptimalReached) ~ Environment +
      (1 | ProblemGurobiSeed) + (1 | Problem) + (1 | Gurobi_Seed) +
      (0 + is_gnn | GNN_Seed) + (0 + is_diving | Diving_Seed) + (1 | TimeCell),
    data = data,
    vinit = as.list(c(initial_variances, prior_sd^2)),
    vfixed = fixed, control = control),
    warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      message("Cox warning: ", conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  fit$prior_sd <- prior_sd
  fit$fit_warnings <- warnings
  fit$optimizer_status <- optimizer_status
  # coxme's joint covariance stores ALL random intercepts before ALL random
  # slopes, although ranef() returns the terms in formula order. TimeCell is
  # therefore followed by the two seed slopes in the covariance matrix.
  effects <- coxme::ranef(fit)
  intercept_offset <- sum(lengths(effects[c("ProblemGurobiSeed", "Problem", "Gurobi_Seed")]))
  fit$time_cell_positions <- setNames(intercept_offset + seq_along(effects$TimeCell),
                                      names(effects$TimeCell))
  fit
}

cox_estimates <- function(model, cells) {
  effects <- coxme::ranef(model)$TimeCell
  order <- match(cells$TimeCell, names(effects))
  positions <- unname(model$time_cell_positions[cells$TimeCell])
  stopifnot(!anyNA(order), !anyNA(positions), !anyDuplicated(positions),
            all(positions > 0 & positions <= nrow(model$variance)))
  list(mean = as.numeric(effects[order]),
       covariance = as.matrix(model$variance[positions, positions, drop = FALSE]))
}

cox_diagnostics <- function(model, fitted, elapsed) {
  covariance <- fitted$covariance
  max_score <- max(abs(model$u))
  positive_covariance <- all(is.finite(covariance)) &&
    !inherits(try(chol(covariance), silent = TRUE), "try-error")
  final_iterations <- unname(model$iter[2] - model$iter[1] * model$control$inner.iter)
  outer_converged <- is.null(model$optimizer_status) || model$optimizer_status$convergence == 0
  valid <- all(is.finite(model$loglik)) && all(is.finite(fitted$mean)) &&
    positive_covariance && is.finite(max_score) && max_score < .01 &&
    final_iterations <= model$control$iter.max && outer_converged
  data.frame(Valid = valid, ElapsedSeconds = elapsed, OuterConverged = outer_converged,
    OuterConvergenceCode = if (is.null(model$optimizer_status)) NA_integer_ else model$optimizer_status$convergence,
    OuterFunctionEvaluations = model$iter[1], InnerIterations = model$iter[2],
    IterationsPerEvaluation = model$control$inner.iter, FinalIterations = final_iterations,
    MaxAbsPenalizedScore = max_score, PositiveCellCovariance = positive_covariance,
    Rows = model$n[2], Events = model$n[1],
    RandomEffectVariance = paste(names(unlist(coxme::VarCorr(model))),
                                 signif(unlist(coxme::VarCorr(model)), 6), collapse = " | "),
    Warnings = paste(model$fit_warnings, collapse = " | "))
}
