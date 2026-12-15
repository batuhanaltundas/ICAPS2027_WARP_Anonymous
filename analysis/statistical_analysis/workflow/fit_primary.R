# Models and post-hoc contrasts for the primary endpoints.
suppressPackageStartupMessages({
  library(lme4)
  library(Matrix)
})

args <- commandArgs(trailingOnly = TRUE)
code_dir <- args[1]
input_dir <- args[2]
output_dir <- args[3]
metrics <- args[-(1:3)]
data <- read.csv(file.path(input_dir, "analysis.csv"), stringsAsFactors = TRUE)
for (name in intersect(c("Method", "Environment", "Problem", "ProblemGurobiSeed", "TimeCell",
                         "Gurobi_Seed", "GNN_Seed", "Diving_Seed"), names(data))) {
  data[[name]] <- factor(data[[name]])
}
cells <- read.csv(file.path(input_dir, "cells.csv"))
pairs <- read.csv(file.path(input_dir, "pairs.csv"))

formulas <- list(
  pdi = LogPDI ~ Method * Environment +
    (1 | Problem) + (1 | Gurobi_Seed) + (1 | Problem:Gurobi_Seed) +
    (0 + is_gnn | GNN_Seed) + (0 + is_diving | Diving_Seed),
  pdi_normalized = LogNormalizedPDI ~ Method * Environment +
    (1 | Problem) + (1 | Gurobi_Seed) + (1 | Problem:Gurobi_Seed) +
    (0 + is_gnn | GNN_Seed) + (0 + is_diving | Diving_Seed),
  primal_raw = LogRawPrimal ~ Method * Environment +
    (1 | Problem) + (1 | Gurobi_Seed) + (1 | Problem:Gurobi_Seed) +
    (0 + is_gnn | GNN_Seed) + (0 + is_diving | Diving_Seed),
  primal = LogPrimal ~ Method * Environment +
    (1 | Problem) + (1 | Gurobi_Seed) + (1 | Problem:Gurobi_Seed) +
    (0 + is_gnn | GNN_Seed) + (0 + is_diving | Diving_Seed),
  optima = OptimalReached ~ 0 + Method:Environment +
    (1 | Problem) + (1 | Gurobi_Seed) + (1 | Problem:Gurobi_Seed) +
    (0 + is_gnn | GNN_Seed) + (0 + is_diving | Diving_Seed),
  initial_feasibility = FullyFeasible ~ 0 + Method:Environment +
    (1 | Problem) + (1 | Gurobi_Seed) + (1 | Problem:Gurobi_Seed) +
    (0 + is_gnn | GNN_Seed),
  initial_task_coverage = cbind(FeasibleTasks, InfeasibleTasks) ~ 0 + Method:Environment +
    (1 | Problem) + (1 | Gurobi_Seed) + (1 | Problem:Gurobi_Seed) +
    (0 + is_gnn | GNN_Seed),
  initial_makespan = InitialMakespan ~ 0 + Cell + (1 | Problem) +
    (0 + IsGNN | Seed) + (0 + IsGNN | ProblemSeed) + (0 + IsGNN | TrainingRun)
)

linear_estimates <- function(model, weights) {
  design <- weights %*% getME(model, "X")
  list(mean = as.numeric(design %*% fixef(model)),
       covariance = as.matrix(design %*% vcov(model) %*% t(design)))
}

optima_estimates <- function(model, weights) {
  parameters <- model$fit$parfull
  design <- matrix(0, nrow(weights), length(parameters))
  design[, names(parameters) == "beta"] <- as.matrix(weights %*% glmmTMB::getME(model, "X"))
  design[, names(parameters) == "b"] <- as.matrix(weights %*% glmmTMB::getME(model, "Z"))
  # Include uncertainty in the fitted seed effects for the evaluated blocks.
  precision <- TMB::sdreport(model$obj, getJointPrecision = TRUE)$jointPrecision
  list(mean = as.numeric(design %*% parameters),
       covariance = as.matrix(design %*% solve(precision, t(design))))
}

write_results <- function(metric, fitted, diagnostics) {
  means <- fitted$mean
  covariance <- fitted$covariance
  i <- pairs$FirstIndex
  j <- pairs$SecondIndex
  difference <- means[i] - means[j]
  se <- sqrt(diag(covariance)[i] + diag(covariance)[j] - 2 * covariance[cbind(i, j)])
  stopifnot(all(is.finite(means)), all(is.finite(covariance)),
            all(is.finite(se) & se > 0))
  z <- abs(difference / se)
  adjusted <- ptukey(sqrt(2) * z, pairs$FamilySize, Inf, lower.tail = FALSE)
  stopifnot(all(is.finite(adjusted)))
  write.csv(data.frame(cells, Estimate = means, SE = sqrt(diag(covariance))),
            file.path(output_dir, paste0(metric, "_estimates.csv")), row.names = FALSE)
  comparisons <- data.frame(pairs[c("Environment", "First", "Second")],
                            Estimate = difference, SE = se, AdjustedP = adjusted)
  if (metric == "initial_makespan") {
    comparisons$Lower95 <- difference - qnorm(.975) * se
    comparisons$Upper95 <- difference + qnorm(.975) * se
  }
  write.csv(comparisons,
            file.path(output_dir, paste0(metric, "_comparisons.csv")), row.names = FALSE)
  write.csv(diagnostics, file.path(output_dir, paste0(metric, "_diagnostics.csv")),
            row.names = FALSE)
}

fit_initial_makespan <- function() {
  metric <- "initial_makespan"
  if (nrow(data) == 0L) {
    write.csv(data.frame(cells, Estimate = numeric(), SE = numeric()),
              file.path(output_dir, paste0(metric, "_estimates.csv")), row.names = FALSE)
    write.csv(data.frame(pairs[c("Environment", "First", "Second")], Estimate = numeric(),
                         SE = numeric(), AdjustedP = numeric(), Lower95 = numeric(), Upper95 = numeric()),
              file.path(output_dir, paste0(metric, "_comparisons.csv")), row.names = FALSE)
    write.csv(data.frame(Converged = NA, PositiveHessian = NA, Valid = FALSE,
                         Warnings = "No fully feasible initial schedules"),
              file.path(output_dir, paste0(metric, "_diagnostics.csv")), row.names = FALSE)
    return(invisible(NULL))
  }

  warnings <- character()
  fit <- function(control, start = NULL) {
    withCallingHandlers(glmmTMB::glmmTMB(formulas[[metric]], data = data, family = gaussian(),
      dispformula = ~ 0 + Environment, REML = TRUE, na.action = na.fail,
      control = control, start = start), warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
      })
  }
  optimizer <- "nlminb"
  model <- fit(glmmTMB::glmmTMBControl(rank_check = "adjust",
    optCtrl = list(iter.max = 10000, eval.max = 10000)))
  if (model$fit$convergence != 0 || !isTRUE(model$sdr$pdHess)) {
    optimizer <- "BFGS (restarted from nlminb)"
    parameters <- model$fit$parfull
    start <- lapply(setNames(c("beta", "betadisp", "theta"), c("beta", "betadisp", "theta")),
                    function(term) unname(parameters[names(parameters) == term]))
    # Move effectively zero starting SDs off the numerical boundary for the restart.
    start$theta <- pmax(start$theta, -9)
    model <- fit(glmmTMB::glmmTMBControl(rank_check = "adjust", optimizer = optim,
      optArgs = list(method = "BFGS"), optCtrl = list(maxit = 10000)), start)
  }
  coefficients <- glmmTMB::fixef(model)$cond
  design <- weights %*% glmmTMB::getME(model, "X")
  covariance <- as.matrix(design %*% vcov(model)$cond %*% t(design))
  means <- as.numeric(design %*% coefficients)
  random_sd <- vapply(VarCorr(model)$cond, function(term) attr(term, "stddev")[[1]], numeric(1))
  converged <- model$fit$convergence == 0
  positive_hessian <- isTRUE(model$sdr$pdHess)
  max_gradient <- max(abs(model$sdr$gradient.fixed))
  valid <- converged && positive_hessian && all(is.finite(means)) && all(is.finite(covariance)) &&
    all(diag(covariance) > 0) && all(rowSums(abs(design)) > 0) && is.finite(max_gradient) && max_gradient < .01
  diagnostics <- data.frame(Converged = converged, PositiveHessian = positive_hessian, Valid = valid,
    Rows = nobs(model), Optimizer = optimizer, MaxGradient = max_gradient,
    Warnings = paste(unique(warnings), collapse = " | "),
    DroppedFixedEffects = paste(names(coefficients)[is.na(coefficients)], collapse = " | "),
    RandomEffectSD = paste(names(random_sd), signif(random_sd, 6), collapse = " | "))
  saveRDS(model, file.path(output_dir, "models", paste0(metric, ".rds")))
  write.csv(data.frame(data[c("Environment", "Cell", "Problem", "TrainingRun")],
                       Fitted = fitted(model), Residual = residuals(model, type = "pearson")),
            file.path(output_dir, paste0(metric, "_residuals.csv")), row.names = FALSE)
  if (valid) {
    write_results(metric, list(mean = means, covariance = covariance), diagnostics)
  } else {
    write.csv(diagnostics, file.path(output_dir, paste0(metric, "_diagnostics.csv")), row.names = FALSE)
    stop("Initial makespan mixed model did not produce usable inference.")
  }
}

fit_primary <- function(metric) {
  cat("Fitting", metric, "\n")
  flush.console()
  if (metric == "initial_makespan") {
    return(fit_initial_makespan())
  }
  if (metric == "time") {
    source(file.path(code_dir, "cox_model.R"), local = TRUE)
    # Starting values from a preliminary fit. The variances are estimated anew.
    initial <- c(0.293464815364021, 0.326397286082734, 1.40711528092377e-05,
                 0.205978738150195, 0.0254946721797665)
    started <- proc.time()[[3]]
    model <- fit_time_model(data, initial_variances = initial,
      control = coxme::coxme.control(iter.max = 100,
        optpar = list(method = "BFGS",
          control = list(reltol = 1e-5, trace = 1, REPORT = 1))))
    fitted <- cox_estimates(model, cells)
    diagnostics <- cox_diagnostics(model, fitted, proc.time()[[3]] - started)
    if (!isTRUE(diagnostics$Valid)) {
      saveRDS(model, file.path(output_dir, "models", paste0(metric, ".rds")))
      write.csv(diagnostics, file.path(output_dir, paste0(metric, "_diagnostics.csv")), row.names = FALSE)
      stop("Cox mixed model did not produce usable inference. See time_diagnostics.csv.")
    }
  } else if (metric %in% c("optima", "initial_feasibility")) {
    model <- glmmTMB::glmmTMB(formulas[[metric]], data = data, family = binomial("logit"),
      priors = data.frame(prior = "normal(0,3)", class = "fixef", coef = ""),
      control = glmmTMB::glmmTMBControl(rank_check = "adjust",
        optCtrl = list(iter.max = 10000, eval.max = 10000)))
    fitted <- optima_estimates(model, weights)
    diagnostics <- data.frame(Converged = model$fit$convergence == 0,
                              PositiveHessian = model$sdr$pdHess)
  } else if (metric == "initial_task_coverage") {
    warnings <- character()
    fit <- function(control, start = NULL) {
      withCallingHandlers(glmmTMB::glmmTMB(formulas[[metric]], data = data,
        family = glmmTMB::betabinomial(link = "logit"),
        priors = data.frame(prior = "normal(0,3)", class = "fixef", coef = ""),
        control = control, start = start), warning = function(w) {
          warnings <<- c(warnings, conditionMessage(w))
        })
    }
    optimizer <- "nlminb"
    model <- fit(glmmTMB::glmmTMBControl(rank_check = "adjust",
      optCtrl = list(iter.max = 10000, eval.max = 10000)))
    if (model$fit$convergence != 0 || !isTRUE(model$sdr$pdHess)) {
      cat("Restarting initial task coverage with BFGS\n"); flush.console()
      optimizer <- "BFGS (restarted from nlminb)"
      parameters <- model$fit$parfull
      start <- lapply(setNames(c("beta", "betadisp", "theta"), c("beta", "betadisp", "theta")),
                      function(term) unname(parameters[names(parameters) == term]))
      start$theta <- pmax(start$theta, -9)
      model <- fit(glmmTMB::glmmTMBControl(rank_check = "adjust", optimizer = optim,
        optArgs = list(method = "BFGS"), optCtrl = list(maxit = 10000)), start)
    }
    max_gradient <- max(abs(model$sdr$gradient.fixed))
    diagnostics <- data.frame(Converged = model$fit$convergence == 0,
      PositiveHessian = isTRUE(model$sdr$pdHess), Dispersion = sigma(model),
      MaxGradient = max_gradient, Family = "beta-binomial", Link = "logit", Optimizer = optimizer,
      Warnings = paste(unique(warnings), collapse = " | "),
      Rows = nrow(data), ZeroCoverage = sum(data$FeasibleTasks == 0),
      FullCoverage = sum(data$InfeasibleTasks == 0))
    diagnostics$Valid <- diagnostics$Converged && diagnostics$PositiveHessian &&
      is.finite(max_gradient) && max_gradient < .01
    if (!diagnostics$Valid) {
      write.csv(diagnostics, file.path(output_dir, paste0(metric, "_diagnostics.csv")), row.names = FALSE)
      stop("Initial task coverage mixed model did not produce usable inference.")
    }
    fitted <- optima_estimates(model, weights)
  } else {
    model <- lmer(formulas[[metric]], data = data,
                  control = lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 200000)))
    fitted <- linear_estimates(model, weights)
    diagnostics <- data.frame(Singular = isSingular(model),
      Warnings = paste(model@optinfo$conv$lme4$messages, collapse = " | "))
  }
  saveRDS(model, file.path(output_dir, "models", paste0(metric, ".rds")))
  write_results(metric, fitted, diagnostics)
  cat("Saved", metric, "\n")
}

if (any(metrics != "time")) {
  weights <- readMM(file.path(input_dir, "cell_weights.mtx"))
}
for (metric in metrics) fit_primary(metric)
