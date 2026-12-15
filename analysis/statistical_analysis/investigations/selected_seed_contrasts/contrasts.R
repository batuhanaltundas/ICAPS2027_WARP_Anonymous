# Conditional selected-seed contrasts from the saved primary fits; no refitting.
args <- commandArgs(trailingOnly = TRUE)
run <- normalizePath(args[1], winslash = "/")
output <- args[2]
.libPaths(c("statistical_analysis/.r-library", .libPaths()))
suppressPackageStartupMessages({library(Matrix); library(coxme); library(glmmTMB); library(lme4)})
data <- read.csv(file.path(run, "data", "analysis.csv"), stringsAsFactors = FALSE)
selection <- read.csv(file.path(output, "selected_rows.csv"))
cells <- read.csv(file.path(output, "cells.csv"))
weights <- sparseMatrix(i = selection$CellIndex, j = selection$RowIndex,
                        x = selection$Weight, dims = c(nrow(cells), nrow(data)))
models <- file.path(run, "results", "primary", "models")
model_seed_only <- length(args) >= 4L && args[4] == "model-seed"
project <- function(design, nuisance) {
  if (model_seed_only && length(nuisance)) design[, nuisance] <- 0
  projection <- as.matrix(weights %*% design)
  if (model_seed_only) {
    # With problem effects removed, every row within each selected pair has
    # the same design. Check that coverage cannot change the contrast.
    for (i in seq_len(nrow(cells))) {
      rows <- selection$RowIndex[selection$CellIndex == i]
      stopifnot(max(abs(as.matrix(design[rows, , drop = FALSE]) -
        matrix(projection[i, ], nrow = length(rows), ncol = ncol(design), byrow = TRUE))) < 1e-10)
    }
  }
  projection
}

write_contrasts <- function(metric, means, covariance, checks) {
  stopifnot(all(is.finite(means)), all(is.finite(covariance)),
            !inherits(try(chol(covariance), silent = TRUE), "try-error"))
  pair <- t(combn(seq_len(nrow(cells)), 2))
  first <- pair[, 1]; second <- pair[, 2]
  difference <- means[first] - means[second]
  se <- sqrt(diag(covariance)[first] + diag(covariance)[second] -
               2 * covariance[cbind(first, second)])
  stopifnot(all(is.finite(se) & se > 0))
  z <- difference / se
  adjusted <- ptukey(sqrt(2) * abs(z), nrow(cells), Inf, lower.tail = FALSE)
  write.csv(data.frame(cells, Estimate = means, SE = sqrt(diag(covariance))),
            file.path(output, paste0(metric, "_estimates.csv")), row.names = FALSE)
  write.csv(data.frame(First = cells$Label[first], Second = cells$Label[second],
    FirstSeed = cells$Seed[first], SecondSeed = cells$Seed[second],
    Estimate = difference, SE = se, Ratio = exp(difference),
    Lower95Ratio = exp(difference - qnorm(.975) * se),
    Upper95Ratio = exp(difference + qnorm(.975) * se),
    UnadjustedP = 2 * pnorm(-abs(z)), AdjustedP = adjusted,
    FamilySize = nrow(cells)),
    file.path(output, paste0(metric, "_comparisons.csv")), row.names = FALSE)
  write.csv(checks, file.path(output, paste0(metric, "_diagnostics.csv")), row.names = FALSE)
}

if (length(args) < 3L || args[3] != "skip-cox") {
cat("Reading saved Cox fit\n"); flush.console()
model <- readRDS(file.path(models, "time.rds"))
effects <- ranef(model)
# coxme joint covariance orders random intercepts, then random slopes, then fixed effects.
intercepts <- names(effects)[vapply(effects, function(x) is.null(dim(x)), logical(1))]
slopes <- setdiff(names(effects), intercepts)
terms <- c(intercepts, slopes)
parameters <- unlist(lapply(effects[terms], as.numeric), use.names = FALSE)
designs <- list(); offset <- 0L; nuisance <- integer()
for (term in terms) {
  effect <- effects[[term]]
  levels <- if (is.null(dim(effect))) names(effect) else rownames(effect)
  index <- match(as.character(data[[term]]), levels)
  stopifnot(!anyNA(index))
  value <- if (term == "GNN_Seed") data$is_gnn else if (term == "Diving_Seed") data$is_diving else rep(1, nrow(data))
  designs[[term]] <- sparseMatrix(i = seq_len(nrow(data)), j = index,
                                  x = value, dims = c(nrow(data), length(effect)))
  if (term %in% c("Problem", "ProblemGurobiSeed"))
    nuisance <- c(nuisance, offset + seq_len(length(effect)))
  if (term == "TimeCell") {
    stopifnot(identical(unname(model$time_cell_positions[names(effect)]),
                        as.integer(offset + seq_along(effect))))
  }
  offset <- offset + length(effect)
}
data$Environment <- factor(data$Environment)
fixed <- model.matrix(~ Environment, data = data)[, names(model$coefficients), drop = FALSE]
design <- do.call(cbind, c(designs, list(Matrix(fixed, sparse = TRUE))))
parameters <- c(parameters, as.numeric(model$coefficients))
stopifnot(ncol(design) == nrow(model$variance), length(parameters) == ncol(design))
lp <- as.numeric(design %*% parameters)
lp_error <- max(abs((lp - model$linear.predictor) - mean(lp - model$linear.predictor)))
stopifnot(lp_error < 1e-8)
projection <- project(design, nuisance)
means <- as.numeric(projection %*% parameters)
covariance <- as.matrix(projection %*% model$variance %*% t(projection))
original <- read.csv(file.path(run, "results", "primary", "time_diagnostics.csv"))
stopifnot(isTRUE(original$Valid))
write_contrasts("time", means, covariance, data.frame(
  SavedFitValid = original$Valid, LinearPredictorMaxError = lp_error,
  JointSeedAndProblemCovariance = TRUE, Refitted = FALSE))
cat("Saved conditional Cox comparisons\n"); flush.console()
}

cat("Reading saved optimum-attainment fit and joint precision\n"); flush.console()
model <- readRDS(file.path(models, "optima.rds"))
stopifnot(model$fit$convergence == 0, isTRUE(model$sdr$pdHess),
          nrow(model$frame) == nrow(data),
          identical(as.character(model$frame$Method), as.character(data$Method)),
          identical(as.character(model$frame$Problem), as.character(data$Problem)),
          identical(as.character(model$frame$Gurobi_Seed), as.character(data$Gurobi_Seed)))
parameters <- model$fit$parfull
design <- Matrix(0, nrow(data), length(parameters), sparse = TRUE)
design[, names(parameters) == "beta"] <- getME(model, "X")
design[, names(parameters) == "b"] <- getME(model, "Z")
lp <- as.numeric(design %*% parameters)
lp_error <- max(abs(lp - predict(model, type = "link")))
stopifnot(lp_error < 1e-8)
precision <- TMB::sdreport(model$obj, getJointPrecision = TRUE)$jointPrecision
stopifnot(nrow(precision) == length(parameters),
          identical(rownames(precision), names(parameters)))
# glmmTMB stores random effects in its reTrms order, separately from beta.
re <- model$modelInfo$reTrms$cond
sizes <- vapply(names(re$cnms), function(term)
  length(re$cnms[[term]]) * nlevels(re$flist[[term]]), integer(1))
stopifnot(sum(sizes) == sum(names(parameters) == "b"))
random_terms <- rep(names(sizes), sizes)
nuisance <- which(names(parameters) == "b")[
  random_terms %in% c("Problem", "Problem:Gurobi_Seed")]
projection <- project(design, nuisance)
means <- as.numeric(projection %*% parameters)
covariance <- as.matrix(projection %*% solve(precision, t(projection)))
# Reproduce the published estimates and SEs using their original averaging weights.
original_weights <- readMM(file.path(run, "data", "cell_weights.mtx"))
original_projection <- as.matrix(original_weights %*% design)
original_means <- as.numeric(original_projection %*% parameters)
original_covariance <- as.matrix(original_projection %*% solve(precision, t(original_projection)))
published <- read.csv(file.path(run, "results", "primary", "optima_estimates.csv"))
mean_error <- max(abs(original_means - published$Estimate))
se_error <- max(abs(sqrt(diag(original_covariance)) - published$SE))
stopifnot(mean_error < 1e-6, se_error < 1e-6)
write_contrasts("optima", means, covariance, data.frame(
  SavedFitConverged = TRUE, SavedFitPositiveHessian = TRUE,
  LinearPredictorMaxError = lp_error, PublishedEstimateMaxError = mean_error,
  PublishedSEMaxError = se_error, JointSeedAndProblemCovariance = TRUE, Refitted = FALSE))
cat("Saved conditional optimum-attainment comparisons\n")

for (metric in c("primal", "pdi_normalized")) {
  cat("Reading saved", metric, "fit and joint conditional covariance\n")
  flush.console()
  model <- readRDS(file.path(models, paste0(metric, ".rds")))
  frame <- model.frame(model)
  stopifnot(model@optinfo$conv$opt == 0, nrow(frame) == nrow(data),
            identical(as.character(frame$Method), as.character(data$Method)),
            identical(as.character(frame$Problem), as.character(data$Problem)),
            identical(as.character(frame$Gurobi_Seed), as.character(data$Gurobi_Seed)))
  fixed_design <- getME(model, "X")
  random_design <- getME(model, "Z") %*% getME(model, "Lambda")
  design <- cbind(random_design, Matrix(fixed_design, sparse = TRUE))
  parameters <- c(getME(model, "u"), fixef(model))
  lp_error <- max(abs(as.numeric(design %*% parameters) - fitted(model)))
  stopifnot(lp_error < 1e-8)
  # Spherical random effects have unit prior precision. Fixed effects are
  # unpenalized. The inverse joint Hessian carries their covariance together.
  precision <- crossprod(design) + Diagonal(ncol(design),
    c(rep(1, ncol(random_design)), rep(0, ncol(fixed_design))))
  # Zero problem columns in Z before mapping to spherical random effects.
  term_columns <- rep(names(getME(model, "cnms")), diff(getME(model, "Gp")))
  selected_design <- design
  if (model_seed_only) {
    selected_z <- getME(model, "Z")
    selected_z[, term_columns %in% c("Problem", "Problem:Gurobi_Seed")] <- 0
    selected_design <- cbind(selected_z %*% getME(model, "Lambda"),
                             Matrix(fixed_design, sparse = TRUE))
  }
  projection <- project(selected_design, integer())
  means <- as.numeric(projection %*% parameters)
  covariance <- sigma(model)^2 * as.matrix(projection %*% solve(precision, t(projection)))
  fixed_selector <- cbind(matrix(0, ncol(fixed_design), ncol(random_design)),
                          diag(ncol(fixed_design)))
  fixed_covariance <- sigma(model)^2 * as.matrix(
    fixed_selector %*% solve(precision, t(fixed_selector)))
  fixed_covariance_error <- max(abs(fixed_covariance - as.matrix(vcov(model))))
  stopifnot(fixed_covariance_error < 1e-6)
  original_projection <- as.matrix(original_weights %*% fixed_design)
  original_means <- as.numeric(original_projection %*% fixef(model))
  original_covariance <- original_projection %*% vcov(model) %*% t(original_projection)
  published <- read.csv(file.path(run, "results", "primary", paste0(metric, "_estimates.csv")))
  mean_error <- max(abs(original_means - published$Estimate))
  se_error <- max(abs(sqrt(diag(original_covariance)) - published$SE))
  stopifnot(mean_error < 1e-6, se_error < 1e-6)
  write_contrasts(metric, means, covariance, data.frame(
    SavedFitConverged = TRUE, Singular = isSingular(model),
    LinearPredictorMaxError = lp_error, FixedCovarianceMaxError = fixed_covariance_error,
    PublishedEstimateMaxError = mean_error, PublishedSEMaxError = se_error,
    JointSeedAndProblemCovariance = TRUE, Refitted = FALSE))
  cat("Saved conditional", metric, "comparisons\n")
  flush.console()
}
