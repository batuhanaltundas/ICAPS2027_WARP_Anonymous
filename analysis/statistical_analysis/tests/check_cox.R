# Run from the repository root with Rscript --vanilla statistical_analysis/tests/check_cox.R.
.libPaths(c("statistical_analysis/.r-library", .libPaths()))
suppressPackageStartupMessages(library(coxme))
source("statistical_analysis/workflow/cox_model.R")

set.seed(20261204)
data <- expand.grid(Environment = c("small", "large"), ProblemIndex = 1:6,
                    Seed = 10:14, Method = c("baseline", "gnn_a", "gnn_b", "diving"))
data$Problem <- factor(paste(data$Environment, data$ProblemIndex, sep = "::"))
data$ProblemGurobiSeed <- factor(paste(data$Problem, data$Seed, sep = "::"))
data$Gurobi_Seed <- data$GNN_Seed <- data$Diving_Seed <- factor(data$Seed)
data$is_gnn <- as.integer(data$Method %in% c("gnn_a", "gnn_b"))
data$is_diving <- as.integer(data$Method == "diving")
data$TimeCell <- factor(paste(data$Environment, data$Method, sep = "::"))
problem <- rnorm(nlevels(data$Problem), sd = .4)[data$Problem]
block <- rnorm(nlevels(data$ProblemGurobiSeed), sd = .3)[data$ProblemGurobiSeed]
rate <- exp(-2 + .5 * data$is_gnn - 2 * data$is_diving +
              .5 * (data$Environment == "small") + problem + block)
time <- rexp(nrow(data), rate = rate)
data$TotalTime <- pmin(time, 20)
data$OptimalReached <- as.integer(time <= 20)
# Exercise a cell with zero events, without deleting its censored evaluations.
zero_cell <- data$Environment == "large" & data$Method == "diving"
data$TotalTime[zero_cell] <- 20
data$OptimalReached[zero_cell] <- 0L
cells <- data.frame(TimeCell = rev(levels(data$TimeCell)))
variances <- c(.09, .16, .01, .04, .02)
dense_control <- coxme.control(iter.max = 100, sparse = c(1e9, .02))

explicit <- fit_time_model(data, fixed_variances = variances, control = dense_control)
estimates <- cox_estimates(explicit, cells)
stopifnot(cox_diagnostics(explicit, estimates, 0)$Valid)

# Independent equivalent representation: integrate the sum of the Gaussian
# problem and problem/seed intercepts using its exact, DENSE covariance.
blocks <- levels(data$ProblemGurobiSeed)
problem_for_block <- vapply(blocks, function(block) {
  unique(as.character(data$Problem[data$ProblemGurobiSeed == block]))
}, character(1))
identity <- diag(length(blocks))
shared <- outer(problem_for_block, problem_for_block, "==") * 1
dimnames(identity) <- dimnames(shared) <- list(blocks, blocks)
combined <- coxme(Surv(TotalTime, OptimalReached) ~ Environment +
    (1 | ProblemGurobiSeed) + (1 | Gurobi_Seed) +
    (0 + is_gnn | GNN_Seed) + (0 + is_diving | Diving_Seed) + (1 | TimeCell),
  data = data, control = dense_control,
  varlist = list(coxmeMlist(list(identity, shared)), coxmeFull(), coxmeFull(),
                 coxmeFull(), coxmeFull()),
  vfixed = list(variances[1:2], variances[3], variances[4], variances[5], 9))
reference_means <- ranef(combined)$TimeCell[as.character(cells$TimeCell)]
reference_positions <- length(blocks) + nlevels(data$Gurobi_Seed) +
  match(cells$TimeCell, names(ranef(combined)$TimeCell))
reference_covariance <- as.matrix(combined$variance[reference_positions, reference_positions])
stopifnot(max(abs(estimates$mean - reference_means)) < 1e-5,
          max(abs(estimates$covariance - reference_covariance)) < 1e-5)

# Check the actual sparse production path against the exact dense solution.
sparse <- fit_time_model(data, fixed_variances = variances)
sparse_estimates <- cox_estimates(sparse, cells)
stopifnot(cox_diagnostics(sparse, sparse_estimates, 0)$Valid,
          max(abs(sparse_estimates$mean - estimates$mean)) < .01)

unfinished <- fit_time_model(data, fixed_variances = variances,
                             control = coxme.control(iter.max = 1))
stopifnot(!cox_diagnostics(unfinished, cox_estimates(unfinished, cells), 0)$Valid,
          inherits(try(cox_estimates(explicit, data.frame(TimeCell = "unobserved")),
                       silent = TRUE), "try-error"))
unfinished_outer <- fit_time_model(data,
  control = coxme.control(iter.max = 100,
    optpar = list(method = "BFGS", control = list(maxit = 1, reltol = 1e-5))))
stopifnot(!is.null(unfinished_outer$optimizer_status),
          unfinished_outer$optimizer_status$convergence != 0,
          !cox_diagnostics(unfinished_outer, cox_estimates(unfinished_outer, cells), 0)$Valid)
cat("PASS: dense equivalence, joint cell covariance, sparse fit, zero-event cell, and inner/outer convergence rejection.\n")
