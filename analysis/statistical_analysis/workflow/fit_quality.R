# R fits mixed-effects regressions and performs all post-hoc inference.
# All input filtering, transformations, spline bases, and checks are in Python.
suppressPackageStartupMessages({library(glmmTMB); library(lmerTest); library(emmeans)})
options(contrasts = c('contr.treatment', 'contr.poly'))
args <- commandArgs(trailingOnly = TRUE)
input_dir <- args[1]
output_dir <- args[2]
model_dir <- file.path(output_dir, "models")
config <- read.csv(file.path(input_dir, "paired_regressions.csv"))
planned <- read.csv(file.path(input_dir, "quality_pairs.csv"))
quality <- read.csv(file.path(input_dir, "quality.csv"))
diagnostics <- list()
quality_results <- list()
marginal_results <- list()
time_results <- list()
loo_results <- list()
formulas <- list(
  fully_feasible = FullyFeasible ~ 0 + Cell +
    (1 | Problem) + (0 + IsGNN | Seed) + (0 + IsGNN | ProblemSeed) + (0 + IsGNN | TrainingRun),
  coverage = cbind(FeasibleTasks, InfeasibleTasks) ~ 0 + Cell +
    (1 | Problem) + (0 + IsGNN | Seed) + (0 + IsGNN | ProblemSeed) + (0 + IsGNN | TrainingRun)
)
fit_paired <- function(form, data) {
  notes <- character()
  model <- withCallingHandlers(
    lmer(form,data=data,REML=TRUE,control=lmerControl(optimizer='bobyqa',optCtrl=list(maxfun=200000))),
    warning=function(w) {notes <<- c(notes,conditionMessage(w)); invokeRestart('muffleWarning')})
  attr(model,'fit_warnings') <- notes
  model
}

quality_contrasts <- function(model, name) {
  emm <- emmeans(model, ~ Cell)
  cell_order <- as.character(emm@grid$Cell)
  vectors <- list()
  for (i in seq_len(nrow(planned))) {
    pair <- planned[i, ]
    vectors[[i]] <- as.numeric(cell_order == pair$FirstCell) -
      as.numeric(cell_order == pair$SecondCell)
  }
  names(vectors) <- paste(planned$Scale, planned$Comparison, sep = "__")
  ans <- as.data.frame(summary(contrast(emm, vectors), infer = c(TRUE, TRUE), adjust = "none"))
  ans$Scale <- planned$Scale
  ans$Comparison <- planned$Comparison
  ans$HolmP <- p.adjust(ans$p.value, method = "holm", n = nrow(planned))
  ans$OddsRatio <- exp(ans$estimate)
  ans$ORLower95 <- exp(ans$asymp.LCL)
  ans$ORUpper95 <- exp(ans$asymp.UCL)
  ans$Model <- name
  ans
}

marginal_quality <- function(model, name) {
  # Post-hoc population-average contrasts, integrating the fitted normal random
  # effects. EDF and GNN have different random-effect variances, so a conditional
  # fixed-effect odds ratio alone does not compare their average probabilities.
  params <- model$fit$par
  covariance <- model$sdr$cov.fixed
  beta_names <- names(fixef(model)$cond)
  beta_index <- which(names(params)=='beta')
  theta_index <- which(names(params)=='theta')
  probability <- function(par, scale, method) {
    beta <- par[beta_index[match(paste0('Cell',scale,'::',method),beta_names)]]
    variances <- exp(2*par[theta_index])
    variance <- variances[1] + if(method=='EDF') 0 else sum(variances[-1])
    integrate(function(z) plogis(beta+sqrt(variance)*z)*dnorm(z), -10, 10,
              rel.tol=1e-8, subdivisions=200L)$value
  }
  rows <- list()
  for (i in seq_len(nrow(planned))) {
    scale <- planned$Scale[i]
    other <- planned$Comparison[i]
    difference <- function(par) probability(par,scale,'WS')-probability(par,scale,other)
    estimate <- difference(params)
    gradient <- numDeriv::grad(difference,params)
    se <- sqrt(as.numeric(t(gradient)%*%covariance%*%gradient))
    rows[[paste(scale,other)]] <- data.frame(Model=name,Scale=scale,Comparison=other,
        WSProbability=probability(params,scale,'WS'),OtherProbability=probability(params,scale,other),
        DifferencePP=100*estimate,Lower95PP=100*(estimate-qnorm(.975)*se),Upper95PP=100*(estimate+qnorm(.975)*se),
        p.value=2*pnorm(-abs(estimate/se)))
  }
  result <- do.call(rbind,rows)
  result$HolmP <- p.adjust(result$p.value,method='holm',n=nrow(planned))
  result
}

for (name in c('fully_feasible','coverage')) {
  cat('Fitting initial quality:', name, '\n');flush.console()
  family <- if (name == 'fully_feasible') binomial('logit') else betabinomial('logit')
  model <- glmmTMB(formulas[[name]], data = quality, family = family,
                  priors=data.frame(prior='normal(0,3)', class='fixef', coef=''),
                  control=glmmTMBControl(optCtrl=list(iter.max=20000,eval.max=20000)))
  saveRDS(model, file.path(model_dir, paste0(name,'.rds')))
  capture.output(summary(model), file=file.path(model_dir, paste0(name,'_summary.txt')))
  gradient <- max(abs(model$obj$gr(model$fit$par)))
  valid <- model$fit$convergence == 0 && isTRUE(model$sdr$pdHess) && is.finite(gradient) && gradient < .01
  diagnostics[[name]] <- data.frame(Model=name, Rows=nrow(quality), Converged=model$fit$convergence==0,
                                  PositiveHessian=isTRUE(model$sdr$pdHess), MaxGradient=gradient, Singular=NA,
                                  Valid=valid, Notes='Cell logit Normal(0,3^2) regularization; approximate Wald inference')
  quality_results[[name]] <- quality_contrasts(model,name)
  quality_results[[name]]$FitValid <- valid
  write.csv(quality_results[[name]], file.path(output_dir, paste0(name, '_contrasts.csv')), row.names=FALSE)
  marginal_results[[name]] <- marginal_quality(model,name)
  write.csv(marginal_results[[name]],file.path(output_dir, paste0(name, '_marginal_contrasts.csv')),row.names=FALSE)
  cat('Finished',name,'valid=',valid,'gradient=',gradient,'\n');flush.console()
}

extract_time <- function(model, cfg, omit_seed=NA_integer_) {
  # Intercept compares equal initial quality: every difference covariate is zero.
  estimate <- fixef(model)[['(Intercept)']]
  se <- sqrt(vcov(model)['(Intercept)','(Intercept)'])
  tab <- coef(summary(model))['(Intercept)',]
  df <- tab[['df']]
  ans <- data.frame(Scale=cfg$Scale,Comparison=cfg$Comparison,Cohort=cfg$Cohort,Adjustment=cfg$Adjustment,
                    Pairs=nobs(model),Seeds=cfg$Seeds-as.integer(!is.na(omit_seed)),Horizon=cfg$Horizon,Inferential=TRUE,OmittedSeed=omit_seed,
                    estimate=estimate,SE=se,df=df,lower.CL=estimate-qt(.975,df)*se,
                    upper.CL=estimate+qt(.975,df)*se,p.value=tab[['Pr(>|t|)']])
  ans
}

for(i in seq_len(nrow(config))) {
  cfg <- config[i,]
  part <- read.csv(file.path(input_dir, cfg$File), stringsAsFactors=FALSE)
  adjustment <- cfg$Adjustment
  name <- paste(cfg$Comparison,cfg$Cohort,cfg$Scale,adjustment,sep='_')
  cat('Fitting search:',name,'n=',nrow(part),'\n');flush.console()
  form <- as.formula(cfg$Formula)
  model <- fit_paired(form,part)
  saveRDS(model,file.path(model_dir, paste0(name,'.rds')))
  capture.output(summary(model),file=file.path(model_dir, paste0(name,'_summary.txt')))
  messages <- c(model@optinfo$conv$lme4$messages,attr(model,'fit_warnings'))
  singular <- isSingular(model)
  conv <- model@optinfo$conv$opt == 0
  # Boundary variance components are reported, not silently removed/refitted.
  diagnostics[[name]] <- data.frame(Model=name,Rows=nrow(part),Converged=conv,PositiveHessian=NA,
                                   MaxGradient=if(is.null(model@optinfo$derivs$gradient)) NA_real_ else max(abs(model@optinfo$derivs$gradient)),Singular=singular,
                                   Valid=conv && (length(messages)==0 || all(grepl('singular',messages))),
                                   Notes=if(length(messages)==0) '' else paste(messages,collapse='; '))
  time_results[[name]] <- extract_time(model,cfg)
  time_results[[name]]$Singular <- singular
  time_results[[name]]$FitValid <- diagnostics[[name]]$Valid
  if(cfg$Cohort=='nonoptimal' && adjustment=='quality_adjusted' && cfg$LOOSeeds != 'none') {
    for(seed in as.integer(strsplit(cfg$LOOSeeds,',',fixed=TRUE)[[1]])) {
      sub <- read.csv(file.path(input_dir, sub('[.]csv$', paste0('_omit_', seed, '.csv'), cfg$File)), stringsAsFactors=FALSE)
      fit <- fit_paired(form,sub)
      loo_results[[paste(name,seed)]] <- extract_time(fit,cfg,seed)
      loo_results[[paste(name,seed)]]$Singular <- isSingular(fit)
      loo_results[[paste(name,seed)]]$FitWarnings <- paste(attr(fit,'fit_warnings'),collapse='; ')
    }
  }
}

times <- do.call(rbind,time_results)
times$FiniteInference <- is.finite(times$lower.CL) & is.finite(times$upper.CL) & times$df >= 1
times$HolmP <- NA_real_
# Each model/cohort is a distinct question; correct the planned 3 x 6 comparisons.
for(cohort in unique(times$Cohort)) for(adj in unique(times$Adjustment)) {
  rows <- times$Cohort==cohort & times$Adjustment==adj & times$Inferential & times$FitValid & times$FiniteInference
  times$HolmP[rows] <- p.adjust(times$p.value[rows],method='holm',n=nrow(planned))
}
write.csv(times,file.path(output_dir, 'search_contrasts.csv'),row.names=FALSE)
write.csv(do.call(rbind,loo_results),file.path(output_dir, 'leave_one_seed_out.csv'),row.names=FALSE)
write.csv(do.call(rbind,diagnostics),file.path(output_dir, 'fit_diagnostics.csv'),row.names=FALSE)
# Record versions without collecting system, locale or time zone details.
packages <- sort(loadedNamespaces())
versions <- vapply(packages, function(pkg) as.character(packageVersion(pkg)), character(1))
writeLines(c(paste("R", getRversion()), paste(packages, versions)),
           file.path(output_dir, "R_session.txt"))
