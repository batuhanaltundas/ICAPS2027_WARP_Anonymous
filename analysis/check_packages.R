packages <- c("lme4", "glmmTMB", "survival", "coxme", "Matrix", "bdsmatrix",
              "TMB", "lmerTest", "emmeans", "numDeriv")
missing <- packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing) && "--install" %in% commandArgs(trailingOnly = TRUE)) {
  install.packages(missing, repos = "https://cloud.r-project.org")
  missing <- packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
}
if (length(missing)) stop("Missing packages: ", paste(missing, collapse = ", "))
for (pkg in packages) cat(pkg, as.character(packageVersion(pkg)), "\n")
