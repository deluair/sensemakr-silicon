# Install missing pure-R references into an ignored project-local library.
lib <- "build/rlib"
dir.create(lib, showWarnings=FALSE, recursive=TRUE)
.libPaths(c(lib, .libPaths()))
for (pkg in c("sensemakr","iv.sensemakr")) {
  if (!requireNamespace(pkg,quietly=TRUE)) {
    install.packages(pkg,lib=lib,repos="https://cloud.r-project.org",type="source")
    stopifnot(requireNamespace(pkg,quietly=TRUE))
  }
}
