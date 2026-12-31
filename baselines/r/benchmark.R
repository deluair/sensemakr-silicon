# Complete SNMK workload for the three published designs, q=kd=ky=delta=1,
# alpha=.05, tau0=0. R matrices are column-major, grid Y varies fastest.
.libPaths(c("build/rlib", .libPaths()))
suppressPackageStartupMessages(library(iv.sensemakr))
args <- commandArgs(TRUE)
con <- file(args[1], "rb")
stopifnot(readChar(con, 8) == "SNMK0001")
h <- readBin(con, integer(), 10, size=4)[seq(1,9,2)]
n <- h[1]; k <- h[2]; m <- h[4]; iv <- h[5]
p <- readBin(con, double(), 10)
stopifnot(h[3]==k-1, all(p[c(1,3,4,5,6,7)]==c(1,1,1,0,1,0)))
a <- matrix(readBin(con, double(), (2+iv+k)*n), n)
close(con)
y <- a[,1]; d <- a[,2]; z <- a[,3]
x <- a[,(3+iv):ncol(a)]
colnames(x) <- paste0("x",seq_len(k))
run <- function() {
  model <- lm(y ~ d + x - 1)
  aux <- lm(d ~ x - 1)
  df <- df.residual(model)
  b <- coef(model)[1]
  se <- sqrt(vcov(model)[1,1])
  t <- b/se
  part <- function(fit) {
    u <- coef(fit)^2/diag(vcov(fit))
    as.numeric(u/(u+df.residual(fit)))
  }
  r2 <- 1-sum(residuals(model)^2)/sum((y-mean(y))^2)
  dx <- 1-sum(residuals(aux)^2)/sum((d-mean(d))^2)
  r <- cor(y,d)^2
  short <- cov(y,d)/var(d)
  rv <- sensemakr::rv(t,dof=df,alpha=1)
  ra <- sensemakr::rv(t,dof=df)
  extreme <- sensemakr::xrv(t,dof=df,alpha=1)
  # Oster quadratic at delta=1
  top <- min(1,1.3*r2)
  vy <- var(y); vd <- var(d); tx <- vd*(1-dx)
  db <- short-b
  gap <- vy*(top-r2)
  c2 <- -tx*vd*db
  c1 <- (vd-tx)*gap - tx*(vy*(r2-r)+vd*db^2)
  c0 <- vd*db*gap
  roots <- Re(polyroot(c(c0,c1,c2)))
  star <- b-roots[which.min(abs(roots))]
  delta <- b*tx*(vy*(r2-r)+vd*(db+b)^2-b^2*tx)/((vd*db+(vd-tx)*b)*(gap+b^2*tx))
  out <- c(b,se,t,part(model)[1],r2,r,short,dx,rv,ra,extreme,top,delta,star,b-db*(top-r2)/(r2-r))
  rd <- part(aux)[-1]; ry <- part(model)[-c(1,2)]
  bounds <- suppressWarnings(sensemakr::ovb_partial_r2_bound(rd,ry))
  adj <- function(u,v) sensemakr::adjusted_estimate(b,se,df,u,v)
  at <- function(u,v) sensemakr::adjusted_t(b,se,df,u,v)
  u <- bounds$r2dz.x; v <- bounds$r2yz.dx
  bench <- c(t(cbind(rd,ry,rd,ry,adj(rd,ry),at(rd,ry),u,v,adj(u,v),at(u,v))))
  bench[!is.finite(bench)] <- NaN
  axis <- seq(0,p[8],length.out=m)
  u <- rep(axis,each=m); v <- rep(axis,m)
  grids <- c(adj(u,v),sensemakr::adjusted_se(se,df,u,v),at(u,v))
  if (iv) {
    fit <- iv_fit(y,d,z,x)
    fs <- fit$models$fs; rf <- fit$models$rf
    pi <- coef(fs)[1]; g <- coef(rf)[1]
    vs <- vcov(fs)[1,1]; vr <- vcov(rf)[1,1]
    cv <- cor(resid(fs),resid(rf))*sqrt(vs*vr)
    est <- fit$estimates$iv$estimate
    vse <- sqrt(vr+est^2*vs-2*est*cv)/abs(pi)
    # Evaluate the large F via residual cross-products to avoid squaring rounded t.
    res <- qr.resid(qr(x),cbind(d,z))
    ss <- crossprod(res)
    Fstat <- df*ss[1,2]^2/(ss[1,1]*ss[2,2]-ss[1,2]^2)
    out <- c(out,est,vse,Fstat,g,g/sqrt(vr),rv(fit,alpha=1),rv(fit),
             fit$estimates$iv$conf.int,xrv(fit,alpha=1))
    # AR inversion at bias-factor thresholds using FS/RF covariance
    w <- df*u*v/(1-u)
    A <- pi^2-w*vs
    H <- g*pi-w*cv
    disc <- w*(pi^2*vr+g^2*vs-2*g*pi*cv-w*(vs*vr-cv^2))
    root <- ifelse(A>0 & disc>=0,sqrt(pmax(0,disc)),NaN)
    grids <- c(grids,sensemakr::adjusted_t(g,sqrt(vr),df,u,v),(H-root)/A,(H+root)/A)
  } else out <- c(out,rep(0,10))
  as.double(c(out,bench,grids))
}
invisible(run())
for (i in seq_len(as.integer(args[3]))) {
  t0 <- Sys.time()
  result <- run()
  elapsed <- as.numeric(difftime(Sys.time(),t0,units="secs"))*1000
  cat(sprintf("%.17g\n",elapsed))
  writeBin(result,paste0(args[2],i))
}
