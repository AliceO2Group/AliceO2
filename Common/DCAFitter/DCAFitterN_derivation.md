# DCAFitterN derivation notes

This file combines the extracted content of
`~/Downloads/DCAFitterN_derivation_for_codex.md` with the O2-specific covariance
updates made in `include/DCAFitter/DCAFitterN.h`.

## 1. Convention check from the extracted scan

The extracted scan starts with a matrix named `M_i` and states that it maps local
track coordinates to global coordinates:

```text
p_i^g = M_i p_i
```

but the printed 2D block

```text
[ cos(alpha_i)   sin(alpha_i) ]
[ -sin(alpha_i)  cos(alpha_i) ]
```

is the inverse of the O2 local-to-global rotation.  O2 uses

```text
R_i =
[ cos(alpha_i)  -sin(alpha_i)  0 ]
[ sin(alpha_i)   cos(alpha_i)  0 ]
[ 0              0             1 ]
```

with

```text
p_i^g = R_i p_i,        p_i = R_i^T p_i^g .
```

The later extracted formulas note this possible sign reversal.  The code in
`DCAFitterN.h` matches the O2 convention above.  In the rest of this document
`R_i` is always the O2 local-to-global rotation.

## 2. Weighted N-prong vertex fit

For track `i`, let the current point in its local frame be

```text
p_i = (x_i, y_i, z_i)^T .
```

Let `B_i` be the inverse covariance, or information matrix, for this local
point.  The fitted vertex `V` is in the global frame.  Its representation in
track `i`'s local frame is `R_i^T V`, so the residual is

```text
Delta_i = p_i - R_i^T V .
```

The weighted objective is

```text
chi2 = 1/2 sum_i Delta_i^T B_i Delta_i .
```

For fixed track points, differentiating with respect to `V` gives

```text
A V = sum_i R_i B_i p_i
```

where

```text
A = sum_i R_i B_i R_i^T .
```

Therefore

```text
V = A^{-1} sum_i R_i B_i p_i .
```

Define

```text
T_i = A^{-1} R_i B_i .
```

Then

```text
V = sum_i T_i p_i .
```

This is the `calcInverseWeight`, `calcPCACoefs`, and `calcPCA` structure in the
code.  The useful identity is

```text
sum_i T_i R_i^T = I .
```

## 3. Residuals after eliminating the vertex

Substituting `V = sum_k T_k p_k` into the residual gives

```text
Delta_i = sum_k D_ik p_k
```

with

```text
D_ik = delta_ik I - R_i^T T_k .
```

The fit parameters are the local running coordinates `x_k`.  During one Newton
linearization, `R_i`, `B_i`, `A`, and `T_i` are treated as fixed.  Each track
point depends only on its own parameter:

```text
d p_i / d x_k = delta_ik p_i'
```

so

```text
d Delta_i / d x_k = D_ik p_k'
```

and

```text
d^2 Delta_i / d x_k d x_l = delta_kl D_ik p_k'' .
```

## 4. Track derivatives in the O2 local frame

O2 central-barrel parameters are

```text
(Y, Z, snp, tgl, q/pt)
```

where

```text
snp = sin(phi_local),      csp = sqrt(1 - snp^2),
tgl = tan(lambda),         kappa = curvature = (q/pt) Bz B2C .
```

For the fast constant-`Bz` helix model:

```text
d snp / dX = kappa
dY / dX = snp / csp
dZ / dX = tgl / csp
```

and

```text
d2Y / dX2 = kappa / csp^3
d2Z / dX2 = kappa tgl snp / csp^3 .
```

Thus

```text
p_i'  = (1, dY/dX, dZ/dX)^T
p_i'' = (0, d2Y/dX2, d2Z/dX2)^T .
```

This matches `TrackDeriv::set`.

## 5. Gradient and Hessian

With symmetric `B_i`,

```text
g_k = d chi2 / d x_k
    = sum_i Delta_i^T B_i D_ik p_k' .
```

The exact Hessian is

```text
H_kl =
  sum_i (D_il p_l')^T B_i (D_ik p_k')
  + delta_kl sum_i Delta_i^T B_i D_ik p_k'' .
```

The first term is the Gauss-Newton term.  It contributes to diagonal and mixed
Hessian elements.  The second term is the residual-curvature term.  Since each
trajectory has an intrinsic second derivative only with respect to its own
running coordinate, this term contributes only when `k == l`.  This is the
reason for the code condition

```cpp
if (i == j) {
  ...
}
```

when computing the Hessian element `H_ij`.

The implementation solves

```text
H dX = g
```

and then applies

```text
X_new = X_old - dX .
```

This is equivalent to the more usual Newton notation `deltaX = -H^{-1} g`.

## 6. No-error special case

For the absolute-distance fit, take all information matrices as identity:

```text
B_i = I .
```

Then

```text
A = N I,       A^{-1} = (1/N) I,
T_i = (1/N) R_i .
```

The vertex is the average of global track points:

```text
V = (1/N) sum_i R_i p_i .
```

The residual is

```text
Delta_i = p_i - (1/N) sum_j R_i^T R_j p_j .
```

Define

```text
R_ij = (1/N) R_i^T R_j .
```

With the O2 convention,

```text
R_i^T R_j =
[ cos(ai-aj)   sin(ai-aj)  0 ]
[ -sin(ai-aj)  cos(ai-aj)  0 ]
[ 0            0           1 ] .
```

This matches the code definitions

```cpp
mCosDif[i][j] = (ci*cj + si*sj) / N;
mSinDif[i][j] = (si*cj - ci*sj) / N;
```

and the residual derivative components in `calcResidDerivativesNoErr`.

## 7. Track information matrix involving the local X axis

The old DCAFitterN code assigned a dummy uncertainty to local `X`, derived from
the local `Y` uncertainty.  The corrected treatment derives longitudinal vertex
information from the track geometry.

At fixed local `X`, the track measures `(Y,Z)` with covariance

```text
C_YZ =
[ C_YY  C_YZ ]
[ C_YZ  C_ZZ ] .
```

Let

```text
D = C_YY C_ZZ - C_YZ^2
```

and

```text
W = C_YZ^{-1}
  = 1/D [ C_ZZ   -C_YZ ]
        [ -C_YZ   C_YY ] .
```

Writing

```text
wYY =  C_ZZ / D
wYZ = -C_YZ / D
wZZ =  C_YY / D
```

and

```text
y' = dY/dX = snp/csp
z' = dZ/dX = tgl/csp
```

the vertex measurement matrix in local `(X,Y,Z)` coordinates is

```text
H =
[ -y'  1  0 ]
[ -z'  0  1 ] .
```

The local 3D information matrix is

```text
I = H^T W H .
```

Its independent elements are

```text
I_YY = wYY
I_YZ = wYZ
I_ZZ = wZZ
I_XY = -(wYY y' + wYZ z')
I_XZ = -(wYZ y' + wZZ z')
I_XX = y'^2 wYY + 2 y' z' wYZ + z'^2 wZZ .
```

These are the six members of `TrackCovI`:

```text
sxx, sxy, sxz, syy, syz, szz .
```

To combine tracks in the global frame, rotate the local information:

```text
I_i^g = R_i I_i R_i^T .
```

The vertex covariance is then

```text
C_V = (sum_i I_i^g)^{-1} .
```

## 8. Parent momentum covariance

The parent momentum is the sum of independent daughter momenta:

```text
P = sum_i p_i,        C_P = sum_i C_{p_i} .
```

For one O2 daughter track,

```text
px = pt (csp cos(alpha) - snp sin(alpha))
py = pt (snp cos(alpha) + csp sin(alpha))
pz = pt tgl
```

with `pt = |q|/|q/pt|`.  The charge is treated as exact and discrete.  The
derivatives with respect to native momentum parameters `(snp, tgl, q/pt)` are

```text
dpx/dsnp = -pt (snp cos(alpha)/csp + sin(alpha))
dpy/dsnp =  pt (cos(alpha) - snp sin(alpha)/csp)
dpz/dtgl =  pt

dpx/d(q/pt) = -px / (q/pt)
dpy/d(q/pt) = -py / (q/pt)
dpz/d(q/pt) = -pz / (q/pt)
```

and the omitted mixed derivatives in this Jacobian are zero:

```text
dpx/dtgl = 0,      dpy/dtgl = 0,
dpz/dsnp = 0 .
```

Let `A` be this 3 by 3 Jacobian and let `C_a` be the daughter covariance
submatrix in the native momentum-parameter order `(snp,tgl,q/pt)`.  Then

```text
C_p = A C_a A^T .
```

The six independent elements of `C_p` are accumulated into the O2 lab covariance
slots

```text
cov[9], cov[13], cov[14], cov[18], cov[19], cov[20]
```

which correspond to

```text
Cov(px,px), Cov(py,px), Cov(py,py),
Cov(pz,px), Cov(pz,py), Cov(pz,pz).
```

## 9. Parent track covariance

The final lab covariance passed to the O2 parent constructor contains the fitted
vertex covariance and the summed parent momentum covariance:

```text
C_lab =
[ C_V   0   ]
[ 0     C_P ] .
```

Position-momentum cross-covariances are not included in this approximation.
The existing O2 constructor

```cpp
TrackParCov(xyz, pxpypz, cov, charge, sectorAlpha)
```

then transforms this lab covariance to the selected parent track frame,
including the parent `alpha` convention.

## 10. Regularization of singular or weakly constrained covariance matrices

### Single-track `TrackCovI`

The matrix

```text
I = H^T W H
```

has rank at most two for one track, because one track measures only the two
coordinates transverse to its own trajectory.  The null direction is the local
track tangent

```text
t = (1, y_prime, z_prime)^T .
```

Indeed

```text
H t = 0,        I t = 0 .
```

Therefore a single-track `TrackCovI` is positive semidefinite, not positive
definite.  Inverting this 3D matrix by itself is not meaningful; the apparent
negative diagonal elements seen in such an inverse are numerical symptoms of
trying to invert a rank-deficient information matrix.  The physically meaningful
inverse at single-track level is only the original 2 by 2 `(Y,Z)` covariance.

For the multi-track vertex fit, different track directions usually make

```text
A = sum_i R_i I_i R_i^T
```

full rank.  However, nearly parallel or otherwise weak geometries can still make
the longitudinal eigenvalue very small.  To avoid an exactly singular
single-track contribution while preserving the measured `(Y,Z)` block, the code
may add a weak positive longitudinal prior only to `I_XX`:

```text
I_XX -> I_XX + 1/sigma_X,prior^2 .
```

In code this is implemented as

```cpp
static constexpr float XRegErrFactor = 10.f;
...
if (xRegErrFactor > 0.f) {
  sxx += 1.f / (cyy * xRegErrFactor);
}
```

This is different from multiplying `I_XX` by a number below one.  A reduction of
`I_XX` can make the matrix indefinite, while adding a positive diagonal term
keeps the information matrix positive definite in the tangent direction and does
not alter `I_YY`, `I_YZ`, or `I_ZZ`.

The regularization should remain weak.  It is a numerical stabilizer for badly
conditioned geometries, not an additional detector measurement of the local
track `X` coordinate.  For this reason it is applied **only** where an invertible
single-track contribution is actually required, i.e. for the `I_i` entering the
chi2 minimization (`mTrcEInv`, hence `calcInverseWeight()`, `calcPCACoefs()`,
`calcChi2()` and the Newton Hessian).  `calcPCACovMatrix()` rebuilds the `I_i`
with `TrackCovI::XRegNone`: there the prior is not needed (the sum over prongs is
inverted, not the individual terms, and a genuinely ill-conditioned sum is
detected and replaced by a loose dummy covariance), and including it would make
the reported longitudinal vertex error follow the dummy `XRegErrFactor * C_YY`
instead of the track slopes.

### `calcPCACovMatrix()`

The vertex covariance is

```text
C_V = A^-1,        A = sum_i R_i I_i R_i^T .
```

If `A` is singular or ill-conditioned, returning a small fallback covariance
would incorrectly shrink the uncertainty along the weakly constrained direction.
The conservative behavior is:

1. Check that `A` is compatible with a positive-definite information matrix.
2. Reject cases where the determinant is too small compared with the diagonal
   scale.
3. Invert only when these checks pass.
4. If inversion fails, or if the inverted covariance has non-positive diagonal
   elements, return a deliberately loose fallback covariance.

The code uses the leading-minor checks

```text
A_XX > 0,
det(A_XY block) > 0,
det(A) > epsilon max(diag(A))^3
```

with

```text
epsilon = 1e-12 .
```

On failure, it returns a diagonal covariance with

```text
sigma^2 = 1e6 cm^2 .
```

This corresponds to a 10 m uncertainty in each coordinate.  It is intentionally
loose: the fallback marks the parent vertex as poorly constrained rather than
creating an artificially precise parent covariance.

## 11. Code changes summarized

1. `TrackCovI` now stores a full symmetric local 3D information matrix.
2. The dummy `XerrFactor` approximation was removed.
3. PCA weights and chi2 derivatives now use `sxx,sxy,sxz,syy,syz,szz`.
4. PCA covariance is the inverse of the summed global information matrix.
5. The Hessian residual-curvature term is restricted to diagonal Hessian
   elements.
6. `correctTracks()` now propagates the actual candidate track state with O2's
   analytic constant-`Bz` transport, keeping `mCandTr` and `mTrPos`
   synchronized.
7. `createParentTrackParCov()` now propagates daughter momentum covariance from
   native O2 `(snp,tgl,q/pt)` parameters to lab `(px,py,pz)` before constructing
   the parent `TrackParCov`.

## 12. Collinear prongs of a massless parent (`setCollinearMode`)

For a massless parent (photon conversion) the two prongs have the same position
and direction at the decay point.  For (nearly) collinear prongs the DCA
constrains the vertex along the flight direction only weakly: near the tangency
point the XY gap between the prong circles grows quadratically with the path
`s`, `d(s) ~ d0 + s^2 (1/rA + 1/rB)/2`, and the Z separation changes only with
the (vanishing) slope difference.  In a solenoidal field the prong directions
change with the path as `d snp_i / dX = kappa_i`, with opposite signs for
opposite charges, so requiring equal directions fixes the vertex along the
flight direction with

```text
sigma_X ~ sigma(dsnp) / |kappa_0 - kappa_1| .
```

### 12.1 `CollinearPenalty`

The DCA chi2 of the x-parameterized fit gets the term

```text
P = w_phi dPhi^2 + w_tgl dTgl^2,
dPhi = phi_0(x_0) - phi_1(x_1),   phi_i = alpha_i + asin(snp_i(x_i)),
w_phi = 1/(sig2_snp0/csp0^2 + sig2_snp1/csp1^2),   w_tgl = 1/(sig2_tgl0 + sig2_tgl1).
```

`dTgl` does not depend on `x` for constant `Bz`; it only enters the chi2 value.
With `phi_i' = kappa_i/csp_i` and `phi_i'' = kappa_i^2 snp_i/csp_i^3`, the
(halved, as for the chi2) derivatives added to the Newton system are

```text
g_0 += w dPhi phi_0' ,                 g_1 -= w dPhi phi_1' ,
H_00 += w (phi_0'^2 + dPhi phi_0'') ,  H_11 += w (phi_1'^2 - dPhi phi_1'') ,
H_10 -= w phi_0' phi_1' .
```

The penalty Hessian acts along `(kappa_0, -kappa_1)`, which for opposite
charges is the joint sliding of both prongs along the common direction, i.e.
the weak eigen-direction of the DCA Hessian.  For the abs. DCA minimization `P`
is scaled by `sum_i (C_YY,i + C_ZZ,i)/4`, the ratio of the abs. to the weighted
chi2 of 2 prongs.

The vertex covariance gets the information along the unit common direction `u`,
using `d phi_i / d s = kappa_i cos(lambda_i)` along the 3D path:

```text
I_u = w_phi (kappa_0 cos(lambda_0) - kappa_1 cos(lambda_1))^2 ,   A -> A + I_u u u^T .
```

It is always combined with the slope-driven track information (section 7), also
with `setOldMode(true)`: the dummy X error of the old mode would define a much
too small error along the flight direction of collinear prongs.

### 12.2 `CollinearConstrained`

Both prongs are rotated to a common frame (`alpha` = parent azimuth at the
seed) and propagated to a common `X`.  The model of the massless decay at
`X_V = X + dX` is

```text
s_i(X_V) = (y, z, snp, tgl, q_i),  i = 0, 1,
theta = (dX, y, z, snp, tgl, q_0, q_1)       (7 parameters, 10 measurements, ndf = 3).
```

Linearizing the transport from `X_V` back to `X`,

```text
s_i(X) = F_i theta,   F_i = [ -s_i' | E_shared | e_qi ],   s_i' = (snp_i/csp_i, tgl_i/csp_i, kappa_i, 0, 0),
theta  = (sum_i F_i^T C_i^-1 F_i)^-1 sum_i F_i^T C_i^-1 s_i ,
Cov(theta) = (sum_i F_i^T C_i^-1 F_i)^-1 .
```

After each solution the prongs are propagated to `X + dX` and the step is
repeated until `|dX| < mMinParamChange` (Gauss-Newton).  The normal matrix is
singular for `kappa_0 = kappa_1` (no field or equal curvatures), hence the fit
requires opposite charges and a field (`FailCollinear` otherwise).

Outputs:

* vertex `V = R(alpha) (X_V, y, z)`, covariance `R C_(dX,y,z) R^T`;
* neutral parent at `X_V` in frame `alpha`: `(y, z, snp, tgl, 1/pT)` with
  `1/pT = |q_0||q_1|/(|q_0|+|q_1|)` (i.e. `pT = pT_0 + pT_1`) and covariance
  `J Cov(theta) J^T`. The `dX` column of `J` is `(-snp/csp, -tgl/csp, 0, 0, 0)`:
  the parent parameters are defined at the fixed `X = X_V`, so the vertex X
  uncertainty is moved to `y, z` along the parent direction;
  `d(1/pT)/dq_i = sign(q_i) (1/pT)^2 / q_i^2`.

### 12.3 `CollinearConstrainedOpt`

At convergence the Gauss-Newton step of 12.2 gives `sum_i F_i^T W_i r_i = 0`
with the weights `W_i = C_i^-1` treated as constants. But the prong covariances
depend on the vertex position, `C_i = C_i(X)`: they grow when the prongs are
extrapolated inward and include the multiple scattering of the material
crossed. Minimizing the chi2 of 12.2 over the 6 parameters other than `dX` at a
fixed `X` (the `q_i` are free, which is the same as using the 4x4
`(y, z, snp, tgl)` covariances `C_i^(4)` of the prongs) gives the profile

```text
chi2(X) = d(X)^T S(X)^-1 d(X),   d = s_0^(4) - s_1^(4),   S = C_0^(4) + C_1^(4),
```

whose X-derivative has, besides the Gauss-Newton term, `d^T (dS^-1/dX) d`.
Since `E[d d^T] = S`, this term pulls the minimum toward the X where `S` is
larger, i.e. inward (a radius scan of `chi2(X)` is biased this way). The
Gaussian likelihood has the normalization term,

```text
-2 ln L(X) = d^T S^-1 d + ln det S,     d(ln det S)/dX = tr(S^-1 dS/dX),
```

which cancels that pull on average, but not candidate by candidate. The
`CollinearConstrainedOpt` mode minimizes `-2 ln L(X)` by a grid search around
the Gauss-Newton `X_V` (re-centring the window at its edge if needed) refined
by a parabola, moving the prongs analytically from `X_V`. At the new `X` the
normal equations of 12.2 are solved once more and the solution is conditioned
on `dX = 0`:

```text
theta_a -> theta_a - Cov(theta)_a0 / Cov(theta)_00 * theta_0,   theta_0 -> 0,
```

keeping the full `Cov(theta)`, i.e. the X uncertainty of the vertex.
