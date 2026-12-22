// =====================================================================
//  cv_forces.h — the control-volume eulerian force readout, one
//  (body, cell) at a time.  Single source for the CUDA kernels
//  (cuda/eulerian_forces.cu) and their CPU twins (ops_2d.cpp, ops_3d.cpp).
//
//  The legacy readout (streaming_sdf_forces_post_{2,3}d) reads pressure on
//  phi = off_pres and viscous stress on phi = off_visc.  Inside and next to
//  the BDIM band the velocity gradient is not the wall gradient, so that
//  readout misses part of the friction and of the pressure gained between
//  its two contours (-3.5 % on Cd at 64 cells/D, -27 % on an oscillating
//  rotary torque; see lilytorch_ansys/results/readout_methods).
//
//  This readout closes a momentum balance on the region inside the contour
//  phi = d, which moves rigidly with the body (d = off_cv, default 2 eps,
//  just outside the band):
//
//      F = -∮ p n + ∮ τ·n - ∮ ρ u ((u - V_b)·n) - dP/dt (+ ∫ ρ g)
//
//  P is the fluid momentum between the body and the contour.  The kernel
//  returns, per body, three groups (2-D: 3 values each, 3-D: 6 values each,
//  forces then moments about the body centre `com`):
//
//    group 0 (pw):  -p ∇H(phi - off_pres)           the legacy pressure
//                                                    channel, bit for bit
//    group 1 (q):   τ·∇H(phi - d)                    viscous stress on the contour
//                 - ring_p ∇p                        pressure between the contours
//                 - ρ u ((u - V_b)·∇H(phi - d))      momentum flux relative to the body
//                 + ρ μ0 ring_m g                    weight of the fluid in the ring
//    group 2 (m):   ρ (u - (1 - μ0) V_b) ring_m      fluid momentum P (and its moment L)
//
//  with ring_p = H(phi - off_pres) - H(phi - d) and ring_m = 1 - H(phi - d).
//  The caller forms F = pw + q - dP/dt and M = M_pw + M_q - dL/dt - V_c × P.
//
//  Density.  Uniform density: ρ = rho[0].  Variable density (two-phase): the
//  caller passes `rho_face`, the projection's face densities ρ_f on the
//  staggered faces, and component a of the weight, momentum and flux terms
//  reads the two a-faces of the cell:
//
//      weight      ρ_g,a = (ρ_f,lo + ρ_f,hi) / 2
//      ρ u_a  →    m_a   = (ρ_f u_a)_lo / 2 + (ρ_f u_a)_hi / 2  (the face momentum)
//      rigid part  ρ_g,a (1 - μ0) V_b,a
//
//  Under the uniform dt*g body force the discrete pressure balances ρ_f g
//  face by face, and the cell sums of the ring pressure (central ∇p = mean of
//  the two face gradients), the weight and the momentum are then exactly face
//  sums of the discrete momentum equation.  The cell density cannot do this:
//  in the last water row at a waterline it is ρ_w, while the harmonic face
//  density above it is ~2 ρ_air, and the ring loses or gains weight that the
//  pressure does not carry (a half-submerged cylinder read 0.877 of
//  Archimedes at d = 4h and 0.829 at d = 8h; with ρ_f it reads 0.925 at
//  every d).  A cell-centred `rho` field without `rho_face` is still read as
//  the density of every term.
//
//  Notes on the form:
//  * The pressure is kept in residual form: -p ∇H(phi - d) equals
//    -p ∇H(phi - off_pres) - ring_p ∇p by summation by parts, so away from
//    walls the two are identical, and the pw group stays exactly the legacy
//    pressure record.  The residual form also closes the volume correctly
//    where the ring meets a wall or the region of another body.
//  * P includes the BDIM interior and subtracts the rigid momentum
//    (1 - μ0) V_b (validated as the most accurate variant).  Cells deeper
//    than phi = -eps - h carry u = V_b exactly and are skipped.
//  * Only interior cells (not the ghost layer) enter groups 1 and 2.
//  * The gravity term is non-zero only under the legacy uniform dt*g body
//    force (two-phase), where p carries the hydrostatic head.  Under the
//    well-balanced split p is the dynamic pressure and the caller passes 0.
//  * Torques are about the body centre (kin com).  The moving-centre term
//    -V_c × P is added by the caller.
//
//  Layout of `kin` per body (shared with the streaming kernels):
//    2-D (11): [R^T 0..3 | pos 4,5 | com 6,7 | lin_vel 8,9 | omega 10]
//    3-D (21): [R^T 0..8 | pos 9..11 | com 12..14 | lin_vel 15..17 | omega 18..20]
//  and V_b(x) = lin_vel + omega × (x - com), as the streaming kernels impose it.
// =====================================================================
#pragma once

#include <cmath>
#include <cstdint>

#include "interp.h"

#if defined(__CUDACC__)
#define LT_CV_FN __host__ __device__ __forceinline__
#else
#define LT_CV_FN inline
#endif

// Device code calls the CUDA math overloads, host code the <cmath> ones —
// the same functions the legacy kernel and its CPU twin call, so the pw
// group reproduces the legacy pressure record bit for bit on each backend.
#if defined(__CUDA_ARCH__)
#define LT_CV_SIN(x)  sin(x)
#define LT_CV_COS(x)  cos(x)
#define LT_CV_EXP(x)  exp(x)
#define LT_CV_SQRT(x) sqrt(x)
#else
#define LT_CV_SIN(x)  std::sin(x)
#define LT_CV_COS(x)  std::cos(x)
#define LT_CV_EXP(x)  std::exp(x)
#define LT_CV_SQRT(x) std::sqrt(x)
#endif

namespace lilytorch_kernels {
namespace cvf {

// Number of output channels per body.
constexpr int kOut2d = 9;    // [Fpw x,y, Mpw z | Fq x,y, Mq z | P x,y, L z]
constexpr int kOut3d = 18;   // [Fpw 3, Mpw 3 | Fq 3, Mq 3 | P 3, L 3]

template <typename scalar_t>
struct Args2d {
    const scalar_t* F_flat; const int64_t* F_offsets;
    const int64_t* body_shapes; const scalar_t* body_meta; const scalar_t* kin;
    const int64_t* aabb_lo; const int64_t* aabb_dim;
    const scalar_t* gx; const scalar_t* gy;
    const scalar_t* sdf_cc; const int32_t* owner_cc;
    const scalar_t* u; const scalar_t* v; const scalar_t* p;
    const scalar_t* nu_rho; const scalar_t* rho;
    // nullptr, or the face densities (2, Ngx, Ngy) in the velocity layout:
    // [0][i][j] is the x-face at the low side of cell (i, j), [1] the y-faces.
    const scalar_t* rho_face;
    int64_t nu_rho_size, rho_size;
    int Ngx, Ngy, B, interp_method;
    scalar_t inv_h, inv_eps, eps;
    scalar_t off_pres, off_cv, blend_eps;
    scalar_t cut_lo;   // min(off_pres, 0) - eps - h : below it nothing contributes
    scalar_t cut_m;    // -eps - h : the momentum / weight terms start above it
    scalar_t grav_x, grav_y;
};

template <typename scalar_t>
struct Args3d {
    const scalar_t* F_flat; const int64_t* F_offsets;
    const int64_t* body_shapes; const scalar_t* body_meta; const scalar_t* kin;
    const int64_t* aabb_lo; const int64_t* aabb_dim;
    const scalar_t* gx; const scalar_t* gy; const scalar_t* gz;
    const scalar_t* sdf_cc; const int32_t* owner_cc;
    const scalar_t* u; const scalar_t* v; const scalar_t* w; const scalar_t* p;
    const scalar_t* nu_rho; const scalar_t* rho;
    // nullptr, or the face densities (3, Ngx, Ngy, Ngz), velocity layout.
    const scalar_t* rho_face;
    int64_t nu_rho_size, rho_size;
    int Ngx, Ngy, Ngz, B, interp_method;
    scalar_t inv_h, inv_eps, eps;
    scalar_t off_pres, off_cv, blend_eps;
    scalar_t cut_lo, cut_m;
    scalar_t grav_x, grav_y, grav_z;
};

// ---- smoothing kernels (identical arithmetic to the legacy readout) ------

// H_eps(s) with the argument clamped to [-1, 1]: the Heaviside the legacy
// band measure differentiates.  `s` is phi - offset.
template <typename scalar_t>
LT_CV_FN scalar_t heav(scalar_t s, scalar_t inv_eps) {
    const scalar_t pi = (scalar_t)3.141592653589793;
    scalar_t x = s * inv_eps;
    x = x < (scalar_t)-1 ? (scalar_t)-1 : (x > (scalar_t)1 ? (scalar_t)1 : x);
    return (scalar_t)0.5 * ((scalar_t)1 + x + LT_CV_SIN(pi * x) / pi);
}

// BDIM fluid fraction mu0 = H_eps(phi), exactly 0 / 1 outside the open band
// (Body.mu_funcs).
template <typename scalar_t>
LT_CV_FN scalar_t mu0_of(scalar_t phi, scalar_t inv_eps) {
    const scalar_t pi = (scalar_t)3.141592653589793;
    const scalar_t x = phi * inv_eps;
    if (x <= (scalar_t)-1) return (scalar_t)0;
    if (x >= (scalar_t)1) return (scalar_t)1;
    return (scalar_t)0.5 * ((scalar_t)1 + x + LT_CV_SIN(pi * x) / pi);
}

// Smoothed delta (1 + cos(pi s/eps)) / (2 eps) on the open band, as the
// legacy per-body-normal readout writes it.
template <typename scalar_t>
LT_CV_FN scalar_t delta_of(scalar_t s, scalar_t inv_eps) {
    const scalar_t pi = (scalar_t)3.141592653589793;
    const scalar_t d = s * inv_eps;
    const scalar_t hie = (scalar_t)0.5 * inv_eps;
    return (d > (scalar_t)-1 && d < (scalar_t)1) ? ((scalar_t)1 + LT_CV_COS(pi * d)) * hie
                                                 : (scalar_t)0;
}

// ---- 2-D stencils ---------------------------------------------------------

// edge_order=2 gradient of H_eps(phi - off), the legacy heaviside_grad_2d.
template <typename scalar_t>
LT_CV_FN void hgrad_2d(const scalar_t* __restrict__ S, const int Ngx, const int Ngy,
                       const int i, const int j, const scalar_t off,
                       const scalar_t inv_eps, const scalar_t inv_h,
                       scalar_t& gHx, scalar_t& gHy)
{
#define CV_H2(ii, jj) heav<scalar_t>(S[(int64_t)(ii) * Ngy + (jj)] - off, inv_eps)
    gHx = 0; gHy = 0;
    if (Ngx >= 3) {
        if (i == 0) gHx = ((scalar_t)(-3)*CV_H2(0,j) + (scalar_t)4*CV_H2(1,j) - CV_H2(2,j)) * (scalar_t)0.5 * inv_h;
        else if (i == Ngx-1) gHx = ((scalar_t)3*CV_H2(Ngx-1,j) - (scalar_t)4*CV_H2(Ngx-2,j) + CV_H2(Ngx-3,j)) * (scalar_t)0.5 * inv_h;
        else gHx = (CV_H2(i+1,j) - CV_H2(i-1,j)) * (scalar_t)0.5 * inv_h;
    } else if (Ngx == 2) gHx = (CV_H2(1,j) - CV_H2(0,j)) * inv_h;
    if (Ngy >= 3) {
        if (j == 0) gHy = ((scalar_t)(-3)*CV_H2(i,0) + (scalar_t)4*CV_H2(i,1) - CV_H2(i,2)) * (scalar_t)0.5 * inv_h;
        else if (j == Ngy-1) gHy = ((scalar_t)3*CV_H2(i,Ngy-1) - (scalar_t)4*CV_H2(i,Ngy-2) + CV_H2(i,Ngy-3)) * (scalar_t)0.5 * inv_h;
        else gHy = (CV_H2(i,j+1) - CV_H2(i,j-1)) * (scalar_t)0.5 * inv_h;
    } else if (Ngy == 2) gHy = (CV_H2(i,1) - CV_H2(i,0)) * inv_h;
#undef CV_H2
}

// edge_order=2 gradient of the raw union SDF, the legacy sdf_grad_2d.
template <typename scalar_t>
LT_CV_FN void sgrad_2d(const scalar_t* __restrict__ S, const int Ngx, const int Ngy,
                       const int i, const int j, const scalar_t inv_h,
                       scalar_t& gsx, scalar_t& gsy)
{
#define CV_S2(ii, jj) (S[(int64_t)(ii) * Ngy + (jj)])
    gsx = 0; gsy = 0;
    if (Ngx >= 3) {
        if (i == 0) gsx = ((scalar_t)(-3)*CV_S2(0,j) + (scalar_t)4*CV_S2(1,j) - CV_S2(2,j)) * (scalar_t)0.5 * inv_h;
        else if (i == Ngx-1) gsx = ((scalar_t)3*CV_S2(Ngx-1,j) - (scalar_t)4*CV_S2(Ngx-2,j) + CV_S2(Ngx-3,j)) * (scalar_t)0.5 * inv_h;
        else gsx = (CV_S2(i+1,j) - CV_S2(i-1,j)) * (scalar_t)0.5 * inv_h;
    } else if (Ngx == 2) gsx = (CV_S2(1,j) - CV_S2(0,j)) * inv_h;
    if (Ngy >= 3) {
        if (j == 0) gsy = ((scalar_t)(-3)*CV_S2(i,0) + (scalar_t)4*CV_S2(i,1) - CV_S2(i,2)) * (scalar_t)0.5 * inv_h;
        else if (j == Ngy-1) gsy = ((scalar_t)3*CV_S2(i,Ngy-1) - (scalar_t)4*CV_S2(i,Ngy-2) + CV_S2(i,Ngy-3)) * (scalar_t)0.5 * inv_h;
        else gsy = (CV_S2(i,j+1) - CV_S2(i,j-1)) * (scalar_t)0.5 * inv_h;
    } else if (Ngy == 2) gsy = (CV_S2(i,1) - CV_S2(i,0)) * inv_h;
#undef CV_S2
}

// Range of phi over the cells the two stencils above read at (i, j), centre
// included.  If every value saturates a Heaviside, its gradient is exactly 0.
template <typename scalar_t>
LT_CV_FN void stencil_range_2d(const scalar_t* __restrict__ S, const int Ngx, const int Ngy,
                               const int i, const int j, scalar_t& pmin, scalar_t& pmax)
{
    const scalar_t c = S[(int64_t)i * Ngy + j];
    pmin = c; pmax = c;
    int xs[2], ys[2]; int nx = 0, ny = 0;
    if (Ngx >= 3) {
        if (i == 0) { xs[0] = 1; xs[1] = 2; }
        else if (i == Ngx-1) { xs[0] = Ngx-2; xs[1] = Ngx-3; }
        else { xs[0] = i-1; xs[1] = i+1; }
        nx = 2;
    } else if (Ngx == 2) { xs[0] = 0; xs[1] = 1; nx = 2; }
    if (Ngy >= 3) {
        if (j == 0) { ys[0] = 1; ys[1] = 2; }
        else if (j == Ngy-1) { ys[0] = Ngy-2; ys[1] = Ngy-3; }
        else { ys[0] = j-1; ys[1] = j+1; }
        ny = 2;
    } else if (Ngy == 2) { ys[0] = 0; ys[1] = 1; ny = 2; }
    for (int a = 0; a < nx; ++a) {
        const scalar_t s = S[(int64_t)xs[a] * Ngy + j];
        pmin = s < pmin ? s : pmin; pmax = s > pmax ? s : pmax;
    }
    for (int a = 0; a < ny; ++a) {
        const scalar_t s = S[(int64_t)i * Ngy + ys[a]];
        pmin = s < pmin ? s : pmin; pmax = s > pmax ? s : pmax;
    }
}

// Bilinear sample of a body table with its analytic gradient (body frame),
// the legacy bilinear_sample_grad_uniform_2d.
template <typename scalar_t>
LT_CV_FN scalar_t bilinear_grad_2d(
    const scalar_t* __restrict__ F, const int Mx, const int My,
    const scalar_t bx0, const scalar_t by0, const scalar_t inv_dx, const scalar_t inv_dy,
    scalar_t xq, scalar_t yq, scalar_t& gbx, scalar_t& gby)
{
    scalar_t tx = (xq - bx0) * inv_dx, ty = (yq - by0) * inv_dy;
    tx = tx < (scalar_t)0 ? (scalar_t)0 : (tx > (scalar_t)(Mx - 1) ? (scalar_t)(Mx - 1) : tx);
    ty = ty < (scalar_t)0 ? (scalar_t)0 : (ty > (scalar_t)(My - 1) ? (scalar_t)(My - 1) : ty);
    int ix = (int)tx; if (ix > Mx - 2) ix = Mx - 2;
    int iy = (int)ty; if (iy > My - 2) iy = My - 2;
    const scalar_t fx = tx - (scalar_t)ix, fy = ty - (scalar_t)iy;
    const int s1 = My, base = ix*s1 + iy;
    const scalar_t c00 = F[base], c01 = F[base+1], c10 = F[base+s1], c11 = F[base+s1+1];
    const scalar_t omfx = (scalar_t)1-fx, omfy = (scalar_t)1-fy;
    const scalar_t val = omfx*(omfy*c00 + fy*c01) + fx*(omfy*c10 + fy*c11);
    const scalar_t dfx = omfy*(c10-c00) + fy*(c11-c01);
    const scalar_t dfy = omfx*(c01-c00) + fx*(c11-c10);
    gbx = dfx * inv_dx; gby = dfy * inv_dy;
    return val;
}

template <typename scalar_t>
LT_CV_FN scalar_t body_phi_2d(const Args2d<scalar_t>& A, const int c,
                              const scalar_t xc, const scalar_t yc)
{
    const scalar_t* Fc = A.F_flat + A.F_offsets[c];
    const int Mxc = (int)A.body_shapes[c*2+0], Myc = (int)A.body_shapes[c*2+1];
    const scalar_t* Mc = A.body_meta + c*7; const scalar_t* Kc = A.kin + c*11;
    const scalar_t dxc = xc - Kc[4], dyc = yc - Kc[5];
    return sdf_sample_dispatch_2d(A.interp_method, Fc, Mxc, Myc, Mc[0], Mc[1], Mc[4], Mc[5],
                                  Kc[0]*dxc + Kc[1]*dyc, Kc[2]*dxc + Kc[3]*dyc);
}

// Partition-of-unity weight of body b at cell (i, j): the legacy rule
// (soft sigmoid over the covering set, owner_cc, or the recomputed argmin).
template <typename scalar_t>
LT_CV_FN scalar_t weight_2d(const Args2d<scalar_t>& A, const int b, const int i, const int j,
                            const scalar_t xc, const scalar_t yc, const scalar_t s_bself)
{
    const int B = A.B;
    if (A.blend_eps > (scalar_t)0) {
        const scalar_t inv_blend = (scalar_t)1 / A.blend_eps;
        scalar_t Z = 0;
        for (int c = 0; c < B; ++c) {
            const int i0 = (int)A.aabb_lo[c*2+0], j0 = (int)A.aabb_lo[c*2+1];
            const int Ci = (int)A.aabb_dim[c*2+0], Cj = (int)A.aabb_dim[c*2+1];
            if (i < i0 || i >= i0+Ci || j < j0 || j >= j0+Cj) continue;
            const scalar_t s_c = (c == b) ? s_bself : body_phi_2d(A, c, xc, yc);
            Z += (scalar_t)1 / ((scalar_t)1 + LT_CV_EXP(s_c * inv_blend));
        }
        return Z > (scalar_t)0
            ? ((scalar_t)1 / ((scalar_t)1 + LT_CV_EXP(s_bself * inv_blend))) / Z
            : (scalar_t)0;
    }
    if (A.owner_cc != nullptr)
        return (A.owner_cc[(int64_t)i * A.Ngy + j] == b) ? (scalar_t)1 : (scalar_t)0;
    scalar_t smin = (scalar_t)1e30; int bmin = -1;
    for (int c = 0; c < B; ++c) {
        const int i0 = (int)A.aabb_lo[c*2+0], j0 = (int)A.aabb_lo[c*2+1];
        const int Ci = (int)A.aabb_dim[c*2+0], Cj = (int)A.aabb_dim[c*2+1];
        if (i < i0 || i >= i0+Ci || j < j0 || j >= j0+Cj) continue;
        const scalar_t s_c = (c == b) ? s_bself : body_phi_2d(A, c, xc, yc);
        if (s_c < smin) { smin = s_c; bmin = c; }
    }
    return (bmin == b) ? (scalar_t)1 : (scalar_t)0;
}

// Viscous stress at cell (i, j), the legacy stencils (compact MAC diagonal,
// edge_order=2 cross derivatives of the cell-centred velocity).
template <typename scalar_t>
LT_CV_FN void stress_2d(const Args2d<scalar_t>& A, const int i, const int j, const int64_t g,
                        scalar_t& sxx, scalar_t& syy, scalar_t& sxy)
{
    const int Ngx = A.Ngx, Ngy = A.Ngy;
    const scalar_t* up = A.u; const scalar_t* vp = A.v;
    const scalar_t inv_h = A.inv_h;
    const scalar_t nu_rho_val = (A.nu_rho_size == 1) ? A.nu_rho[0] : A.nu_rho[g];
    const int im1 = (i>0)?i-1:0, ip1 = (i+1<Ngx)?i+1:i, im2 = (i>1)?i-2:0, ip2 = (i+2<Ngx)?i+2:(Ngx-1);
    const int jm1 = (j>0)?j-1:0, jp1 = (j+1<Ngy)?j+1:j, jm2 = (j>1)?j-2:0, jp2 = (j+2<Ngy)?j+2:(Ngy-1);
    scalar_t dudx;
    if (i+1 < Ngx) dudx = (up[ip1*Ngy+j] - up[i*Ngy+j]) * inv_h;
    else           dudx = (up[i*Ngy+j]   - up[im1*Ngy+j]) * inv_h;
    scalar_t dvdy;
    if (j+1 < Ngy) dvdy = (vp[i*Ngy+jp1] - vp[i*Ngy+j]) * inv_h;
    else           dvdy = (vp[i*Ngy+j]   - vp[i*Ngy+jm1]) * inv_h;
    const scalar_t u_cc_jm2 = (scalar_t)0.5*(up[i*Ngy+jm2]+up[ip1*Ngy+jm2]);
    const scalar_t u_cc_jm1 = (scalar_t)0.5*(up[i*Ngy+jm1]+up[ip1*Ngy+jm1]);
    const scalar_t u_cc_j0  = (scalar_t)0.5*(up[i*Ngy+j  ]+up[ip1*Ngy+j  ]);
    const scalar_t u_cc_jp1 = (scalar_t)0.5*(up[i*Ngy+jp1]+up[ip1*Ngy+jp1]);
    const scalar_t u_cc_jp2 = (scalar_t)0.5*(up[i*Ngy+jp2]+up[ip1*Ngy+jp2]);
    scalar_t dudy;
    if (Ngy >= 3) {
        if (j == 0) dudy = ((scalar_t)(-3)*u_cc_j0 + (scalar_t)4*u_cc_jp1 - u_cc_jp2) * (scalar_t)0.5 * inv_h;
        else if (j == Ngy-1) dudy = ((scalar_t)3*u_cc_j0 - (scalar_t)4*u_cc_jm1 + u_cc_jm2) * (scalar_t)0.5 * inv_h;
        else dudy = (u_cc_jp1 - u_cc_jm1) * (scalar_t)0.5 * inv_h;
    } else dudy = (u_cc_jp1 - u_cc_jm1) * (scalar_t)0.5 * inv_h;
    const scalar_t v_cc_im2 = (scalar_t)0.5*(vp[im2*Ngy+j]+vp[im2*Ngy+jp1]);
    const scalar_t v_cc_im1 = (scalar_t)0.5*(vp[im1*Ngy+j]+vp[im1*Ngy+jp1]);
    const scalar_t v_cc_i0  = (scalar_t)0.5*(vp[i  *Ngy+j]+vp[i  *Ngy+jp1]);
    const scalar_t v_cc_ip1 = (scalar_t)0.5*(vp[ip1*Ngy+j]+vp[ip1*Ngy+jp1]);
    const scalar_t v_cc_ip2 = (scalar_t)0.5*(vp[ip2*Ngy+j]+vp[ip2*Ngy+jp1]);
    scalar_t dvdx;
    if (Ngx >= 3) {
        if (i == 0) dvdx = ((scalar_t)(-3)*v_cc_i0 + (scalar_t)4*v_cc_ip1 - v_cc_ip2) * (scalar_t)0.5 * inv_h;
        else if (i == Ngx-1) dvdx = ((scalar_t)3*v_cc_i0 - (scalar_t)4*v_cc_im1 + v_cc_im2) * (scalar_t)0.5 * inv_h;
        else dvdx = (v_cc_ip1 - v_cc_im1) * (scalar_t)0.5 * inv_h;
    } else dvdx = (v_cc_ip1 - v_cc_im1) * (scalar_t)0.5 * inv_h;
    sxx = nu_rho_val * (scalar_t)2 * dudx;
    syy = nu_rho_val * (scalar_t)2 * dvdy;
    sxy = nu_rho_val * (dudy + dvdx);
}

// One (body b, cell (i, j)) of the 2-D control-volume readout.  Adds this
// cell's (unscaled: no h^2) contribution to acc[0..8] and returns whether
// the cell can contribute at all.
template <typename scalar_t, bool BODY_NORMAL>
LT_CV_FN bool cell_2d(const Args2d<scalar_t>& A, const int b, const int i, const int j,
                      double* acc)
{
    const int Ngx = A.Ngx, Ngy = A.Ngy;
    const int64_t g = (int64_t)i * Ngy + j;
    const bool soft = A.blend_eps > (scalar_t)0;
    // Ownership gate first, as the legacy readout: under the hard partition
    // an unowned cell contributes exactly nothing.
    if (A.owner_cc != nullptr && !soft && A.owner_cc[g] != b) return false;

    const scalar_t* S = A.sdf_cc;
    const scalar_t phi_c = S[g];
    scalar_t pmin, pmax;
    stencil_range_2d(S, Ngx, Ngy, i, j, pmin, pmax);
    // Outside the contour band every Heaviside is 1: nothing contributes.
    if (pmin >= A.off_cv + A.eps) return false;
    // Deep inside every Heaviside is 0 and u = V_b: nothing contributes.
    if (pmax <= A.cut_lo) return false;

    scalar_t gpx = 0, gpy = 0, gdx = 0, gdy = 0, meas_p = 0, meas_d = 0;
    if (!BODY_NORMAL) {
        hgrad_2d(S, Ngx, Ngy, i, j, A.off_pres, A.inv_eps, A.inv_h, gpx, gpy);
        hgrad_2d(S, Ngx, Ngy, i, j, A.off_cv, A.inv_eps, A.inv_h, gdx, gdy);
    } else {
        scalar_t gux, guy;
        sgrad_2d(S, Ngx, Ngy, i, j, A.inv_h, gux, guy);
        const scalar_t gmag = LT_CV_SQRT(gux*gux + guy*guy);
        meas_p = delta_of(phi_c - A.off_pres, A.inv_eps) * gmag;
        meas_d = delta_of(phi_c - A.off_cv, A.inv_eps) * gmag;
    }
    const bool interior = (i >= 1) && (i <= Ngx - 2) && (j >= 1) && (j <= Ngy - 2);
    const scalar_t Hp = heav(phi_c - A.off_pres, A.inv_eps);
    const scalar_t Hd = heav(phi_c - A.off_cv, A.inv_eps);
    const scalar_t ring_p = Hp - Hd;
    const scalar_t ring_m = (scalar_t)1 - Hd;
    const bool has_pw = BODY_NORMAL ? (meas_p != (scalar_t)0)
                                    : (gpx != (scalar_t)0 || gpy != (scalar_t)0);
    const bool has_d = interior && (BODY_NORMAL ? (meas_d != (scalar_t)0)
                                                : (gdx != (scalar_t)0 || gdy != (scalar_t)0));
    const bool has_ring = interior && (ring_p != (scalar_t)0);
    const bool has_m = interior && (phi_c > A.cut_m) && (ring_m != (scalar_t)0);
    if (!(has_pw || has_d || has_ring || has_m)) return false;

    const scalar_t xc = A.gx[i], yc = A.gy[j];
    const scalar_t* Fb = A.F_flat + A.F_offsets[b];
    const int Mxb = (int)A.body_shapes[b*2+0], Myb = (int)A.body_shapes[b*2+1];
    const scalar_t* Mb = A.body_meta + b*7;
    const scalar_t* Kb = A.kin + b*11;
    const scalar_t dxw = xc - Kb[4], dyw = yc - Kb[5];
    const scalar_t bxq = Kb[0]*dxw + Kb[1]*dyw, byq = Kb[2]*dxw + Kb[3]*dyw;
    // With a hard partition the winner comes from owner_cc, so this body's
    // own phi is needed only for the soft weight (and the per-body normal).
    const bool need_self = soft || (A.owner_cc == nullptr);
    scalar_t s_bself = 0;
    if (!BODY_NORMAL) {
        if (need_self)
            s_bself = sdf_sample_dispatch_2d(A.interp_method, Fb, Mxb, Myb, Mb[0], Mb[1], Mb[4], Mb[5], bxq, byq);
    } else {
        scalar_t gbx, gby;
        s_bself = bilinear_grad_2d(Fb, Mxb, Myb, Mb[0], Mb[1], Mb[4], Mb[5], bxq, byq, gbx, gby);
        scalar_t nbx = gbx*Kb[0] + gby*Kb[2], nby = gbx*Kb[1] + gby*Kb[3];
        const scalar_t nlen = LT_CV_SQRT(nbx*nbx + nby*nby);
        const scalar_t invn = nlen > (scalar_t)0 ? ((scalar_t)1/nlen) : (scalar_t)0;
        nbx *= invn; nby *= invn;
        gpx = meas_p*nbx; gpy = meas_p*nby; gdx = meas_d*nbx; gdy = meas_d*nby;
    }
    const scalar_t wb = weight_2d(A, b, i, j, xc, yc, s_bself);
    if (wb == (scalar_t)0) return false;

    const scalar_t arm_x = xc - Kb[6], arm_y = yc - Kb[7];
    // ---- group 0: the legacy wall-pressure channel, same arithmetic ----
    if (has_pw) {
        const scalar_t p_c = A.p[g];
        const scalar_t fp_x = -p_c*gpx, fp_y = -p_c*gpy;
        const scalar_t fpx = wb*fp_x, fpy = wb*fp_y;
        acc[0] += (double)fpx; acc[1] += (double)fpy;
        acc[2] += (double)arm_x*(double)fpy - (double)arm_y*(double)fpx;
    }
    if (!(has_d || has_ring || has_m)) return true;

    // ---- groups 1 and 2: the control-volume terms ----
    const scalar_t Vbx = Kb[8] - Kb[10]*(yc - Kb[7]);
    const scalar_t Vby = Kb[9] + Kb[10]*(xc - Kb[6]);
    const scalar_t rho_c = (A.rho_size == 1) ? A.rho[0] : A.rho[g];
    const scalar_t ub = (scalar_t)0.5*(A.u[g] + A.u[g + Ngy]);
    const scalar_t vb = (scalar_t)0.5*(A.v[g] + A.v[g + 1]);
    // Variable density: the projection's face densities (see the header).
    const bool vd = (A.rho_face != nullptr) && (has_d || has_m);
    scalar_t rgx = 0, rgy = 0, mux = 0, muy = 0;
    if (vd) {
        const scalar_t* RX = A.rho_face;
        const scalar_t* RY = A.rho_face + (int64_t)Ngx * Ngy;
        rgx = (scalar_t)0.5*(RX[g] + RX[g + Ngy]);
        rgy = (scalar_t)0.5*(RY[g] + RY[g + 1]);
        mux = (scalar_t)0.5*(RX[g]*A.u[g] + RX[g + Ngy]*A.u[g + Ngy]);
        muy = (scalar_t)0.5*(RY[g]*A.v[g] + RY[g + 1]*A.v[g + 1]);
    }
    scalar_t fqx = 0, fqy = 0, mx = 0, my = 0;
    if (has_d) {
        scalar_t sxx, syy, sxy;
        stress_2d(A, i, j, g, sxx, syy, sxy);
        fqx += sxx*gdx + sxy*gdy;
        fqy += sxy*gdx + syy*gdy;
        const scalar_t un = (ub - Vbx)*gdx + (vb - Vby)*gdy;
        if (vd) {
            fqx -= mux*un;
            fqy -= muy*un;
        } else {
            fqx -= rho_c*ub*un;
            fqy -= rho_c*vb*un;
        }
    }
    if (has_ring) {
        const scalar_t half_ih = (scalar_t)0.5 * A.inv_h;
        const scalar_t dpx = (A.p[g + Ngy] - A.p[g - Ngy]) * half_ih;
        const scalar_t dpy = (A.p[g + 1] - A.p[g - 1]) * half_ih;
        fqx -= ring_p*dpx;
        fqy -= ring_p*dpy;
    }
    if (has_m) {
        const scalar_t mu0 = mu0_of(phi_c, A.inv_eps);
        const scalar_t solid = (scalar_t)1 - mu0;
        if (vd) {
            mx = (mux - rgx*solid*Vbx)*ring_m;
            my = (muy - rgy*solid*Vby)*ring_m;
            fqx += rgx*mu0*ring_m*A.grav_x;
            fqy += rgy*mu0*ring_m*A.grav_y;
        } else {
            mx = rho_c*(ub - solid*Vbx)*ring_m;
            my = rho_c*(vb - solid*Vby)*ring_m;
            const scalar_t wg = rho_c*mu0*ring_m;
            fqx += wg*A.grav_x;
            fqy += wg*A.grav_y;
        }
    }
    const double qx = (double)(wb*fqx), qy = (double)(wb*fqy);
    const double px = (double)(wb*mx), py = (double)(wb*my);
    acc[3] += qx; acc[4] += qy; acc[5] += (double)arm_x*qy - (double)arm_y*qx;
    acc[6] += px; acc[7] += py; acc[8] += (double)arm_x*py - (double)arm_y*px;
    return true;
}

// ---- 3-D stencils ---------------------------------------------------------

template <typename scalar_t>
LT_CV_FN void hgrad_3d(const scalar_t* __restrict__ S, const int Ngx, const int Ngy, const int Ngz,
                       const int i, const int j, const int k, const scalar_t off,
                       const scalar_t inv_eps, const scalar_t inv_h,
                       scalar_t& gHx, scalar_t& gHy, scalar_t& gHz)
{
#define CV_H3(ii, jj, kk) heav<scalar_t>(S[(((int64_t)(ii))*Ngy + (jj))*Ngz + (kk)] - off, inv_eps)
    gHx = 0; gHy = 0; gHz = 0;
    if (Ngx >= 3) {
        if (i == 0) gHx = ((scalar_t)(-3)*CV_H3(0,j,k) + (scalar_t)4*CV_H3(1,j,k) - CV_H3(2,j,k)) * (scalar_t)0.5 * inv_h;
        else if (i == Ngx-1) gHx = ((scalar_t)3*CV_H3(Ngx-1,j,k) - (scalar_t)4*CV_H3(Ngx-2,j,k) + CV_H3(Ngx-3,j,k)) * (scalar_t)0.5 * inv_h;
        else gHx = (CV_H3(i+1,j,k) - CV_H3(i-1,j,k)) * (scalar_t)0.5 * inv_h;
    } else if (Ngx == 2) gHx = (CV_H3(1,j,k) - CV_H3(0,j,k)) * inv_h;
    if (Ngy >= 3) {
        if (j == 0) gHy = ((scalar_t)(-3)*CV_H3(i,0,k) + (scalar_t)4*CV_H3(i,1,k) - CV_H3(i,2,k)) * (scalar_t)0.5 * inv_h;
        else if (j == Ngy-1) gHy = ((scalar_t)3*CV_H3(i,Ngy-1,k) - (scalar_t)4*CV_H3(i,Ngy-2,k) + CV_H3(i,Ngy-3,k)) * (scalar_t)0.5 * inv_h;
        else gHy = (CV_H3(i,j+1,k) - CV_H3(i,j-1,k)) * (scalar_t)0.5 * inv_h;
    } else if (Ngy == 2) gHy = (CV_H3(i,1,k) - CV_H3(i,0,k)) * inv_h;
    if (Ngz >= 3) {
        if (k == 0) gHz = ((scalar_t)(-3)*CV_H3(i,j,0) + (scalar_t)4*CV_H3(i,j,1) - CV_H3(i,j,2)) * (scalar_t)0.5 * inv_h;
        else if (k == Ngz-1) gHz = ((scalar_t)3*CV_H3(i,j,Ngz-1) - (scalar_t)4*CV_H3(i,j,Ngz-2) + CV_H3(i,j,Ngz-3)) * (scalar_t)0.5 * inv_h;
        else gHz = (CV_H3(i,j,k+1) - CV_H3(i,j,k-1)) * (scalar_t)0.5 * inv_h;
    } else if (Ngz == 2) gHz = (CV_H3(i,j,1) - CV_H3(i,j,0)) * inv_h;
#undef CV_H3
}

template <typename scalar_t>
LT_CV_FN void sgrad_3d(const scalar_t* __restrict__ S, const int Ngx, const int Ngy, const int Ngz,
                       const int i, const int j, const int k, const scalar_t inv_h,
                       scalar_t& gsx, scalar_t& gsy, scalar_t& gsz)
{
#define CV_S3(ii, jj, kk) (S[(((int64_t)(ii))*Ngy + (jj))*Ngz + (kk)])
    gsx = 0; gsy = 0; gsz = 0;
    if (Ngx >= 3) {
        if (i == 0) gsx = ((scalar_t)(-3)*CV_S3(0,j,k) + (scalar_t)4*CV_S3(1,j,k) - CV_S3(2,j,k)) * (scalar_t)0.5 * inv_h;
        else if (i == Ngx-1) gsx = ((scalar_t)3*CV_S3(Ngx-1,j,k) - (scalar_t)4*CV_S3(Ngx-2,j,k) + CV_S3(Ngx-3,j,k)) * (scalar_t)0.5 * inv_h;
        else gsx = (CV_S3(i+1,j,k) - CV_S3(i-1,j,k)) * (scalar_t)0.5 * inv_h;
    } else if (Ngx == 2) gsx = (CV_S3(1,j,k) - CV_S3(0,j,k)) * inv_h;
    if (Ngy >= 3) {
        if (j == 0) gsy = ((scalar_t)(-3)*CV_S3(i,0,k) + (scalar_t)4*CV_S3(i,1,k) - CV_S3(i,2,k)) * (scalar_t)0.5 * inv_h;
        else if (j == Ngy-1) gsy = ((scalar_t)3*CV_S3(i,Ngy-1,k) - (scalar_t)4*CV_S3(i,Ngy-2,k) + CV_S3(i,Ngy-3,k)) * (scalar_t)0.5 * inv_h;
        else gsy = (CV_S3(i,j+1,k) - CV_S3(i,j-1,k)) * (scalar_t)0.5 * inv_h;
    } else if (Ngy == 2) gsy = (CV_S3(i,1,k) - CV_S3(i,0,k)) * inv_h;
    if (Ngz >= 3) {
        if (k == 0) gsz = ((scalar_t)(-3)*CV_S3(i,j,0) + (scalar_t)4*CV_S3(i,j,1) - CV_S3(i,j,2)) * (scalar_t)0.5 * inv_h;
        else if (k == Ngz-1) gsz = ((scalar_t)3*CV_S3(i,j,Ngz-1) - (scalar_t)4*CV_S3(i,j,Ngz-2) + CV_S3(i,j,Ngz-3)) * (scalar_t)0.5 * inv_h;
        else gsz = (CV_S3(i,j,k+1) - CV_S3(i,j,k-1)) * (scalar_t)0.5 * inv_h;
    } else if (Ngz == 2) gsz = (CV_S3(i,j,1) - CV_S3(i,j,0)) * inv_h;
#undef CV_S3
}

template <typename scalar_t>
LT_CV_FN void stencil_range_3d(const scalar_t* __restrict__ S,
                               const int Ngx, const int Ngy, const int Ngz,
                               const int i, const int j, const int k,
                               scalar_t& pmin, scalar_t& pmax)
{
    const scalar_t c = S[(((int64_t)i)*Ngy + j)*Ngz + k];
    pmin = c; pmax = c;
    const int N[3] = {Ngx, Ngy, Ngz};
    const int I[3] = {i, j, k};
    for (int ax = 0; ax < 3; ++ax) {
        int idx[2]; int n = 0;
        const int Na = N[ax], ia = I[ax];
        if (Na >= 3) {
            if (ia == 0) { idx[0] = 1; idx[1] = 2; }
            else if (ia == Na-1) { idx[0] = Na-2; idx[1] = Na-3; }
            else { idx[0] = ia-1; idx[1] = ia+1; }
            n = 2;
        } else if (Na == 2) { idx[0] = 0; idx[1] = 1; n = 2; }
        for (int a = 0; a < n; ++a) {
            int q[3] = {i, j, k};
            q[ax] = idx[a];
            const scalar_t s = S[(((int64_t)q[0])*Ngy + q[1])*Ngz + q[2]];
            pmin = s < pmin ? s : pmin; pmax = s > pmax ? s : pmax;
        }
    }
}

// Trilinear sample + analytic gradient, the legacy trilinear_sample_grad_uniform.
template <typename scalar_t>
LT_CV_FN scalar_t trilinear_grad_3d(
    const scalar_t* __restrict__ F, const int Mx, const int My, const int Mz,
    const scalar_t bx0, const scalar_t by0, const scalar_t bz0,
    const scalar_t inv_dx, const scalar_t inv_dy, const scalar_t inv_dz,
    scalar_t xq, scalar_t yq, scalar_t zq, scalar_t& gbx, scalar_t& gby, scalar_t& gbz)
{
    scalar_t tx = (xq - bx0) * inv_dx, ty = (yq - by0) * inv_dy, tz = (zq - bz0) * inv_dz;
    tx = tx < (scalar_t)0 ? (scalar_t)0 : (tx > (scalar_t)(Mx - 1) ? (scalar_t)(Mx - 1) : tx);
    ty = ty < (scalar_t)0 ? (scalar_t)0 : (ty > (scalar_t)(My - 1) ? (scalar_t)(My - 1) : ty);
    tz = tz < (scalar_t)0 ? (scalar_t)0 : (tz > (scalar_t)(Mz - 1) ? (scalar_t)(Mz - 1) : tz);
    int ix = (int)tx; if (ix > Mx - 2) ix = Mx - 2;
    int iy = (int)ty; if (iy > My - 2) iy = My - 2;
    int iz = (int)tz; if (iz > Mz - 2) iz = Mz - 2;
    const scalar_t fx = tx - (scalar_t)ix, fy = ty - (scalar_t)iy, fz = tz - (scalar_t)iz;
    const int s2 = Mz, s1 = My * Mz, base = ix*s1 + iy*s2 + iz;
    const scalar_t c000 = F[base],       c001 = F[base+1];
    const scalar_t c010 = F[base+s2],    c011 = F[base+s2+1];
    const scalar_t c100 = F[base+s1],    c101 = F[base+s1+1];
    const scalar_t c110 = F[base+s1+s2], c111 = F[base+s1+s2+1];
    const scalar_t omfx = (scalar_t)1-fx, omfy = (scalar_t)1-fy, omfz = (scalar_t)1-fz;
    const scalar_t val =
        omfx*(omfy*(omfz*c000+fz*c001)+fy*(omfz*c010+fz*c011)) +
        fx  *(omfy*(omfz*c100+fz*c101)+fy*(omfz*c110+fz*c111));
    const scalar_t dfx = omfy*(omfz*(c100-c000)+fz*(c101-c001)) + fy*(omfz*(c110-c010)+fz*(c111-c011));
    const scalar_t dfy = omfx*(omfz*(c010-c000)+fz*(c011-c001)) + fx*(omfz*(c110-c100)+fz*(c111-c101));
    const scalar_t dfz = omfx*(omfy*(c001-c000)+fy*(c011-c010)) + fx*(omfy*(c101-c100)+fy*(c111-c110));
    gbx = dfx * inv_dx; gby = dfy * inv_dy; gbz = dfz * inv_dz;
    return val;
}

template <typename scalar_t>
LT_CV_FN scalar_t body_phi_3d(const Args3d<scalar_t>& A, const int c,
                              const scalar_t xc, const scalar_t yc, const scalar_t zc)
{
    const scalar_t* Fc = A.F_flat + A.F_offsets[c];
    const int Mxc = (int)A.body_shapes[c*3+0], Myc = (int)A.body_shapes[c*3+1], Mzc = (int)A.body_shapes[c*3+2];
    const scalar_t* Mc = A.body_meta + c*10;
    const scalar_t* Kc = A.kin + c*21;
    const scalar_t dxc = xc - Kc[9], dyc = yc - Kc[10], dzc = zc - Kc[11];
    const scalar_t bxc = Kc[0]*dxc + Kc[1]*dyc + Kc[2]*dzc;
    const scalar_t byc = Kc[3]*dxc + Kc[4]*dyc + Kc[5]*dzc;
    const scalar_t bzc = Kc[6]*dxc + Kc[7]*dyc + Kc[8]*dzc;
    return sdf_sample_dispatch(A.interp_method, Fc, Mxc, Myc, Mzc,
                               Mc[0], Mc[1], Mc[2], Mc[6], Mc[7], Mc[8], bxc, byc, bzc);
}

template <typename scalar_t>
LT_CV_FN scalar_t weight_3d(const Args3d<scalar_t>& A, const int b,
                            const int i, const int j, const int k,
                            const scalar_t xc, const scalar_t yc, const scalar_t zc,
                            const scalar_t s_bself)
{
    const int B = A.B;
    if (A.blend_eps > (scalar_t)0) {
        const scalar_t inv_blend = (scalar_t)1 / A.blend_eps;
        scalar_t Z = 0;
        for (int c = 0; c < B; ++c) {
            const int i0 = (int)A.aabb_lo[c*3+0], j0 = (int)A.aabb_lo[c*3+1], k0 = (int)A.aabb_lo[c*3+2];
            const int Ci = (int)A.aabb_dim[c*3+0], Cj = (int)A.aabb_dim[c*3+1], Ck = (int)A.aabb_dim[c*3+2];
            if (i < i0 || i >= i0+Ci || j < j0 || j >= j0+Cj || k < k0 || k >= k0+Ck) continue;
            const scalar_t s_c = (c == b) ? s_bself : body_phi_3d(A, c, xc, yc, zc);
            Z += (scalar_t)1 / ((scalar_t)1 + LT_CV_EXP(s_c * inv_blend));
        }
        return Z > (scalar_t)0
            ? ((scalar_t)1 / ((scalar_t)1 + LT_CV_EXP(s_bself * inv_blend))) / Z
            : (scalar_t)0;
    }
    if (A.owner_cc != nullptr)
        return (A.owner_cc[(((int64_t)i)*A.Ngy + j)*A.Ngz + k] == b) ? (scalar_t)1 : (scalar_t)0;
    scalar_t smin = (scalar_t)1e30; int bmin = -1;
    for (int c = 0; c < B; ++c) {
        const int i0 = (int)A.aabb_lo[c*3+0], j0 = (int)A.aabb_lo[c*3+1], k0 = (int)A.aabb_lo[c*3+2];
        const int Ci = (int)A.aabb_dim[c*3+0], Cj = (int)A.aabb_dim[c*3+1], Ck = (int)A.aabb_dim[c*3+2];
        if (i < i0 || i >= i0+Ci || j < j0 || j >= j0+Cj || k < k0 || k >= k0+Ck) continue;
        const scalar_t s_c = (c == b) ? s_bself : body_phi_3d(A, c, xc, yc, zc);
        if (s_c < smin) { smin = s_c; bmin = c; }
    }
    return (bmin == b) ? (scalar_t)1 : (scalar_t)0;
}

// edge_order=2 derivative along one axis of a cell-centred quantity given
// its five samples (index ia along an axis of extent Na), legacy stencils.
template <typename scalar_t>
LT_CV_FN scalar_t dcc(const scalar_t am2, const scalar_t am1, const scalar_t a0,
                      const scalar_t ap1, const scalar_t ap2,
                      const int ia, const int Na, const scalar_t inv_h)
{
    if (Na >= 3) {
        if (ia == 0) return ((scalar_t)(-3)*a0 + (scalar_t)4*ap1 - ap2) * (scalar_t)0.5 * inv_h;
        if (ia == Na-1) return ((scalar_t)3*a0 - (scalar_t)4*am1 + am2) * (scalar_t)0.5 * inv_h;
    }
    return (ap1 - am1) * (scalar_t)0.5 * inv_h;
}

template <typename scalar_t>
LT_CV_FN void stress_3d(const Args3d<scalar_t>& A, const int i, const int j, const int k,
                        const int64_t g, scalar_t& sxx, scalar_t& syy, scalar_t& szz,
                        scalar_t& sxy, scalar_t& sxz, scalar_t& syz)
{
    const int Ngx = A.Ngx, Ngy = A.Ngy, Ngz = A.Ngz;
    const scalar_t* up = A.u; const scalar_t* vp = A.v; const scalar_t* wp = A.w;
    const scalar_t inv_h = A.inv_h;
    const scalar_t nrv = (A.nu_rho_size == 1) ? A.nu_rho[0] : A.nu_rho[g];
    const int im1 = (i > 0) ? i-1 : 0, ip1 = (i+1 < Ngx) ? i+1 : i;
    const int im2 = (i > 1) ? i-2 : 0, ip2 = (i+2 < Ngx) ? i+2 : (Ngx-1);
    const int jm1 = (j > 0) ? j-1 : 0, jp1 = (j+1 < Ngy) ? j+1 : j;
    const int jm2 = (j > 1) ? j-2 : 0, jp2 = (j+2 < Ngy) ? j+2 : (Ngy-1);
    const int km1 = (k > 0) ? k-1 : 0, kp1 = (k+1 < Ngz) ? k+1 : k;
    const int km2 = (k > 1) ? k-2 : 0, kp2 = (k+2 < Ngz) ? k+2 : (Ngz-1);
#define CV_I(ii, jj, kk) ((((int64_t)(ii))*Ngy + (jj))*Ngz + (kk))
    const scalar_t dudx = (i + 1 < Ngx) ? (up[CV_I(ip1,j,k)] - up[CV_I(i,j,k)]) * inv_h
                                        : (up[CV_I(i,j,k)] - up[CV_I(im1,j,k)]) * inv_h;
    const scalar_t dvdy = (j + 1 < Ngy) ? (vp[CV_I(i,jp1,k)] - vp[CV_I(i,j,k)]) * inv_h
                                        : (vp[CV_I(i,j,k)] - vp[CV_I(i,jm1,k)]) * inv_h;
    const scalar_t dwdz = (k + 1 < Ngz) ? (wp[CV_I(i,j,kp1)] - wp[CV_I(i,j,k)]) * inv_h
                                        : (wp[CV_I(i,j,k)] - wp[CV_I(i,j,km1)]) * inv_h;
#define CV_UCC(jj, kk) ((scalar_t)0.5 * (up[CV_I(i,jj,kk)] + up[CV_I(ip1,jj,kk)]))
#define CV_VCC(ii, kk) ((scalar_t)0.5 * (vp[CV_I(ii,j,kk)] + vp[CV_I(ii,jp1,kk)]))
#define CV_WCC(ii, jj) ((scalar_t)0.5 * (wp[CV_I(ii,jj,k)] + wp[CV_I(ii,jj,kp1)]))
    const scalar_t dudy = dcc(CV_UCC(jm2,k), CV_UCC(jm1,k), CV_UCC(j,k), CV_UCC(jp1,k), CV_UCC(jp2,k), j, Ngy, inv_h);
    const scalar_t dudz = dcc(CV_UCC(j,km2), CV_UCC(j,km1), CV_UCC(j,k), CV_UCC(j,kp1), CV_UCC(j,kp2), k, Ngz, inv_h);
    const scalar_t dvdx = dcc(CV_VCC(im2,k), CV_VCC(im1,k), CV_VCC(i,k), CV_VCC(ip1,k), CV_VCC(ip2,k), i, Ngx, inv_h);
    const scalar_t dvdz = dcc(CV_VCC(i,km2), CV_VCC(i,km1), CV_VCC(i,k), CV_VCC(i,kp1), CV_VCC(i,kp2), k, Ngz, inv_h);
    const scalar_t dwdx = dcc(CV_WCC(im2,j), CV_WCC(im1,j), CV_WCC(i,j), CV_WCC(ip1,j), CV_WCC(ip2,j), i, Ngx, inv_h);
    const scalar_t dwdy = dcc(CV_WCC(i,jm2), CV_WCC(i,jm1), CV_WCC(i,j), CV_WCC(i,jp1), CV_WCC(i,jp2), j, Ngy, inv_h);
#undef CV_UCC
#undef CV_VCC
#undef CV_WCC
#undef CV_I
    sxx = nrv * (scalar_t)2 * dudx;
    syy = nrv * (scalar_t)2 * dvdy;
    szz = nrv * (scalar_t)2 * dwdz;
    sxy = nrv * (dudy + dvdx);
    sxz = nrv * (dudz + dwdx);
    syz = nrv * (dvdz + dwdy);
}

// One (body b, cell (i, j, k)) of the 3-D control-volume readout; adds to
// acc[0..17] (unscaled: no h^3).
template <typename scalar_t, bool BODY_NORMAL>
LT_CV_FN bool cell_3d(const Args3d<scalar_t>& A, const int b,
                      const int i, const int j, const int k, double* acc)
{
    const int Ngx = A.Ngx, Ngy = A.Ngy, Ngz = A.Ngz;
    const int64_t g = (((int64_t)i)*Ngy + j)*Ngz + k;
    const bool soft = A.blend_eps > (scalar_t)0;
    if (A.owner_cc != nullptr && !soft && A.owner_cc[g] != b) return false;

    const scalar_t* S = A.sdf_cc;
    const scalar_t phi_c = S[g];
    scalar_t pmin, pmax;
    stencil_range_3d(S, Ngx, Ngy, Ngz, i, j, k, pmin, pmax);
    if (pmin >= A.off_cv + A.eps) return false;
    if (pmax <= A.cut_lo) return false;

    scalar_t gpx = 0, gpy = 0, gpz = 0, gdx = 0, gdy = 0, gdz = 0, meas_p = 0, meas_d = 0;
    if (!BODY_NORMAL) {
        hgrad_3d(S, Ngx, Ngy, Ngz, i, j, k, A.off_pres, A.inv_eps, A.inv_h, gpx, gpy, gpz);
        hgrad_3d(S, Ngx, Ngy, Ngz, i, j, k, A.off_cv, A.inv_eps, A.inv_h, gdx, gdy, gdz);
    } else {
        scalar_t gux, guy, guz;
        sgrad_3d(S, Ngx, Ngy, Ngz, i, j, k, A.inv_h, gux, guy, guz);
        const scalar_t gmag = LT_CV_SQRT(gux*gux + guy*guy + guz*guz);
        meas_p = delta_of(phi_c - A.off_pres, A.inv_eps) * gmag;
        meas_d = delta_of(phi_c - A.off_cv, A.inv_eps) * gmag;
    }
    const bool interior = (i >= 1) && (i <= Ngx - 2) && (j >= 1) && (j <= Ngy - 2)
                          && (k >= 1) && (k <= Ngz - 2);
    const scalar_t Hp = heav(phi_c - A.off_pres, A.inv_eps);
    const scalar_t Hd = heav(phi_c - A.off_cv, A.inv_eps);
    const scalar_t ring_p = Hp - Hd;
    const scalar_t ring_m = (scalar_t)1 - Hd;
    const bool has_pw = BODY_NORMAL ? (meas_p != (scalar_t)0)
        : (gpx != (scalar_t)0 || gpy != (scalar_t)0 || gpz != (scalar_t)0);
    const bool has_d = interior && (BODY_NORMAL ? (meas_d != (scalar_t)0)
        : (gdx != (scalar_t)0 || gdy != (scalar_t)0 || gdz != (scalar_t)0));
    const bool has_ring = interior && (ring_p != (scalar_t)0);
    const bool has_m = interior && (phi_c > A.cut_m) && (ring_m != (scalar_t)0);
    if (!(has_pw || has_d || has_ring || has_m)) return false;

    const scalar_t xc = A.gx[i], yc = A.gy[j], zc = A.gz[k];
    const scalar_t* Fb = A.F_flat + A.F_offsets[b];
    const int Mxb = (int)A.body_shapes[b*3+0], Myb = (int)A.body_shapes[b*3+1], Mzb = (int)A.body_shapes[b*3+2];
    const scalar_t* Mb = A.body_meta + b*10;
    const scalar_t* Kb = A.kin + b*21;
    const scalar_t dxw = xc - Kb[9], dyw = yc - Kb[10], dzw = zc - Kb[11];
    const scalar_t bxq = Kb[0]*dxw + Kb[1]*dyw + Kb[2]*dzw;
    const scalar_t byq = Kb[3]*dxw + Kb[4]*dyw + Kb[5]*dzw;
    const scalar_t bzq = Kb[6]*dxw + Kb[7]*dyw + Kb[8]*dzw;
    const bool need_self = soft || (A.owner_cc == nullptr);
    scalar_t s_bself = 0;
    if (!BODY_NORMAL) {
        if (need_self)
            s_bself = sdf_sample_dispatch(A.interp_method, Fb, Mxb, Myb, Mzb,
                                          Mb[0], Mb[1], Mb[2], Mb[6], Mb[7], Mb[8], bxq, byq, bzq);
    } else {
        scalar_t gbx, gby, gbz;
        s_bself = trilinear_grad_3d(Fb, Mxb, Myb, Mzb, Mb[0], Mb[1], Mb[2], Mb[6], Mb[7], Mb[8],
                                    bxq, byq, bzq, gbx, gby, gbz);
        scalar_t nbx = gbx*Kb[0] + gby*Kb[3] + gbz*Kb[6];
        scalar_t nby = gbx*Kb[1] + gby*Kb[4] + gbz*Kb[7];
        scalar_t nbz = gbx*Kb[2] + gby*Kb[5] + gbz*Kb[8];
        const scalar_t nlen = LT_CV_SQRT(nbx*nbx + nby*nby + nbz*nbz);
        const scalar_t inv_nlen = nlen > (scalar_t)0 ? ((scalar_t)1 / nlen) : (scalar_t)0;
        nbx *= inv_nlen; nby *= inv_nlen; nbz *= inv_nlen;
        gpx = meas_p*nbx; gpy = meas_p*nby; gpz = meas_p*nbz;
        gdx = meas_d*nbx; gdy = meas_d*nby; gdz = meas_d*nbz;
    }
    const scalar_t wb = weight_3d(A, b, i, j, k, xc, yc, zc, s_bself);
    if (wb == (scalar_t)0) return false;

    const scalar_t ax = xc - Kb[12], ay = yc - Kb[13], az = zc - Kb[14];
    if (has_pw) {
        const scalar_t p_c = A.p[g];
        const scalar_t fp_x = -p_c*gpx, fp_y = -p_c*gpy, fp_z = -p_c*gpz;
        const scalar_t fpx = wb*fp_x, fpy = wb*fp_y, fpz = wb*fp_z;
        acc[0] += (double)fpx; acc[1] += (double)fpy; acc[2] += (double)fpz;
        acc[3] += (double)ay*(double)fpz - (double)az*(double)fpy;
        acc[4] += (double)az*(double)fpx - (double)ax*(double)fpz;
        acc[5] += (double)ax*(double)fpy - (double)ay*(double)fpx;
    }
    if (!(has_d || has_ring || has_m)) return true;

    const scalar_t avx = Kb[18], avy = Kb[19], avz = Kb[20];
    const scalar_t rx = xc - Kb[12], ry = yc - Kb[13], rz = zc - Kb[14];
    const scalar_t Vbx = Kb[15] + avy*rz - avz*ry;
    const scalar_t Vby = Kb[16] + avz*rx - avx*rz;
    const scalar_t Vbz = Kb[17] + avx*ry - avy*rx;
    const scalar_t rho_c = (A.rho_size == 1) ? A.rho[0] : A.rho[g];
    const int64_t sx = (int64_t)Ngy * Ngz, sy = Ngz;
    const scalar_t ub = (scalar_t)0.5*(A.u[g] + A.u[g + sx]);
    const scalar_t vb = (scalar_t)0.5*(A.v[g] + A.v[g + sy]);
    const scalar_t wbv = (scalar_t)0.5*(A.w[g] + A.w[g + 1]);
    // Variable density: the projection's face densities (see the header).
    const bool vd = (A.rho_face != nullptr) && (has_d || has_m);
    scalar_t rgx = 0, rgy = 0, rgz = 0, mux = 0, muy = 0, muz = 0;
    if (vd) {
        const int64_t NG = (int64_t)Ngx * Ngy * Ngz;
        const scalar_t* RX = A.rho_face;
        const scalar_t* RY = A.rho_face + NG;
        const scalar_t* RZ = A.rho_face + 2*NG;
        rgx = (scalar_t)0.5*(RX[g] + RX[g + sx]);
        rgy = (scalar_t)0.5*(RY[g] + RY[g + sy]);
        rgz = (scalar_t)0.5*(RZ[g] + RZ[g + 1]);
        mux = (scalar_t)0.5*(RX[g]*A.u[g] + RX[g + sx]*A.u[g + sx]);
        muy = (scalar_t)0.5*(RY[g]*A.v[g] + RY[g + sy]*A.v[g + sy]);
        muz = (scalar_t)0.5*(RZ[g]*A.w[g] + RZ[g + 1]*A.w[g + 1]);
    }
    scalar_t fqx = 0, fqy = 0, fqz = 0, mx = 0, my = 0, mz = 0;
    if (has_d) {
        scalar_t sxx, syy, szz, sxy, sxz, syz;
        stress_3d(A, i, j, k, g, sxx, syy, szz, sxy, sxz, syz);
        fqx += sxx*gdx + sxy*gdy + sxz*gdz;
        fqy += sxy*gdx + syy*gdy + syz*gdz;
        fqz += sxz*gdx + syz*gdy + szz*gdz;
        const scalar_t un = (ub - Vbx)*gdx + (vb - Vby)*gdy + (wbv - Vbz)*gdz;
        if (vd) {
            fqx -= mux*un;
            fqy -= muy*un;
            fqz -= muz*un;
        } else {
            fqx -= rho_c*ub*un;
            fqy -= rho_c*vb*un;
            fqz -= rho_c*wbv*un;
        }
    }
    if (has_ring) {
        const scalar_t half_ih = (scalar_t)0.5 * A.inv_h;
        const scalar_t dpx = (A.p[g + sx] - A.p[g - sx]) * half_ih;
        const scalar_t dpy = (A.p[g + sy] - A.p[g - sy]) * half_ih;
        const scalar_t dpz = (A.p[g + 1] - A.p[g - 1]) * half_ih;
        fqx -= ring_p*dpx;
        fqy -= ring_p*dpy;
        fqz -= ring_p*dpz;
    }
    if (has_m) {
        const scalar_t mu0 = mu0_of(phi_c, A.inv_eps);
        const scalar_t solid = (scalar_t)1 - mu0;
        if (vd) {
            mx = (mux - rgx*solid*Vbx)*ring_m;
            my = (muy - rgy*solid*Vby)*ring_m;
            mz = (muz - rgz*solid*Vbz)*ring_m;
            fqx += rgx*mu0*ring_m*A.grav_x;
            fqy += rgy*mu0*ring_m*A.grav_y;
            fqz += rgz*mu0*ring_m*A.grav_z;
        } else {
            mx = rho_c*(ub - solid*Vbx)*ring_m;
            my = rho_c*(vb - solid*Vby)*ring_m;
            mz = rho_c*(wbv - solid*Vbz)*ring_m;
            const scalar_t wg = rho_c*mu0*ring_m;
            fqx += wg*A.grav_x;
            fqy += wg*A.grav_y;
            fqz += wg*A.grav_z;
        }
    }
    const double qx = (double)(wb*fqx), qy = (double)(wb*fqy), qz = (double)(wb*fqz);
    const double px = (double)(wb*mx), py = (double)(wb*my), pz = (double)(wb*mz);
    const double dax = (double)ax, day = (double)ay, daz = (double)az;
    acc[6] += qx; acc[7] += qy; acc[8] += qz;
    acc[9]  += day*qz - daz*qy;
    acc[10] += daz*qx - dax*qz;
    acc[11] += dax*qy - day*qx;
    acc[12] += px; acc[13] += py; acc[14] += pz;
    acc[15] += day*pz - daz*py;
    acc[16] += daz*px - dax*pz;
    acc[17] += dax*py - day*px;
    return true;
}

}  // namespace cvf
}  // namespace lilytorch_kernels
