"""Force-and-torque computation for immersed bodies.

Extracted from ``solver.py`` (item #8 of the HIGH PRIORITY backlog).

The eulerian readout (``forces_method2`` / ``forces_method2_3d``) is
native-only: it runs the streaming-SDF force op and returns.  Standalone
python bodies are no longer supported (use the FARMS/BDIMhandler path).
The lagrangian readout keeps its module-level helpers (``_viscous_stress_tensor``,
``_marker_aabb_slab``) so they can be wrapped by :func:`torch.compile`.

The ``forces_method*`` functions take ``self`` (a ``FluidSolver``) as their
first argument and are bound to ``FluidSolver`` as methods at the bottom
of ``solver.py`` -- they are NOT directly callable from this module's
public API.  This keeps the public API of :class:`FluidSolver` unchanged
while moving ~1500 LoC of force code out of ``solver.py``.
"""
from __future__ import annotations

import math

import torch

# The Lagrangian surface-integral force readout is a native CUDA / C++ op
# (``native.lagrangian_forces_{2,3}d``) with an ``at::parallel_for`` CPU twin.
from lilytorch.src.native import (
    lagrangian_forces_2d as _lagrangian_forces_2d_kernel,
    lagrangian_forces_3d as _lagrangian_forces_3d_kernel,
    streaming_sdf_forces_cv_2d,
    streaming_sdf_forces_cv_3d,
    streaming_sdf_forces_post_2d,
    streaming_sdf_forces_post_3d,
)


def _cv_margin(self, comp):
    """Distance beyond the body surface the readout reads ``phi`` up to.

    The legacy readout stops at ``eps + 4h``.  The control-volume readout
    also needs its contour band, ``phi`` up to ``d + eps`` (plus one cell for
    the gradient stencil), to be inside the body's SDF template and the force
    AABB: beyond the template the sampled SDF is clamped, and a contour that
    crosses the clamp would not close.
    """
    h = float(self.h)
    base = float(comp.eps) + 4.0 * h
    if getattr(self, 'force_readout', 'surface') != 'control_volume':
        return base
    return max(base, float(self.force_cv_offset) + float(comp.eps) + 2.0 * h)


# ======================================================================
# Streaming metadata for solver-driven (handler-less) analytical bodies
# ======================================================================
#
# The eulerian force kernels read their per-body descriptors from
# ``comp._kernel_static_{2,3}d`` / ``comp._kernel_step``, which the BDIM handler
# packs every step from the FARMS pose buffers.  A ``composite_analytical`` body
# driven straight from the solver (the two-phase validation scripts, the force
# oracles) never goes through the handler, so those attributes were absent and
# the force functions used to ``return`` silently -- leaving every load at
# exactly zero with no warning.  That is what broke
# ``validation/two_phase_2d/run_floating_cylinder.py`` (F_y = 0, 100 % error),
# which is the case the "floating cylinder 0.91x Archimedes" claim rests on.
#
# Analytical bodies can supply everything the kernels need: the SDF is a
# callable, ``local_aabb`` bounds it, and ``BodyAnalytical.update`` now caches
# the pose (``_pose_rot`` / ``_pose_transl``) and velocities.  So build the same
# packed layout here instead of bailing out.  The handler path is untouched: if
# it has already populated the attributes, these helpers never run.


def _analytical_stream_static(self, comp, D):
    """Pack the static per-body descriptors (``F_flat`` / ``F_offsets`` /
    ``body_shapes`` / ``body_meta``) for analytical bodies.

    Mirrors ``BDIMhandler._stream_static_pack``; the per-body local SDF template
    is sampled from the callable on a grid derived from ``local_aabb``, exactly
    as ``BDIMhandler._build_stream_meta`` does for its analytical branch.
    """
    attr = '_kernel_static_3d' if D == 3 else '_kernel_static_2d'
    cached = getattr(comp, attr, None)
    if cached is not None:
        return cached
    h = float(self.h)
    anames = ('x', 'y', 'z')[:D]
    for body in comp.bodies:
        if getattr(body, '_stream_meta', None) is not None:
            continue
        sdf_callable = getattr(body, 'sdf', None)
        local_aabb = getattr(body, 'local_aabb', None)
        if sdf_callable is None or local_aabb is None:
            return None
        # Pad the template box by the full BDIM band before sampling.
        # ``BodyAnalytical.local_aabb`` is fitted TIGHT to the surface contour
        # (body.py builds it from cnt min/max with no margin), but the kernel
        # queries the template at every cell of the force AABB, which reaches
        # eps + 4h beyond the surface.  Unpadded, those queries clamp to the
        # box edge and read a body-local SDF that is far too small, so the
        # partition of unity drops the cell and its share of the force is
        # simply lost.  The handler's mesh branch pads for the same reason
        # (``local_aabb_lo = cnt.min - (eps + 4h)``).  The control-volume
        # readout reads further out, to its contour band (``_cv_margin``).
        pad = _cv_margin(self, comp)
        lo = local_aabb[0].cpu() - pad
        hi = local_aabb[1].cpu() + pad
        # h/2 sampling, matching the handler's analytical branch.
        sizes = [max(2, int(round(float(hi[i] - lo[i]) / (0.5 * h))) + 1)
                 for i in range(D)]
        axes = tuple(
            torch.linspace(float(lo[i]), float(hi[i]), sizes[i],
                           dtype=self.dtype, device=self.device)
            for i in range(D)
        )
        with torch.no_grad():
            F = sdf_callable(*torch.meshgrid(*axes, indexing='ij')).contiguous()
        inv = [1.0 / float(a[1] - a[0]) if a.numel() > 1 else 1.0 for a in axes]
        meta = {'F': F}
        for i, a in enumerate(anames):
            meta[f'b{a}0'] = float(axes[i][0])
            meta[f'b{a}_last'] = float(axes[i][-1])
            meta[f'inv_d{a}'] = inv[i]
        meta['inv_vol'] = float(np_prod(inv))
        body._stream_meta = meta

    F_chunks, F_off, shapes, meta_rows = [], [0], [], []
    for body in comp.bodies:
        m = body._stream_meta
        F_chunks.append(m['F'].flatten())
        F_off.append(F_off[-1] + m['F'].numel())
        shapes.append([int(s) for s in m['F'].shape])
        meta_rows.append(
            [m[f'b{a}0'] for a in anames]
            + [m[f'b{a}_last'] for a in anames]
            + [m[f'inv_d{a}'] for a in anames]
            + [m['inv_vol']]
        )
    F_flat = torch.cat(F_chunks).contiguous()
    for b, body in enumerate(comp.bodies):
        body._stream_meta['F'] = F_flat[F_off[b]:F_off[b + 1]].view(*shapes[b])
    sm = {
        'F_flat': F_flat,
        'F_offsets': torch.tensor(F_off, dtype=torch.int64, device=self.device),
        'body_shapes': torch.tensor(shapes, dtype=torch.int64, device=self.device),
        'body_meta': torch.tensor(meta_rows, dtype=self.dtype, device=self.device),
    }
    setattr(comp, attr, sm)
    return sm


def np_prod(vals):
    out = 1.0
    for v in vals:
        out *= v
    return out


def _analytical_aabb_static(self, comp, D):
    """Pose-independent part of the analytical force AABB, built once (host).

    Each body's box is a cube of half-width ``reach`` = (largest distance from
    the body origin to a corner of ``local_aabb``) + the BDIM band, so it holds
    the body at ANY rotation and only its corner moves with the pose.  Fixed
    extents keep the per-step pack on the device (no host sync) and the launch
    size ``max_vol`` constant.
    """
    cached = getattr(comp, '_analytical_aabb_static', None)
    if cached is not None and cached['D'] == D:
        return cached
    anames = ('x', 'y', 'z')[:D]
    g_1d = tuple(getattr(comp, f'g{a}_1d', None) for a in anames)
    if any(g is None for g in g_1d):
        g_1d = tuple(getattr(comp, a) for a in anames)
    h = float(self.h)
    band = _cv_margin(self, comp)
    reach, dims = [], []
    for body in comp.bodies:
        la = getattr(body, 'local_aabb', None)
        lo_l = la[0].to(torch.float64).cpu()
        hi_l = la[1].to(torch.float64).cpu()
        corners = torch.cartesian_prod(
            *[torch.stack([lo_l[i], hi_l[i]]) for i in range(D)]).reshape(-1, D)
        r = float(corners.norm(dim=1).max()) + band
        reach.append(r)
        dims.append([int(math.ceil(2.0 * r / h)) + 3] * D)
    opt = dict(device=self.device)
    st = {
        'D': D,
        'g_1d': g_1d,
        'gs': torch.tensor([int(g.numel()) for g in g_1d], dtype=torch.int64, **opt),
        'g0': torch.tensor([float(g[0]) for g in g_1d], dtype=self.dtype, **opt),
        'reach': torch.tensor(reach, dtype=self.dtype, **opt)[:, None],
        'dims': torch.tensor(dims, dtype=torch.int64, **opt),
        'max_vol': max(int(np_prod(d)) for d in dims) if dims else 0,
    }
    comp._analytical_aabb_static = st
    return st


def _analytical_stream_step(self, comp, D):
    """Pack the per-step ``kin`` / AABB tensors for analytical bodies.

    Called every step (see ``_require_stream_meta``), so it stays on the
    device: no ``float()`` / ``.cpu()`` of a CUDA tensor, which would be a host
    sync per call.

    ``kin`` row layout is fixed by the kernels and must match
    ``BDIMhandler._update_streaming_multi`` exactly::

        [R^T (D*D) | body_pos (D) | com_pos (D) | lin_vel (D) | ang (3|1)]
    """
    st = _analytical_aabb_static(self, comp, D)
    dt_, dev = self.dtype, self.device
    ang_w = 3 if D == 3 else 1
    zeros = lambda n: torch.zeros(n, dtype=dt_, device=dev)
    rows, pos_all = [], []
    for body in comp.bodies:
        rot = getattr(body, '_pose_rot', None)
        transl = getattr(body, '_pose_transl', None)
        if rot is None or transl is None:
            return None
        R = rot.to(dtype=dt_, device=dev)
        pos = transl.reshape(-1)[:D].to(dtype=dt_, device=dev)
        com = getattr(body, 'com_pos', None)
        com = (com.reshape(-1)[:D].to(dtype=dt_, device=dev)
               if com is not None and com.numel() >= D else pos)
        lv = getattr(body, '_pose_lin_vel', None)
        lin = zeros(D)
        if lv is not None:
            n = min(D, len(lv))
            lin = torch.cat([torch.stack([torch.as_tensor(c, dtype=dt_, device=dev).reshape(())
                                          for c in lv[:n]]), zeros(D - n)])
        av = getattr(body, '_pose_ang_vel', None)
        if av is None:
            ang = zeros(ang_w)
        elif ang_w == 1:
            ang = torch.as_tensor(av, dtype=dt_, device=dev).reshape(1)
        else:   # 3-D: (wx, wy, wz), the rates BodyAnalytical.update imposes
            ang = torch.stack([torch.as_tensor(c, dtype=dt_, device=dev).reshape(())
                               for c in av])
        rows.append(torch.cat([R.T.reshape(-1), pos, com, lin, ang]))
        pos_all.append(pos)
    kin = torch.stack(rows)
    P = torch.stack(pos_all)                                   # (B, D)
    lo_raw = torch.floor((P - st['reach'] - st['g0']) / float(self.h)).to(torch.int64)
    hi = torch.minimum(lo_raw + st['dims'], st['gs'])
    lo = torch.minimum(lo_raw.clamp(min=0), st['gs'])
    kstep = {
        'kin': kin,
        'aabb_lo': lo,
        'aabb_dim': (hi - lo).clamp(min=0),
        'max_vol': st['max_vol'],
        # built from this step's pose: _require_stream_meta rebuilds it each call
        'analytical': True,
    }
    for i, a in enumerate(('x', 'y', 'z')[:D]):
        kstep[f'g{a}'] = st['g_1d'][i]
    comp._kernel_step = kstep
    return kstep


def _require_stream_meta(self, comp, D):
    """Return ``(static, step)`` for the eulerian force kernels, building them
    for handler-less analytical bodies. Raises rather than silently returning
    zero loads (the lagrangian path raises on its own missing contract too)."""
    attr = '_kernel_static_3d' if D == 3 else '_kernel_static_2d'
    step = getattr(comp, '_kernel_step', None)
    static = getattr(comp, attr, None)
    # A step packed by the BDIM handler is current: the handler repacks it every
    # step.  A step packed here (``analytical``) is NOT: it holds the pose, the
    # torque centre and the force AABB of the step it was built on, so reusing
    # it freezes the readout at the body's first position (a moving body then
    # leaves the AABB and loses part of its band; torque is taken about the old
    # centre).  Rebuild it every call.  The static descriptors (the body-local
    # SDF template) are pose-independent and stay cached.
    if step is not None and static is not None and not step.get('analytical', False):
        return static, step
    static = _analytical_stream_static(self, comp, D)
    step = _analytical_stream_step(self, comp, D) if static is not None else None
    if static is None or step is None:
        raise RuntimeError(
            f"force_method='eulerian' needs per-body streaming metadata "
            f"({attr} / _kernel_step). The BDIM handler supplies it for mesh "
            "bodies; analytical bodies need a callable `sdf` and `local_aabb`, "
            "and must have been update()d at least once so the pose is cached. "
            f"Body types present: "
            f"{[type(b).__name__ for b in comp.bodies]}. "
            "Use force_method='lagrangian' if the body cannot provide these."
        )
    return static, step


# ======================================================================
# Control-volume readout helpers
# ======================================================================
#
# ``force_readout: "control_volume"`` (the default) closes a momentum balance
# on the region inside the contour phi = d that moves with the body (see
# csrc/common/cv_forces.h for the formulation and the per-cell terms).  The
# kernel returns the wall pressure, the contour terms and the fluid momentum P
# (with its moment L) inside the contour; the time derivative is taken here,
# from the value of the previous step:
#
#     F = F_pw + F_q - dP/dt
#     M = M_pw + M_q - dL/dt - V_c x P          (about the moving body centre)
#
# The pressure record keeps the wall pressure F_pw (bit for bit the legacy
# pressure record); the friction record carries the rest, F - F_pw, which is
# the wall friction the legacy readout under-reads.


def _cv_check_reach(self, comp, sm, D):
    """Warn (once per composite) when a body's SDF template stops short of the
    contour band.

    Beyond its template the kernels clamp a body's SDF to the template's edge
    value.  The contour is the band ``phi`` in ``(d - eps, d + eps)``; where the
    edge value is below ``d + eps`` the clamped band runs on to the edge of the
    force AABB, the contour does not close and the load is wrong.  Mesh tables
    built before ``BodyMesh`` extended them to ``3*eps + h`` (``BodyMesh.reach``;
    reloaded with ``compute_interp=False``), or a ``force_cv_offset_cells``
    beyond the default, can hit this.  One host sync, on the first call only.
    """
    need = float(self.force_cv_offset) + float(comp.eps)
    key = (D, need)
    if getattr(comp, '_cv_reach_checked', None) == key:
        return
    comp._cv_reach_checked = key
    tol = 1e-2 * float(self.h)
    shapes = sm['body_shapes'].tolist()
    offs = sm['F_offsets'].tolist()
    short = []
    for b, shape in enumerate(shapes):
        F = sm['F_flat'][offs[b]:offs[b + 1]].view(*shape)
        edge = min(float(F.select(a, i).min())
                   for a in range(D) for i in (0, -1))
        if edge < need - tol:
            short.append((b, edge))
    if short:
        import warnings
        h = float(self.h)
        worst = min(e for _, e in short)
        warnings.warn(
            f"force_readout='control_volume': the SDF template of "
            f"{len(short)} of {len(shapes)} bodies (first: body "
            f"{short[0][0]}) stops at phi = {worst / h:.2f} h, short of the "
            f"contour band phi = d + eps = {need / h:.2f} h; their contour "
            "does not close and their loads are wrong.  Rebuild the mesh SDF "
            "tables (BodyMesh now extends them to 3*eps + h), lower "
            "solver.force_cv_offset_cells, or use force_readout='surface'.",
            RuntimeWarning, stacklevel=3)


def _cv_buffer(self, attr, B, ncomp):
    """Persistent zeroed float64 ``(B, ncomp)`` accumulator."""
    out = getattr(self, attr, None)
    if out is None or out.shape != (B, ncomp):
        out = torch.zeros((B, ncomp), dtype=torch.float64, device=self.device)
        setattr(self, attr, out)
    else:
        out.zero_()
    return out


def _cv_rho_field(self):
    """Uniform fluid density for the momentum terms, a 1-element tensor.  A
    variable-density solver passes its face densities as well
    (:func:`_cv_rho_face`); the kernel then reads those instead."""
    buf = getattr(self, '_cv_rho_scalar', None)
    if buf is None:
        buf = torch.empty((1,), device=self.device, dtype=self.dtype)
        # constant for the run: fill once (float(gpu_tensor) is a device sync)
        buf.fill_(self._cached_float('rho', self.rho))
        self._cv_rho_scalar = buf
    return buf


def _cv_rho_face(self):
    """The projection's face densities ``(D, *grid)`` in the velocity layout,
    for the weight, momentum and flux terms of a variable-density solver
    (``TwoPhaseSolver._force_density_face``), or ``None`` (uniform density).

    The face density, not the cell density: under the uniform ``dt*g`` body
    force the discrete pressure balances ``rho_f g`` face by face, and only the
    face density weighs the fluid inside the contour consistently with it
    (``csrc/common/cv_forces.h``, "Density")."""
    fn = getattr(self, '_force_density_face', None)
    rf = fn() if fn is not None else None
    if rf is None:
        return None
    return rf.to(self.dtype).contiguous()


def _cv_gravity(self, D):
    """Gravity for the ring-weight term.  Non-zero only under the legacy
    uniform ``dt*g`` body force (variable density), where the pressure carries
    the hydrostatic head.  The well-balanced split leaves the dynamic pressure
    only, read without gravity, as the legacy readout does."""
    if getattr(self, 'use_gravity', False) and not getattr(self, '_wb_gravity', False):
        return tuple(float(c) for c in self._gravity)
    return (0.0,) * D


def _cv_momentum_rate(self, iteration, m):
    """Backward-difference rate of the momentum group ``m`` (float64 ``(B, k)``).

    The history is keyed by iteration: a repeated call for the same iteration
    (strong coupling restores the fluid state and calls again) differences
    against the same previous step; a later iteration shifts the history; an
    earlier one (a rewind) or the first call has no history and gives 0.
    """
    it = int(iteration)
    st = self.__dict__.get('_cv_state')
    if st is not None and st['m_cur'].shape != m.shape:
        st = None
    if st is None:
        st = {'it_base': None, 'm_base': None}
    elif it > st['it_cur']:
        st['it_base'], st['m_base'] = st['it_cur'], st['m_cur']
    elif it < st['it_cur']:
        st['it_base'], st['m_base'] = None, None
    st['it_cur'], st['m_cur'] = it, m.clone()
    self._cv_state = st
    if st['m_base'] is None:
        return torch.zeros_like(m)
    dt = self._cached_float('dt', self.dt)
    return (m - st['m_base']) / (dt * float(it - st['it_base']))


def reset_force_history(self):
    """Forget the control-volume momentum history (e.g. after loading a new
    state that is not the continuation of the last step)."""
    self._cv_state = None


# ======================================================================
# Methods bound to FluidSolver (take ``self`` as first argument).
# ======================================================================


def forces_method2(self, u, v, p, iteration):
    comp = self.composite_body
    B = len(comp.bodies)

    sm, _stream_step = _require_stream_meta(self, comp, 2)

    if self.use_variable_viscosity:
        nu_rho_field = self._compute_nu_rho_for_forces(u, v)
    else:
        nu_rho_scalar = getattr(self, '_kernel_post_nu_rho_scalar_2d', None)
        if nu_rho_scalar is None:
            nu_rho_scalar = torch.empty(
                (1,), device=self.device, dtype=self.dtype,
            )
            # nu/rho are constant for the run (variable viscosity takes the
            # branch above): fill ONCE — float(gpu_tensor) is a device sync.
            nu_rho_scalar.fill_(self._cached_float('nu', self.nu)
                                * self._cached_float('rho', self.rho))
            self._kernel_post_nu_rho_scalar_2d = nu_rho_scalar
        nu_rho_field = nu_rho_scalar

    # Scalar kernel params must be python floats: passing a 0-d GPU tensor
    # forces a host-side conversion per launch (= a hidden device sync).
    # eps is the single BDIM half-width authority (solver.eps = eps_multiplier * h).
    eps_body = self._cached_float('eps', comp.eps)
    interp_method = int(getattr(self, '_sdf_interp_method', 0))
    # 0 = union ndelta (default), 2 = per-body analytic normal (sm2).
    _fsm = int(getattr(self, 'force_submethod', 0))
    # Both readouts split the union force to links by the body-velocity blend
    # partition, so the ph_tau slot carries that blend width (in metres).
    _ph_tau = (float(getattr(self, '_body_vel_blend_cells', 0.0))
               * self._cached_float('h', self.h))

    # Launch extent for the FORCE sweep.  The streaming path publishes its own
    # ``force_aabb_dim`` / ``force_max_vol``, which are the plain ``aabb_dim`` /
    # ``max_vol`` with any force-opted-out body (a FIXED animat) zeroed out.
    # The analytical path never sets them and falls back to sweeping every body.
    _force_dim = _stream_step.get('force_aabb_dim', _stream_step['aabb_dim'])
    _force_max_vol = _stream_step.get('force_max_vol', _stream_step['max_vol'])

    if getattr(self, 'force_readout', 'surface') == 'control_volume':
        _cv_check_reach(self, comp, sm, 2)
        cv = _cv_buffer(self, '_kernel_cv_out_buf_2d', B, 9)
        streaming_sdf_forces_cv_2d(
            sm['F_flat'], sm['F_offsets'],
            sm['body_shapes'], sm['body_meta'], _stream_step['kin'],
            _stream_step['aabb_lo'], _force_dim,
            _stream_step['gx'], _stream_step['gy'],
            self._cached_float('h', self.h), _force_max_vol,
            comp.sdf_val, interp_method,
            u.contiguous(), v.contiguous(), p.contiguous(),
            nu_rho_field, _cv_rho_field(self),
            eps_body,
            self._cached_float('off_p', self.eul_sample_offset_pressure),
            self._cached_float('off_cv', self.force_cv_offset),
            _cv_gravity(self, 2), self._cached_float('h2', self.h2),
            cv, _fsm, _ph_tau,
            getattr(comp, 'owner_cc', None),
            rho_face=_cv_rho_face(self),
        )
        # P (x, y) and L (z) inside the contour, and their rate.
        rate = _cv_momentum_rate(self, iteration, cv[:, 6:9])
        Vc = _stream_step['kin'][:, 8:10].to(torch.float64)
        f_tot = cv[:, 0:2] + cv[:, 3:5] - rate[:, 0:2]
        m_tot = (cv[:, 2] + cv[:, 5] - rate[:, 2]
                 - (Vc[:, 0] * cv[:, 7] - Vc[:, 1] * cv[:, 6]))
        dt_ = u.dtype
        f_p = cv[:, 0:2].to(dt_)
        f_f = (f_tot - cv[:, 0:2]).to(dt_)
        self.viscous_drag_record[:B, 0:2, iteration] = f_f
        self.pressure_drag_record[:B, 0:2, iteration] = f_p
        self.friction_force_lin_x = self.viscous_drag_record[:B, 0, iteration]
        self.friction_force_lin_y = self.viscous_drag_record[:B, 1, iteration]
        self.friction_force_ang_z = (m_tot - cv[:, 2]).to(dt_)
        self.pressure_force_x = self.pressure_drag_record[:B, 0, iteration]
        self.pressure_force_y = self.pressure_drag_record[:B, 1, iteration]
        self.pressure_force_ang_z = cv[:, 2].to(dt_)
        # The parts, for diagnostics (float64): wall pressure, contour terms,
        # momentum and its rate, each (B, 3) as [x, y, moment z].
        parts = cv.clone()
        self.force_cv_parts = {
            'wall_pressure': parts[:, 0:3], 'contour': parts[:, 3:6],
            'momentum': parts[:, 6:9], 'momentum_rate': rate,
        }
        self.xstress_tensor = None
        self.ystress_tensor = None
        self.pforce_x = None
        self.pforce_y = None
        return

    out2d = getattr(self, '_kernel_post_out_buf_2d', None)
    if out2d is None or out2d.shape != (B, 6):
        out2d = torch.zeros((B, 6), dtype=torch.float64, device=self.device)
        self._kernel_post_out_buf_2d = out2d
    else:
        out2d.zero_()
    streaming_sdf_forces_post_2d(
        sm['F_flat'], sm['F_offsets'],
        sm['body_shapes'], sm['body_meta'], _stream_step['kin'],
        _stream_step['aabb_lo'], _force_dim,
        _stream_step['gx'], _stream_step['gy'],
        self._cached_float('h', self.h), _force_max_vol,
        comp.sdf_val,
        interp_method,
        u.contiguous(), v.contiguous(), p.contiguous(),
        nu_rho_field,
        eps_body,
        self._cached_float('off_p', self.eul_sample_offset_pressure),
        self._cached_float('off_f', self.eul_sample_offset_friction),
        self._cached_float('h2', self.h2),
        self.force_delta_order,
        out2d,
        _fsm, _ph_tau,
        # See the 3-D twin: the resolve kernel's winner field, or None on the
        # analytical body path (kernel then recomputes the argmin).
        getattr(comp, 'owner_cc', None),
    )

    out_s = out2d if out2d.dtype == u.dtype else out2d.to(u.dtype)
    self.viscous_drag_record[:B, 0, iteration]  = out_s[:, 0]
    self.viscous_drag_record[:B, 1, iteration]  = out_s[:, 1]
    self.pressure_drag_record[:B, 0, iteration] = out_s[:, 3]
    self.pressure_drag_record[:B, 1, iteration] = out_s[:, 4]
    self.friction_force_lin_x = self.viscous_drag_record[:B, 0, iteration]
    self.friction_force_lin_y = self.viscous_drag_record[:B, 1, iteration]
    self.friction_force_ang_z = out_s[:, 2].clone()
    self.pressure_force_x     = self.pressure_drag_record[:B, 0, iteration]
    self.pressure_force_y     = self.pressure_drag_record[:B, 1, iteration]
    self.pressure_force_ang_z = out_s[:, 5].clone()
    self.xstress_tensor = None
    self.ystress_tensor = None
    self.pforce_x = None
    self.pforce_y = None
    return


# ==================================================================
# 3-D force computation  (volume-integral with smoothed delta)
# ==================================================================

def forces_method2_3d(self, u, v, w, p, iteration):
    """Compute viscous and pressure forces/torques on each body in 3-D.

    Uses the same smoothed-delta volume-integration approach as the 2-D
    ``forces_method2`` but extended to three dimensions:

    Viscous force::

    F_visc = ∫ (σ · n) δ_ε(d - ε) dV

    where σ_{ij} = ν ρ (∂u_i/∂x_j + ∂u_j/∂x_i) is the viscous stress.

    Pressure force::

    F_pres = -∫ p n δ_ε(d) dV

    Torques are computed about each body's centre of mass via r × f.
    """
    comp = self.composite_body

    # ============================================================
    # Kernel path: post-fluid-step native force pass.  The update stage
    # only maintains union geometry/winning density; forces are computed
    # here from the current fluid fields and current union normals, with
    # per-body deltas obtained by on-demand body-local SDF sampling.
    # ============================================================
    _stream_static, _stream_step = _require_stream_meta(self, comp, 3)
    B = len(comp.bodies)

    if self.use_variable_viscosity:
        nu_rho_field = self._compute_nu_rho_for_forces(u, v, w)
    else:
        nu_rho_scalar = getattr(self, '_kernel_post_nu_rho_scalar_3d', None)
        if nu_rho_scalar is None:
            nu_rho_scalar = torch.empty((1,), device=self.device, dtype=self.dtype)
            # nu/rho are constant for the run (variable viscosity takes the
            # branch above): fill ONCE — float(gpu_tensor) is a device sync.
            nu_rho_scalar.fill_(self._cached_float('nu', self.nu)
                                * self._cached_float('rho', self.rho))
            self._kernel_post_nu_rho_scalar_3d = nu_rho_scalar
        nu_rho_field = nu_rho_scalar

    # Scalar kernel params must be python floats — see the 2-D twin.
    # eps is the single BDIM half-width authority (solver.eps = eps_multiplier * h).
    eps_body = self._cached_float('eps', comp.eps)
    # 0 = union ndelta (default), 2 = per-body analytic normal (sm2).  Both
    # split the union force to links by the SAME partition of unity the
    # streaming body-velocity blend uses, so the ph_tau slot carries
    # ``body_velocity_blend_eps_cells`` (<=0 -> hard nearest-body winner).
    _fsm = int(getattr(self, 'force_submethod', 0))
    _ph_tau = (float(getattr(self, '_body_vel_blend_cells', 0.0))
               * self._cached_float('h', self.h))
    # Launch extent for the FORCE sweep.  The streaming path publishes its own
    # ``force_aabb_dim`` / ``force_max_vol``, which are the plain ``aabb_dim`` /
    # ``max_vol`` with any force-opted-out body (a FIXED animat) zeroed out.
    # The analytical path never sets them and falls back to sweeping every body.
    _force_dim = _stream_step.get('force_aabb_dim', _stream_step['aabb_dim'])
    _force_max_vol = _stream_step.get('force_max_vol', _stream_step['max_vol'])

    if getattr(self, 'force_readout', 'surface') == 'control_volume':
        _cv_check_reach(self, comp, _stream_static, 3)
        cv = _cv_buffer(self, '_kernel_cv_out_buf_3d', B, 18)
        streaming_sdf_forces_cv_3d(
            _stream_static['F_flat'], _stream_static['F_offsets'],
            _stream_static['body_shapes'], _stream_static['body_meta'],
            _stream_step['kin'], _stream_step['aabb_lo'], _force_dim,
            _stream_step['gx'], _stream_step['gy'], _stream_step['gz'],
            self._cached_float('h', self.h), _force_max_vol,
            comp.sdf_val, int(getattr(self, '_sdf_interp_method', 0)),
            u.contiguous(), v.contiguous(), w.contiguous(), p.contiguous(),
            nu_rho_field, _cv_rho_field(self),
            eps_body,
            self._cached_float('off_p', self.eul_sample_offset_pressure),
            self._cached_float('off_cv', self.force_cv_offset),
            _cv_gravity(self, 3), self._cached_float('h3', self.h3),
            cv, _fsm, _ph_tau,
            getattr(comp, 'owner_cc', None),
            rho_face=_cv_rho_face(self),
        )
        # P and L inside the contour, and their rate.
        rate = _cv_momentum_rate(self, iteration, cv[:, 12:18])
        Vc = _stream_step['kin'][:, 15:18].to(torch.float64)
        P = cv[:, 12:15]
        f_tot = cv[:, 0:3] + cv[:, 6:9] - rate[:, 0:3]
        m_tot = (cv[:, 3:6] + cv[:, 9:12] - rate[:, 3:6]
                 - torch.linalg.cross(Vc, P, dim=1))
        dt_ = u.dtype
        self.viscous_drag_record[:B, :, iteration] = (f_tot - cv[:, 0:3]).to(dt_)
        self.viscous_torque_record[:B, :, iteration] = (m_tot - cv[:, 3:6]).to(dt_)
        self.pressure_drag_record[:B, :, iteration] = cv[:, 0:3].to(dt_)
        self.pressure_torque_record[:B, :, iteration] = cv[:, 3:6].to(dt_)
        parts = cv.clone()
        # The parts, for diagnostics (float64): [force 3 | moment 3] each.
        self.force_cv_parts = {
            'wall_pressure': parts[:, 0:6], 'contour': parts[:, 6:12],
            'momentum': parts[:, 12:18], 'momentum_rate': rate,
        }
    else:
        out = getattr(self, '_kernel_post_out_buf_3d', None)
        if out is None or out.shape != (B, 12):
            out = torch.zeros((B, 12), dtype=torch.float64, device=self.device)
            self._kernel_post_out_buf_3d = out
        else:
            out.zero_()
        _legacy_readout_3d(self, comp, _stream_static, _stream_step, _force_dim,
                           _force_max_vol, u, v, w, p, nu_rho_field, eps_body,
                           _fsm, _ph_tau, out)
        out_s = out if out.dtype == u.dtype else out.to(u.dtype)
        self.viscous_drag_record[:B, :, iteration]    = out_s[:, 0:3]
        self.viscous_torque_record[:B, :, iteration]  = out_s[:, 3:6]
        self.pressure_drag_record[:B, :, iteration]   = out_s[:, 6:9]
        self.pressure_torque_record[:B, :, iteration] = out_s[:, 9:12]
    self.friction_force_lin_x = self.viscous_drag_record[:B, 0, iteration]
    self.friction_force_lin_y = self.viscous_drag_record[:B, 1, iteration]
    self.friction_force_lin_z = self.viscous_drag_record[:B, 2, iteration]
    self.friction_force_ang_x = self.viscous_torque_record[:B, 0, iteration]
    self.friction_force_ang_y = self.viscous_torque_record[:B, 1, iteration]
    self.friction_force_ang_z = self.viscous_torque_record[:B, 2, iteration]
    self.pressure_force_x     = self.pressure_drag_record[:B, 0, iteration]
    self.pressure_force_y     = self.pressure_drag_record[:B, 1, iteration]
    self.pressure_force_z     = self.pressure_drag_record[:B, 2, iteration]
    self.pressure_force_ang_x = self.pressure_torque_record[:B, 0, iteration]
    self.pressure_force_ang_y = self.pressure_torque_record[:B, 1, iteration]
    self.pressure_force_ang_z = self.pressure_torque_record[:B, 2, iteration]
    self.xstress_tensor = None
    self.ystress_tensor = None
    self.zstress_tensor = None
    self.pforce_x = None
    self.pforce_y = None
    self.pforce_z = None
    return


def _legacy_readout_3d(self, comp, _stream_static, _stream_step, _force_dim,
                       _force_max_vol, u, v, w, p, nu_rho_field, eps_body,
                       _fsm, _ph_tau, out):
    """The legacy (``force_readout: "surface"``) 3-D readout into ``out``."""
    streaming_sdf_forces_post_3d(
        _stream_static['F_flat'], _stream_static['F_offsets'],
        _stream_static['body_shapes'], _stream_static['body_meta'],
        _stream_step['kin'], _stream_step['aabb_lo'], _force_dim,
        _stream_step['gx'], _stream_step['gy'], _stream_step['gz'],
        self._cached_float('h', self.h), _force_max_vol,
        comp.sdf_val,
        getattr(self, '_sdf_interp_method', 0),
        u.contiguous(), v.contiguous(), w.contiguous(), p.contiguous(),
        nu_rho_field,
        eps_body,
        self._cached_float('off_p', self.eul_sample_offset_pressure),
        self._cached_float('off_f', self.eul_sample_offset_friction),
        self._cached_float('h3', self.h3),
        self.force_delta_order, out,
        _fsm, _ph_tau,
        # The winner field the streaming resolve kernel published this step.
        # Absent on the analytical body path, where the kernel falls back to
        # recomputing the argmin per (body, cell).
        getattr(comp, 'owner_cc', None),
    )


# ======================================================================
# Lagrangian (surface-integral) force methods
# ======================================================================
#
# These functions implement the surface-integral form of the BDIM force
# computation introduced in Uhlmann (2005), Vanella & Balaras (2009) and
# Kempe & Fröhlich (2012):
#
#   F = ∮_∂Ω (σ·n - p n) dS
#   τ = ∮_∂Ω (r-x_com) × (σ·n - p n) dS
#
# instead of the volumetric ``Σ stress·δ_ε(φ)·h^D`` quadrature used by
# the eulerian path (``forces_method2`` / ``forces_method2_3d``).
#
# The surface is sampled at Lagrangian markers carried by each body:
#
#   * 2-D: contour points ``body.cnt_update`` (2, M) with arc-length
#     coordinate ``body.curv_coord`` (M,).  The outward unit normal at
#     each marker is computed on the fly from the local tangent
#     ``t = ∂cnt/∂s`` via ``n = (t_y, -t_x)`` (CCW convention).
#   * 3-D: triangulation with
#     ``body.tri_centroid_world`` (3, T),
#     ``body.tri_normal_world``   (3, T), and
#     ``body.tri_area``           (T,).  See ``body._build_surface_3d``.
#
# For both dims:
#   1. Compute the CC viscous-stress tensor σ_ij and the CC pressure
#      ``p`` on (a sub-block of) the Eulerian grid -- the **same shared
#      kernel** the eulerian path already builds.  Crop to the union
#      AABB when the streaming sparse-SDF layout is available, otherwise
#      use the full grid.
#   2. For each body, interpolate σ_ij and p at the Lagrangian markers
#      (bilinear / trilinear via ``RegularGridInterpolator``).
#   3. Contract σ·n at the marker and integrate over the surface
#      (trapezoidal in 2-D, simple sum in 3-D since triangle areas already
#      carry the quadrature weight).
#
# These functions are dispatched from ``solver.step_`` when
# ``solver.force_method == "lagrangian"``.  They are method-bound to
# ``FluidSolver`` in ``solver.py`` at the bottom of the class body.

def _viscous_stress_tensor(vels, h):
    """Compute σ_ij = ν⁻¹ρ⁻¹ × (∂u_i/∂x_j + ∂u_j/∂x_i) at CC.

    Returns
    -------
    stress : tensor of shape (D, D, *spatial)
        Symmetric viscous strain-rate tensor (without ν·ρ); caller
        multiplies by ν·ρ to obtain σ_ij.
    """
    D = len(vels)
    rng = range(D)

    # u_i interpolated to CC along its stagger dim i (used for cross
    # derivatives).  Diagonal entries use the compact MAC stencil.
    cc_vels = []
    for i in rng:
        u_i = vels[i]
        u_cc = torch.empty_like(u_i)
        sl_lo = [slice(None)] * D; sl_lo[i] = slice(0, -1); sl_lo = tuple(sl_lo)
        sl_hi = [slice(None)] * D; sl_hi[i] = slice(1, None); sl_hi = tuple(sl_hi)
        sl_last = [slice(None)] * D; sl_last[i] = -1; sl_last = tuple(sl_last)
        u_cc[sl_lo] = 0.5 * (u_i[sl_lo] + u_i[sl_hi])
        u_cc[sl_last] = u_i[sl_last]
        cc_vels.append(u_cc)

    grad = [[None] * D for _ in rng]
    for i in rng:
        u_i = vels[i]
        d_ii = torch.empty_like(u_i)
        sl_lo = [slice(None)] * D; sl_lo[i] = slice(0, -1); sl_lo = tuple(sl_lo)
        sl_hi = [slice(None)] * D; sl_hi[i] = slice(1, None); sl_hi = tuple(sl_hi)
        sl_last = [slice(None)] * D; sl_last[i] = -1; sl_last = tuple(sl_last)
        sl_secondlast = [slice(None)] * D; sl_secondlast[i] = -2
        sl_secondlast = tuple(sl_secondlast)
        d_ii[sl_lo] = (u_i[sl_hi] - u_i[sl_lo]) / h
        d_ii[sl_last] = d_ii[sl_secondlast]
        grad[i][i] = d_ii
        for j in rng:
            if j != i:
                grad[i][j] = torch.gradient(
                    cc_vels[i], spacing=h, dim=j, edge_order=2,
                )[0]

    # Symmetric strain-rate ε_ij = (∂u_i/∂x_j + ∂u_j/∂x_i).  For the
    # surface traction t_i = σ_ij n_j = ν·ρ·ε_ij n_j (Newtonian fluid,
    # no isotropic part — the isotropic pressure is added separately).
    eps_ij = [[None] * D for _ in rng]
    for i in rng:
        for j in rng:
            eps_ij[i][j] = grad[i][j] + grad[j][i]
    return eps_ij


def _marker_aabb_slab(coords_flat, axes, sample_offset, inv_h, halo_extra=5):
    """Grid-index slab tightly enclosing all surface markers (+ halo).

    The Lagrangian force kernels only sample the strain-rate / pressure
    fields at a body's surface markers, yet the legacy path built those
    fields over the *whole* domain every step (the dominant cost).  This
    helper returns the index window that the marker sampling actually
    touches so the caller can crop the (bandwidth-heavy) field build to a
    small slab around the union of all bodies — mirroring how the
    Eulerian streaming path crops to per-body AABBs.

    Parameters
    ----------
    coords_flat : tensor ``(D, M_total)``
        World-frame coordinates of every marker of every body, packed
        along the marker axis (``cnt_flat`` in 2-D, ``tri_centroid`` in
        3-D).
    axes : tuple of ``D`` 1-D tensors
        Cell-centred coordinate vectors (``comp.x, comp.y[, comp.z]``).
    sample_offset : float
        Largest outward normal sampling offset over all channels (world
        units); widens the slab.  Callers with independent pressure /
        friction offsets must pass ``max(|off_p|, |off_f|)`` so the slab
        still contains every query point.
    inv_h : float
        ``1 / h`` (uniform grid spacing).
    halo_extra : int
        Extra cells beyond the marker extent to keep every sampling /
        strain stencil in the slab *interior*, so cropped field values
        match the full-grid build exactly.  Covers the biquadratic
        sampler (±1), the strain stencil (±2), and slack.

    Returns
    -------
    list[tuple[int, int]] or None
        Per-dimension ``(lo, hi)`` half-open index ranges, or ``None``
        when there are no markers (caller falls back to the full grid).
    """
    D = coords_flat.shape[0]
    M = coords_flat.shape[1]
    if M == 0:
        return None
    # One host sync for the whole AABB (vs. a full-grid gradient build).
    mn = coords_flat.amin(dim=1).tolist()
    mx = coords_flat.amax(dim=1).tolist()
    halo = int(math.ceil(abs(float(sample_offset)) * inv_h)) + int(halo_extra)
    ranges = []
    for d in range(D):
        n = int(axes[d].numel())
        a0 = float(axes[d][0])
        lo = int(math.floor((mn[d] - a0) * inv_h)) - halo
        hi = int(math.ceil((mx[d] - a0) * inv_h)) + halo + 1
        if lo < 0:
            lo = 0
        if hi > n:
            hi = n
        # Too thin for the edge_order=2 strain stencil: bail to full grid.
        if hi - lo < 3:
            return None
        ranges.append((lo, hi))
    return ranges


def forces_lagrangian_2d(self, u, v, p, iteration):
    """Surface-integral viscous + pressure forces in 2-D (rigid bodies).

    Fused, multi-body native kernel path -- builds the CC strain-rate
    tensor on the full grid once per step, packs every body's contour
    into a single ``(2, M_total)`` tensor, and dispatches a single
    ``lagrangian_forces_2d`` call (CPU OpenMP or CUDA atomicAdd) that
    integrates ``∮ (ν·ρ·ε·n - p n) ds`` per body in one launch.

    Output channels match the legacy 2-D 6-channel layout:
        [fv_x, fv_y, t_v, fp_x, fp_y, t_p]
    """
    comp = self.composite_body
    B = len(comp.bodies)
    h = self.h
    inv_dx = 1.0 / h; inv_dy = 1.0 / h
    off_p = float(self.lagr_sample_offset_pressure)
    off_f = float(self.lagr_sample_offset_friction)
    # The slab must cover whichever channel reaches furthest out.
    soff_max = max(abs(off_p), abs(off_f))

    # Pack per-body contours into a single (2, M_total) tensor with int64
    # offsets.  Skip degenerate bodies (M <= 1) by emitting an empty slice
    # for them -- the kernel zeros their output row.  ``cnt_update`` is
    # already in the solver dtype/device (refreshed each step by the
    # BDIM handler), so ``.to`` is a no-op fast path here.
    cnts = []
    offs = [0]
    for body in comp.bodies:
        c = body.cnt_update
        if c is None or c.shape[1] <= 1:
            cnts.append(torch.empty(2, 0, dtype=p.dtype, device=p.device))
        else:
            cnts.append(c.to(dtype=p.dtype, device=p.device))
        offs.append(offs[-1] + cnts[-1].shape[1])
    cnt_flat    = torch.cat(cnts, dim=1) if cnts else torch.empty(2, 0, dtype=p.dtype, device=p.device)
    cnt_offsets = torch.tensor(offs, dtype=torch.int64, device=p.device)

    com_pos = torch.stack(
        [body.com_pos.to(dtype=p.dtype, device=p.device) for body in comp.bodies],
        dim=0,
    ) if B > 0 else torch.empty(0, 2, dtype=p.dtype, device=p.device)

    # ---- Crop the strain-rate / pressure build to the marker AABB -----
    # The kernel only samples the fields at the surface markers, so build
    # them on a small slab around the union of all contours instead of the
    # whole domain (the dominant cost).  Field values in the slab interior
    # match the full-grid build exactly (the halo keeps every sampling /
    # strain stencil away from the slab edge), so results are unchanged.
    nu_rho = self._compute_nu_rho_for_forces(u, v)
    slab = _marker_aabb_slab(cnt_flat, (comp.x, comp.y), soff_max, inv_dx)
    if slab is not None:
        (i0, i1), (j0, j1) = slab
        sl = (slice(i0, i1), slice(j0, j1))
        eps_ij = _viscous_stress_tensor((u[sl].contiguous(), v[sl].contiguous()), h)
        p_field = p[sl].contiguous()
        bx0 = float(comp.x[i0]); by0 = float(comp.y[j0])
        Mx = i1 - i0; My = j1 - j0
        nu_rho_crop = sl
    else:
        eps_ij = _viscous_stress_tensor((u, v), h)
        p_field = p
        bx0 = float(comp.x[0]); by0 = float(comp.y[0])
        Mx = int(comp.x.numel()); My = int(comp.y.numel())
        nu_rho_crop = None

    # nu_rho may be a Python float / scalar (constant viscosity) or a CC
    # tensor (variable viscosity).  Reuse a 1-element device buffer for
    # the scalar case to avoid a per-step allocation.
    if torch.is_tensor(nu_rho) and nu_rho.ndim == 2:
        nu_rho_field = nu_rho[nu_rho_crop].contiguous() if nu_rho_crop is not None else nu_rho
    else:
        buf = getattr(self, '_lagr_nu_rho_buf_2d', None)
        if buf is None:
            buf = torch.empty(1, dtype=p.dtype, device=p.device)
            self._lagr_nu_rho_buf_2d = buf
        buf.fill_(float(nu_rho))
        nu_rho_field = buf

    # Persistent (B, 6) float64 output buffer (zeroed by the kernel).
    out = getattr(self, '_lagr_out_buf_2d', None)
    if out is None or out.shape[0] != B:
        out = torch.zeros((B, 6), dtype=torch.float64, device=p.device)
        self._lagr_out_buf_2d = out

    _lagrangian_forces_2d_kernel(
        eps_ij[0][0], eps_ij[0][1], eps_ij[1][1],
        p_field, nu_rho_field,
        cnt_flat, cnt_offsets, com_pos,
        bx0, by0, inv_dx, inv_dy,
        Mx, My, method="linear",
        sample_offset_pressure=off_p,
        sample_offset_friction=off_f,
        out=out,
    )

    # Vectorised scatter of the (B, 6) kernel output into the per-body
    # force caches and per-iteration records (no Python per-body loop).
    out_d = out.to(self.dtype)
    self.friction_force_lin_x[:B] = out_d[:, 0]
    self.friction_force_lin_y[:B] = out_d[:, 1]
    self.friction_force_ang_z[:B] = out_d[:, 2]
    self.pressure_force_x[:B]     = out_d[:, 3]
    self.pressure_force_y[:B]     = out_d[:, 4]
    self.pressure_force_ang_z[:B] = out_d[:, 5]

    self.viscous_drag_record[:B, 0, iteration]  = out_d[:, 0]
    self.viscous_drag_record[:B, 1, iteration]  = out_d[:, 1]
    self.pressure_drag_record[:B, 0, iteration] = out_d[:, 3]
    self.pressure_drag_record[:B, 1, iteration] = out_d[:, 4]

    # Lagrangian path doesn't expose volumetric stress / pforce tensors.
    self.xstress_tensor = None
    self.ystress_tensor = None
    self.pforce_x = None
    self.pforce_y = None


def forces_lagrangian_3d(self, u, v, w, p, iteration):
    """Surface-integral viscous + pressure forces in 3-D (rigid bodies).

    Fused, multi-body native kernel path.  Builds the CC strain-rate
    tensor once per step, packs every body's triangulation
    (``tri_centroid_world`` / ``tri_normal_world`` / ``tri_area``;
    see ``body._build_surface_3d``) into single flat tensors with
    int64 per-body offsets, and dispatches a single
    ``lagrangian_forces_3d`` call (CPU OpenMP or CUDA atomicAdd) to
    integrate ``Σ_T (ν·ρ·ε·n - p n) A_T`` per body.

    Output channels match the legacy 3-D 12-channel layout:
        [fv_x, fv_y, fv_z, tv_x, tv_y, tv_z,
         fp_x, fp_y, fp_z, tp_x, tp_y, tp_z]
    """
    comp = self.composite_body
    B = len(comp.bodies)
    h = self.h
    inv_dx = 1.0 / h; inv_dy = 1.0 / h; inv_dz = 1.0 / h
    off_p = float(self.lagr_sample_offset_pressure)
    off_f = float(self.lagr_sample_offset_friction)
    # The slab must cover whichever channel reaches furthest out.
    soff_max = max(abs(off_p), abs(off_f))

    # Pack per-body triangulation into flat (3, T_total) / (T_total,)
    # tensors with int64 offsets.  Raise the same friendly error as the
    # legacy path when a body is missing the triangulation contract.
    tri_cs, tri_ns, tri_as = [], [], []
    offs = [0]
    for bi, body in enumerate(comp.bodies):
        tri_c = getattr(body, 'tri_centroid_world', None)
        tri_n = getattr(body, 'tri_normal_world', None)
        tri_a = getattr(body, 'tri_area', None)
        if tri_c is None or tri_n is None or tri_a is None:
            raise RuntimeError(
                f"Body {bi} ({type(body).__name__}) does not expose "
                "tri_centroid_world/tri_normal_world/tri_area; cannot use "
                "force_method='lagrangian' in 3-D.  Use 'eulerian' or "
                "add a surface triangulation in the body's constructor."
            )
        tri_cs.append(tri_c.to(dtype=p.dtype, device=p.device))
        tri_ns.append(tri_n.to(dtype=p.dtype, device=p.device))
        tri_as.append(tri_a.to(dtype=p.dtype, device=p.device))
        offs.append(offs[-1] + tri_cs[-1].shape[1])
    tri_centroid = torch.cat(tri_cs, dim=1) if tri_cs else torch.empty(3, 0, dtype=p.dtype, device=p.device)
    tri_normal   = torch.cat(tri_ns, dim=1) if tri_ns else torch.empty(3, 0, dtype=p.dtype, device=p.device)
    tri_area     = torch.cat(tri_as, dim=0) if tri_as else torch.empty(0, dtype=p.dtype, device=p.device)
    tri_offsets  = torch.tensor(offs, dtype=torch.int64, device=p.device)

    com_pos = torch.stack(
        [body.com_pos.to(dtype=p.dtype, device=p.device) for body in comp.bodies],
        dim=0,
    ) if B > 0 else torch.empty(0, 3, dtype=p.dtype, device=p.device)

    # ---- Crop the strain-rate / pressure build to the triangle AABB ---
    # See ``forces_lagrangian_2d``: the kernel only samples the fields at
    # triangle centroids, so build the 6 strain components + pressure on a
    # slab around the union of all triangulations instead of the full
    # (Nx·Ny·Nz) domain.  This is the dominant 3-D cost (6 gradient fields).
    nu_rho = self._compute_nu_rho_for_forces(u, v, w)
    slab = _marker_aabb_slab(tri_centroid, (comp.x, comp.y, comp.z), soff_max, inv_dx)
    if slab is not None:
        (i0, i1), (j0, j1), (k0, k1) = slab
        sl = (slice(i0, i1), slice(j0, j1), slice(k0, k1))
        eps_ij = _viscous_stress_tensor(
            (u[sl].contiguous(), v[sl].contiguous(), w[sl].contiguous()), h)
        p_field = p[sl].contiguous()
        bx0 = float(comp.x[i0]); by0 = float(comp.y[j0]); bz0 = float(comp.z[k0])
        Mx = i1 - i0; My = j1 - j0; Mz = k1 - k0
        nu_rho_crop = sl
    else:
        eps_ij = _viscous_stress_tensor((u, v, w), h)
        p_field = p
        bx0 = float(comp.x[0]); by0 = float(comp.y[0]); bz0 = float(comp.z[0])
        Mx = int(comp.x.numel()); My = int(comp.y.numel()); Mz = int(comp.z.numel())
        nu_rho_crop = None

    if torch.is_tensor(nu_rho) and nu_rho.ndim == 3:
        nu_rho_field = nu_rho[nu_rho_crop].contiguous() if nu_rho_crop is not None else nu_rho
    else:
        buf = getattr(self, '_lagr_nu_rho_buf_3d', None)
        if buf is None:
            buf = torch.empty(1, dtype=p.dtype, device=p.device)
            self._lagr_nu_rho_buf_3d = buf
        buf.fill_(float(nu_rho))
        nu_rho_field = buf

    # Persistent (B, 12) float64 output buffer (zeroed by the kernel).
    out = getattr(self, '_lagr_out_buf_3d', None)
    if out is None or out.shape[0] != B:
        out = torch.zeros((B, 12), dtype=torch.float64, device=p.device)
        self._lagr_out_buf_3d = out

    _lagrangian_forces_3d_kernel(
        eps_ij[0][0], eps_ij[1][1], eps_ij[2][2],
        eps_ij[0][1], eps_ij[0][2], eps_ij[1][2],
        p_field, nu_rho_field,
        tri_centroid, tri_normal, tri_area,
        tri_offsets, com_pos,
        bx0, by0, bz0, inv_dx, inv_dy, inv_dz,
        Mx, My, Mz, method="linear",
        # Tunable per config (``sample_offset_{pressure,friction}_cells``,
        # or the legacy single ``lagrangian_sample_offset``).  See solver.py.
        sample_offset_pressure=off_p,
        sample_offset_friction=off_f,
        out=out,
    )

    # Vectorised scatter of the (B, 12) kernel output (no per-body loop).
    out_d = out.to(self.dtype)
    self.friction_force_lin_x[:B] = out_d[:, 0]
    self.friction_force_lin_y[:B] = out_d[:, 1]
    self.friction_force_lin_z[:B] = out_d[:, 2]
    self.friction_force_ang_x[:B] = out_d[:, 3]
    self.friction_force_ang_y[:B] = out_d[:, 4]
    self.friction_force_ang_z[:B] = out_d[:, 5]
    self.pressure_force_x[:B]     = out_d[:, 6]
    self.pressure_force_y[:B]     = out_d[:, 7]
    self.pressure_force_z[:B]     = out_d[:, 8]
    self.pressure_force_ang_x[:B] = out_d[:, 9]
    self.pressure_force_ang_y[:B] = out_d[:, 10]
    self.pressure_force_ang_z[:B] = out_d[:, 11]

    self.viscous_drag_record[:B, 0, iteration]   = out_d[:, 0]
    self.viscous_drag_record[:B, 1, iteration]   = out_d[:, 1]
    self.viscous_drag_record[:B, 2, iteration]   = out_d[:, 2]
    self.viscous_torque_record[:B, 0, iteration] = out_d[:, 3]
    self.viscous_torque_record[:B, 1, iteration] = out_d[:, 4]
    self.viscous_torque_record[:B, 2, iteration] = out_d[:, 5]
    self.pressure_drag_record[:B, 0, iteration]   = out_d[:, 6]
    self.pressure_drag_record[:B, 1, iteration]   = out_d[:, 7]
    self.pressure_drag_record[:B, 2, iteration]   = out_d[:, 8]
    self.pressure_torque_record[:B, 0, iteration] = out_d[:, 9]
    self.pressure_torque_record[:B, 1, iteration] = out_d[:, 10]
    self.pressure_torque_record[:B, 2, iteration] = out_d[:, 11]

    self.xstress_tensor = None
    self.ystress_tensor = None
    self.zstress_tensor = None
    self.pforce_x = None
    self.pforce_y = None
    self.pforce_z = None


