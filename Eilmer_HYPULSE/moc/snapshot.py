# moc/snapshot.py
import numpy as np
from moc.products import (
    compute_cj_state, integrate_Riemann_on_isentrope,
    compute_shock_state, integrate_isentrope_from_postshock
)
from moc.helium import he_state_from_similarity, helium_moc_snapshot_dynamic
from moc.interface import contact_position, propagate_reflected_into_products
from moc.numerics import cumtrapz_np
from moc.interface import propagate_reflected_into_products


def snapshot_profile_over_driver(*,
    L_det_driver, L_static_driver, nx,
    P4, T4, q4, P100, T100, q100, mech,
    P1, T1,
    CFL=0.8,
    mode="detonation",         # NEW: "detonation" (default) or "shock"
    U_shock=None,               # NEW: shock speed [m/s] when mode="shock"
):
    """
    Build one spatial snapshot across the whole driver (He + products).
    Returns arrays (x, P, T, u) and plotting aides.
    """
 # --- PRODUCTS SIDE: choose detonation vs shock ---
    if mode == "detonation":
        gas_cj, cj_speed, u2, _ = compute_cj_state(T100, P100, q100, mech)
        U_wave = cj_speed
        (s_tab, P_tab, T_tab, u_tab, a_tab,
         P_star, T_star, a_star, u_star,
         a4, gamma4, a4_star, T4_star, prod_iso) = integrate_Riemann_on_isentrope(
            gas_cj, u2, P4, T4=T4, q4=q4, mech=mech
        )
        gas_right = gas_cj
        u_right   = u2
    elif mode == "shock":
        if U_shock is None:
            raise ValueError("snapshot_profile_over_driver: U_shock must be provided when mode='shock'.")
        print(f'Using shock speed U_shock={U_shock} m/s')
        print(f'Pre-shock state: P1={P100*1e-3:.2f} kPa, T1={T100} K')
        gas_ps, U_wave, u2, _ = compute_shock_state(T100, P100, q100, mech, U_shock)
        (s_tab, P_tab, T_tab, u_tab, a_tab,
         P_star, T_star, a_star, u_star,
         a4, gamma4, a4_star, T4_star, prod_iso) = integrate_isentrope_from_postshock(
            gas_ps, u2, P4, T4=T4, q4=q4, mech=mech
        )
        print(f'Post-shock state: P2={gas_ps.P/1e6:.6g} MPa, T2={gas_ps.T:.6g} K, u2={u2:.3f} m/s')
        print(f"P_star={P_star/1e6:.6g} MPa, T_star={T_star:.6g} K, u_star={u_star:.3f} m/s")
        gas_right = gas_ps
        u_right   = u2
    else:
        raise ValueError(f"Unknown mode='{mode}'. Use 'detonation' or 'shock'.")

    # snapshot time: CJ shock at end of detonation driver
    # t = L_det_driver / U_wave    
    t = 1.6e-3    

    print("\n\n---- snapshot_profile_over_driver ----\n")
    print(f"Snapshot at t={t*1e3:.3f} ms (CJ speed = {U_wave:.3f} m/s)")
    print(f" length of static driver L_static_driver={L_static_driver:.3f} m")
    print(f" length of detonation driver L_det_driver={L_det_driver:.3f} m")
    print(f"Plateau state: P*={P_star/1e6:.3f} MPa, T*={T_star:.1f} K, u*={u_star:.3f} m/s")

    # centred grid
    x_centered = np.linspace(-L_static_driver, L_det_driver, nx)
    s = x_centered / t
    Pout = np.empty_like(x_centered); Tout = np.empty_like(x_centered); Uout = np.empty_like(x_centered)

    # plotting helpers
    x_contact_plot = None; x_cplus_rightmost_plot = None

    # histories (full, starting at t=0)
    t_hit = L_static_driver/a4
    print(f'a4 (He sound speed) = {a4:.3f} m/s')
    print(f"Helium head reaches wall at t_hit={t_hit*1e3:.3f} ms")

    t_hist_full  = np.array([0.0, min(t, t_hit)])
    uC_hist_full = np.array([u_star, u_star])
    pC_hist_full = np.array([P_star, P_star])
    t_lead_vec = np.array([0.0]); x_lead_vec = np.array([-L_static_driver])
    found4=False; t4=None; x4=None; tau_front=None; x_front_at_tau=None
    lead_diag={"t":np.array([])}; t_on=None

    # ---- LEFT (He) ----
    if t <= t_hit + 1e-15:
        x_c = contact_position(t, u_star)
        x_contact_plot = x_c + L_static_driver
        left_mask = x_centered <= x_c + 1e-12
        for j in np.where(left_mask)[0]:
            u_j, a_j, P_j, T_j = he_state_from_similarity(
                s[j], P4, T4, a4, gamma4, u_star, a4_star
            )
            Pout[j] = P_j
            Tout[j] = T_j
            Uout[j] = u_j
    else:
        # march helium from t_hit
        x_he, uL, aL, t_hist, uC_hist, pC_hist, lead_hist, point4, lead_diag, tail_diag = \
            helium_moc_snapshot_dynamic(
                L_static_driver=L_static_driver, x_right_final=u_star*t,
                t_start=t_hit, t_final=t,
                P4=P4, T4=T4, a4=a4, gamma4=gamma4, u_star=u_star, a4_star=a4_star,
                CFL=CFL
            )
        t_lead_vec, x_lead_vec = lead_hist
        found4, t4, x4 = point4

        # print(f'tail_diag: {tail_diag}')

        # full histories
        t_hist_full  = np.concatenate(([0.0, t_hit], t_hist))
        uC_hist_full = np.concatenate(([u_star, u_star], uC_hist))
        # pC_hist: compute from aC via P = P4 (a/a4)^(2γ/(γ-1)); we have u & aL at contact inside He marcher,
        # but we stored pC_hist in the marcher already; prepend plateau
        pC_hist_full = np.concatenate(([P_star, P_star], pC_hist))

        # contact position
        x_c_hist = cumtrapz_np(uC_hist_full, t_hist_full, initial=0.0)
        x_c = float(x_c_hist[-1]); x_contact_plot = x_c + L_static_driver


        # left fill (interpolate)
        left_mask = x_centered <= x_c + 1e-12
        x_left = x_centered[left_mask]
        # recover P,T at the He grid from uL,aL
        P_L = P4 * (aL/a4)**(2.0*gamma4/(gamma4-1.0))
        T_L = T4 * (aL/a4)**2
        U_L = uL
        Pout[left_mask] = np.interp(x_left, x_he, P_L)
        Tout[left_mask] = np.interp(x_left, x_he, T_L)
        Uout[left_mask] = np.interp(x_left, x_he, U_L)

        # plateau pin (physics)
        s_tail_He = (u_star - a4_star); x_tail = s_tail_He * t
        x_front_now = float(x_lead_vec[-1])
        x_plat_start = max(x_tail, x_front_now)
        if x_plat_start < x_c - 1e-12:
            mask_plat = (x_centered >= x_plat_start - 1e-12) & (x_centered <= x_c + 1e-12)
            Pout[mask_plat] = P_star; Tout[mask_plat] = T4_star; Uout[mask_plat] = u_star

        # print(f'T4 star = {T4_star}')

        # catch-up on common time grid
        if found4:
            t_min = max(t4, t_lead_vec[0], t_hist_full[0]); t_max = min(t_lead_vec[-1], t_hist_full[-1])
            mask_eval = (t_hist_full >= t_min) & (t_hist_full <= t_max)
            if np.count_nonzero(mask_eval) >= 2:
                t_eval = t_hist_full[mask_eval]
                xL = np.interp(t_eval, t_lead_vec, x_lead_vec)
                xC = np.interp(t_eval, t_hist_full, x_c_hist)
                diff = xL - xC
                idx = np.where((diff[:-1] < 0.0) & (diff[1:] >= 0.0))[0]
                if idx.size > 0:
                    k = idx[0]
                    t0, t1 = t_eval[k], t_eval[k+1]
                    y0, y1 = diff[k], diff[k+1]
                    tau_front = t0 + (-y0)*(t1 - t0)/(y1 - y0 + 1e-300)
                    x_front_at_tau = np.interp(tau_front, t_lead_vec, x_lead_vec)

        if t > t_hit + 1e-15:
            # we have a tracked leading reflected C+ in helium
            if (tau_front is None) or (t < tau_front):
                # front is still in helium: take its last tracked point
                x_cplus_rightmost_plot = float(x_lead_vec[-1]) + L_static_driver
            else:
                # front already reached contact: compute its transmitted position at the snapshot
                # even if 'res' later returns None (e.g., no products grid points under the fan).
                # contact trajectory
                x_c_hist = cumtrapz_np(uC_hist_full, t_hist_full, initial=0.0)
                x_c_at_tau = float(np.interp(tau_front, t_hist_full, x_c_hist))
                # contact state at emission time tau_front
                u_c_tau = float(np.interp(tau_front, t_hist_full, uC_hist_full))
                p_c_tau = float(np.interp(tau_front, t_hist_full, pC_hist_full))
                # products state at emission
                phi_tau  = float(prod_iso.phi_of_P(p_c_tau))     # = u(p) - u*
                u_tau    = u_star + phi_tau
                a_tau    = float(prod_iso.a_of_P(p_c_tau))
                c_tau    = u_tau + a_tau
                # advance that ray to the snapshot and cap at the CJ shock
                x_front  = x_c_at_tau + c_tau * (t - tau_front)
                x_front  = min(x_front, U_wave * t - 1e-12)
                x_cplus_rightmost_plot = x_front + L_static_driver

    # ---- RIGHT (products baseline) ----
    right_mask = ~left_mask
    if np.any(right_mask):
        sp = s[right_mask]; idx_r = np.where(right_mask)[0]

        # In both modes the *baseline* region between contact and U_wave is a plateau:
        # detonation mode: this covers [u*, u*+a*] (plateau) plus a Taylor fan up to s_head (=max s_tab)
        # shock mode:      only the plateau (no fan), then the shock state block up to U_wave
        s_tail_prod = u_star + a_star
        s_head_prod = float(np.max(s_tab))  # equals s_tail_prod in shock mode (one-point table)

        Rplat  = (sp >= u_star)        & (sp <= s_tail_prod)
        Rfan   = (sp >  s_tail_prod)   & (sp <= s_head_prod)         # empty in shock mode
        Rdisc  = (sp >  s_head_prod)   & (sp <= U_wave)              # CJ or SHOCK block
        Rfresh = (sp >  U_wave)

        # Plateau (products)
        if np.any(Rplat):
            Pout[idx_r[Rplat]] = P_star;  Tout[idx_r[Rplat]] = T_star;  Uout[idx_r[Rplat]] = u_star

        # Taylor fan (detonation only): will be empty in shock mode because s_head_prod == s_tail_prod
        if np.any(Rfan):
            sp_f = sp[Rfan]
            Pout[idx_r[Rfan]] = np.interp(sp_f, s_tab, P_tab, left=P_tab[0], right=P_tab[-1])
            Tout[idx_r[Rfan]] = np.interp(sp_f, s_tab, T_tab, left=T_tab[0], right=T_tab[-1])
            Uout[idx_r[Rfan]] = np.interp(sp_f, s_tab, u_tab, left=u_tab[0], right=u_tab[-1])

        # Discontinuity block (CJ or Shock)
        if np.any(Rdisc):
            Pout[idx_r[Rdisc]] = gas_right.P
            Tout[idx_r[Rdisc]] = gas_right.T
            Uout[idx_r[Rdisc]] = u_right

        # Fresh driven gas to the right of the discontinuity
        if np.any(Rfresh):
            Pout[idx_r[Rfresh]] = P1
            Tout[idx_r[Rfresh]] = T1
            Uout[idx_r[Rfresh]] = 0.0

        # Overwrite with transmitted reflected C+ (if arrived) — unchanged call
        res = propagate_reflected_into_products(
            x_centered[right_mask], t_final=t,
            prod_iso=prod_iso, u_star=u_star, U_CJ=U_wave,         # <- pass U_wave
            t_contact=t_hist_full, uC_t=uC_hist_full, pC_t=pC_hist_full,
            t_lead=t_lead_vec, x_lead=x_lead_vec,
            s_tail=(u_star - a4_star), a4_star_He=a4_star
        )
        if res is not None:
            region_mask_local, P_R, T_R, U_R, x_c_final, x_front = res
            apply_idx = idx_r[region_mask_local]
            Pout[apply_idx] = P_R;  Tout[apply_idx] = T_R;  Uout[apply_idx] = U_R
            x_cplus_rightmost_plot = x_front + L_static_driver

    # shift to plotting frame
    x = x_centered + L_static_driver

    print(f'contact surface at: {x_contact_plot:.2f} m')
    if x_cplus_rightmost_plot is not None:
        print(f'rightmost C+ at:    {x_cplus_rightmost_plot:.2f} m')
    else:
        print(f'rightmost C+ at:    (none yet)')
    print(f'CJ/shock at:        {U_wave*t + L_static_driver:.2f} m')
    print("---- end snapshot ----\n\n")

    xt_info = {
        "t_end": t, "a4": a4, "a4_star_He": a4_star, "u_star": u_star,
        "t_hist": t_hist_full, "uC_hist": uC_hist_full,
        "t_lead": t_lead_vec, "x_lead": x_lead_vec,
        "point4": (found4, t4, x4),
        "catchup": (tau_front, x_front_at_tau),
        "lead_diag": lead_diag, "P_star": P_star, "T_star": T_star, "tail_diag": tail_diag,

        # NEW: for full-domain x–t regions on the products side
        "U_wave": U_wave,                     # CJ or shock speed
        "a_star": a_star,                     # products plateau sound speed
        "s_head_prod": float(np.max(s_tab)),  # products Taylor-fan head (== tail in shock mode)
    }

    return x, Pout, Tout, Uout, x_contact_plot, x_cplus_rightmost_plot, xt_info
