# moc/snapshot.py
import numpy as np
from moc.products import compute_cj_state, integrate_Riemann_on_isentrope
from moc.helium import he_state_from_similarity, helium_moc_snapshot_dynamic
from moc.interface import contact_position, propagate_reflected_into_products
from moc.numerics import cumtrapz_np
from moc.interface import propagate_reflected_into_products


def snapshot_profile_over_driver(*,
    L_det_driver, L_static_driver, nx,
    P4, T4, q4, P100, T100, q100, mech,
    P1, T1,
    CFL=0.8
):
    """
    Build one spatial snapshot across the whole driver (He + products).
    Returns arrays (x, P, T, u) and plotting aides.
    """
    gas_cj, cj_speed, u2, _ = compute_cj_state(T100, P100, q100, mech)
    U_CJ = cj_speed

    (s_tab, P_tab, T_tab, u_tab, a_tab,
     P_star, T_star, a_star, u_star,
     a4, gamma4, a4_star, T4_star, prod_iso) = integrate_Riemann_on_isentrope(
        gas_cj, u2, P4, T4=T4, q4=q4, mech=mech
    )

    # snapshot time: CJ shock at end of detonation driver
    t = L_det_driver / U_CJ
    # t = 0.0045  # for testing

    print("\n\n---- snapshot_profile_over_driver ----\n")
    print(f"Snapshot at t={t*1e3:.3f} ms (CJ speed = {U_CJ:.3f} m/s)")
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
            Pout[j], Tout[j], Uout[j] = he_state_from_similarity(
                s[j], P4, T4, a4, gamma4, u_star, a4_star, P_star, T4_star
            )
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
                x_front  = min(x_front, U_CJ * t - 1e-12)
                x_cplus_rightmost_plot = x_front + L_static_driver

    # ---- RIGHT (products baseline) ----
    right_mask = ~left_mask
    if np.any(right_mask):
        sp = s[right_mask]; idx_r = np.where(right_mask)[0]
        s_tail_prod = u_star + a_star
        s_head_prod = float(np.max(s_tab))

        Rplat  = (sp >= u_star)        & (sp <= s_tail_prod)
        Rfan   = (sp >  s_tail_prod)   & (sp <= s_head_prod)
        RCJ    = (sp >  s_head_prod)   & (sp <= U_CJ)
        Rfresh = (sp >  U_CJ)

        if np.any(Rplat):
            Pout[idx_r[Rplat]] = P_star;  Tout[idx_r[Rplat]] = T_star;  Uout[idx_r[Rplat]] = u_star
        if np.any(Rfan):
            sp_f = sp[Rfan]
            Pout[idx_r[Rfan]] = np.interp(sp_f, s_tab, P_tab, left=P_tab[0], right=P_tab[-1])
            Tout[idx_r[Rfan]] = np.interp(sp_f, s_tab, T_tab, left=T_tab[0], right=T_tab[-1])
            Uout[idx_r[Rfan]] = np.interp(sp_f, s_tab, u_tab, left=u_tab[0], right=u_tab[-1])
        if np.any(RCJ):
            Pout[idx_r[RCJ]] = gas_cj.P;  Tout[idx_r[RCJ]] = gas_cj.T;  Uout[idx_r[RCJ]] = u2
        if np.any(Rfresh):
            Pout[idx_r[Rfresh]] = P100;  Tout[idx_r[Rfresh]] = T100;  Uout[idx_r[Rfresh]] = 0.0

        # overwrite with transmitted reflected C+ (if arrived)
        res = propagate_reflected_into_products(
            x_centered[right_mask], t_final=t,
            prod_iso=prod_iso, u_star=u_star, U_CJ=U_CJ,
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

    print(f'contact surface at: {x_contact_plot}')

    xt_info = {
        "t_end": t, "a4": a4, "a4_star_He": a4_star, "u_star": u_star,
        "t_hist": t_hist_full, "uC_hist": uC_hist_full,
        "t_lead": t_lead_vec, "x_lead": x_lead_vec,
        "point4": (found4, t4, x4),
        "catchup": (tau_front, x_front_at_tau),
        "lead_diag": lead_diag, "P_star": P_star, "T_star": T_star, "tail_diag": tail_diag,
    }
    return x, Pout, Tout, Uout, x_contact_plot, x_cplus_rightmost_plot, xt_info
