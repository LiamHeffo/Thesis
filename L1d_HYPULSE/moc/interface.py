# moc/interface.py
import numpy as np
from moc.numerics import cumtrapz_np

def contact_position(t, u_star, t_hist=None, uC_hist=None):
    """u* t before reflection; otherwise ∫u_c dt from history."""
    if t_hist is None or uC_hist is None:
        return u_star * t
    return float(cumtrapz_np(uC_hist, t_hist, initial=0.0)[-1])

def reflected_front_at_contact(t_lead, x_lead, s_tail, u_star, a4_star_He,
                               t_contact, uC_t):
    """
    Find:
      - t4, x4: first crossing of front with trailing C-  (x_lead = s_tail t),
      - tau_front: when the helium front (moving at u*+a4*) meets the contact.
    """
    t_lead = np.asarray(t_lead); x_lead = np.asarray(x_lead)
    t_contact = np.asarray(t_contact); uC_t = np.asarray(uC_t)

    # Point 4
    diff = x_lead - s_tail*t_lead
    k = np.where((diff[:-1] < 0.0) & (diff[1:] >= 0.0))[0]
    if k.size == 0:
        return (False, None, None, None, None)
    k = int(k[0])
    t0, t1 = t_lead[k], t_lead[k+1]; d0, d1 = diff[k], diff[k+1]
    alpha = -d0/((d1-d0)+1e-30)
    t4 = t0 + alpha*(t1 - t0)
    x4 = x_lead[k] + alpha*(x_lead[k+1] - x_lead[k])

    # Contact & He-front
    c_front_He = u_star + a4_star_He
    x_front_on_tc = x4 + c_front_He*(t_contact - t4)
    x_front_on_tc[t_contact < t4] = -1e99
    x_c_hist = cumtrapz_np(uC_t, t_contact, initial=0.0)

    diff2 = x_front_on_tc - x_c_hist
    k2 = np.where((diff2[:-1] < 0.0) & (diff2[1:] >= 0.0))[0]
    if k2.size == 0:
        return (False, None, None, float(t4), float(x4))
    k2 = int(k2[0])
    t0, t1 = t_contact[k2], t_contact[k2+1]
    d0, d1 = diff2[k2], diff2[k2+1]
    beta = -d0/((d1-d0) + 1e-30)
    tau_front = t0 + beta*(t1 - t0)
    x_c_at_front = x_c_hist[k2] + beta*(x_c_hist[k2+1]-x_c_hist[k2])
    return (True, float(tau_front), float(x_c_at_front), float(t4), float(x4))

def propagate_reflected_into_products(x_grid, t_final, *,
                                      prod_iso, u_star, U_CJ,
                                      t_contact, uC_t, pC_t,
                                      t_lead, x_lead, s_tail, a4_star_He,
                                      eps=1e-12):
    """
    Map the transmitted reflected C+ over the products side at the snapshot.
    """
    xR = np.asarray(x_grid)

    arrived, tau_front, x_c_front, t4, x4 = reflected_front_at_contact(
        t_lead, x_lead, s_tail, u_star, a4_star_He, t_contact, uC_t
    )
    if (not arrived) or (t_final <= tau_front + 1e-15):
        return None

    x_c_hist  = cumtrapz_np(uC_t, t_contact, initial=0.0)
    x_c_final = float(np.interp(t_final, t_contact, x_c_hist))
    u_c_final = float(np.interp(t_final, t_contact, uC_t))
    p_c_final = float(np.interp(t_final, t_contact, pC_t))

    mask_hist = (t_contact >= tau_front) & (t_contact <= t_final)
    tau     = t_contact[mask_hist]
    uc_tau  = uC_t[mask_hist]
    pc_tau  = pC_t[mask_hist]
    xc_tau  = x_c_hist[mask_hist]

    Jp_tau  = uc_tau + prod_iso.phi_of_P(np.clip(pc_tau, prod_iso.P.min(), prod_iso.P.max()))
    phi_tau = 0.5*(Jp_tau - u_star)
    P_tau   = prod_iso.P_of_phi(phi_tau)
    a_tau   = prod_iso.a_of_P(P_tau)
    u_tau   = 0.5*(Jp_tau + u_star)
    c_tau   = u_tau + a_tau

    x_end   = xc_tau + c_tau*(t_final - tau)
    x_shock = U_CJ * t_final
    x_end   = np.minimum(x_end, x_shock - 1e-12)

    order   = np.argsort(x_end)
    x_map   = np.maximum.accumulate(x_end[order])
    tau_map = tau[order]
    Jp_map  = Jp_tau[order]

    region_mask = (xR >= x_c_final - eps) & (xR <= x_map[-1] + eps)
    if not np.any(region_mask):
        return None

    tau_x = np.interp(xR[region_mask], x_map,  tau_map)
    Jp_x  = np.interp(tau_x,          tau_map, Jp_map)

    phi_x = 0.5*(Jp_x - u_star)
    P_x   = prod_iso.P_of_phi(phi_x)
    T_x   = prod_iso.T_of_P(P_x)
    u_x   = 0.5*(Jp_x + u_star)

    P_x[0] = p_c_final; u_x[0] = u_c_final; T_x[0] = prod_iso.T_of_P(P_x[0])

    # front location at the snapshot
    Jp_front  = float( uc_tau[0] + prod_iso.phi_of_P(pc_tau[0]) )
    c_front   = float( 0.5*(Jp_front + u_star) + prod_iso.a_of_P(prod_iso.P_of_phi(0.5*(Jp_front-u_star))) )
    x_front   = float(x_c_front + c_front*(t_final - tau_front))
    x_front   = min(x_front, x_shock - 1e-12)

    return region_mask, P_x, T_x, u_x, x_c_final, x_front
