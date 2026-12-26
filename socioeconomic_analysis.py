"""
Socio-economic evaluation of the three final bids (real 2026 DKK, discounted at the social discount rate)

Benefits (society):
  * CO2 benefit      = net avoided tCO2 x social cost of carbon
                       net avoided tCO2 = grid-delivered MWh x (emission factor of displaced gas - wind lifecycle emissions)
  * avoided fuel/generation cost = grid-delivered MWh x avoided cost of gas generation (Gas LRMC)
  * hydrogen value (Auction 3)   = kg H2 x sale price (proxy for its value)
Costs (resource costs only: no taxes, no state payments, no financing, no community fund / co-ownership, no guarantee fee):
  * CAPEX + O&M + decommissioning (+ electrolyser replacements and environmental measures in Auction 3)
Socio-economic NPV = PV(benefits) - PV(resource costs)

CHECK: the Gas LRMC may already contain CO2 and capital costs. 'CO2 only' therefore shows the result without avoided fuel
(conservative, no double counting). Prices are treated as real 2026.
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from dataclasses import replace

import auction_1_cfd as a1
import auction_2 as a2
import auction_3 as a3

YEARS = a2.YEARS


def evaluate(m, p, grid_mwh, h2_real=None, fund=None, sdr=0.035, ef=0.36, lca=0.010, scc=1500.0, fuel=(1443.888-270), label=""):
    """m: model object with idx, capex, pg, fopex, vopex50, decom; grid_mwh: P50 MWh delivered to the grid per year."""
    df = 1 / (1 + sdr) ** (YEARS - p.base)
    capex_core = m.capex - m.pg                                     # nominal (indexed if index_capex), excl. guarantee fee
    fopex = m.fopex - (fund if fund is not None else 0.0)           # community fund is a transfer
    cost_real = (capex_core + fopex + m.vopex50 + m.decom) / m.idx  # decom includes electrolyser replacements (Auction 3)
    tco2 = grid_mwh * (ef - lca)
    ben_co2 = (tco2 * scc / 1e6 * df).sum()
    ben_fuel = (grid_mwh * fuel / 1e6 * df).sum()
    ben_h2 = (h2_real * df).sum() if h2_real is not None else 0.0
    pv_cost = (cost_real * df).sum()
    pv_t = (tco2 * df).sum()
    return dict(auction=label, net_avoided_mt=tco2.sum() / 1e6, co2_benefit_bn=ben_co2 / 1000, fuel_benefit_bn=ben_fuel / 1000,
                h2_value_bn=ben_h2 / 1000, benefits_bn=(ben_co2 + ben_fuel + ben_h2) / 1000, resource_cost_bn=pv_cost / 1000,
                socio_npv_bn=(ben_co2 + ben_fuel + ben_h2 - pv_cost) / 1000,
                socio_npv_co2_only_bn=(ben_co2 + ben_h2 - pv_cost) / 1000,
                resource_cost_per_t=pv_cost * 1e6 / pv_t if pv_t else np.nan)


def final_cases():
    out = {}
    # Auction 1: 85 WTG, CfD 800 MW
    p1 = a1.Params(cap_mw=1190.0, cfd_mw=800.0); m1 = a1.Model(p1)
    out["Auction 1"] = (m1, p1, m1.mwh50, None, None)
    # Auction 2: 85 WTG, PPA
    p2 = a2.Params2(n_turb=85); m2 = a2.ModelAuction2(p2)
    out["Auction 2"] = (m2, p2, m2.mwh50_cfd + m2.mwh50_ppa, None, None)
    # Auction 3: final package
    b = a3.Params3(); ranking, steel, _, _ = a3.env_ranking(b)
    p3 = a3.make_params(b, 200, 5, 35000, 0.05, ranking, steel, lvl=2); m3 = a3.ModelAuction3(p3)
    fund = ((YEARS >= p3.capex_start) & (YEARS < p3.capex_start + p3.fund_years)) * p3.fund_dkk_mw_yr * p3.tot_cap_mw / 1e6
    h2_real = m3.mwh50_cfd * (p3.elec_mw / p3.cfd_mw) * 1000.0 / p3.elec_eff_kwh_kg * p3.h2_price_dkk_kg / 1e6
    out["Auction 3"] = (m3, p3, m3.mwh50_cfd + m3.mwh50_ppa, h2_real, fund)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    rows, sens = [], []
    for name, (m, p, mwh, h2, fund) in final_cases().items():
        rows.append(evaluate(m, p, mwh, h2, fund, label=name))
        for sc, kw in (("low", dict(ef=0.33, scc=1000.0, fuel=1000.0)), ("high", dict(ef=0.495, scc=2000.0, fuel=1900.0))):
            r = evaluate(m, p, mwh, h2, fund, label=name, **kw); r["scenario"] = sc; sens.append(r)
    df = pd.DataFrame(rows)
    print("=== Socio-economic evaluation, base scenario (SDR 3.5%, bn DKK real 2026 unless stated) ===")
    print(df.round(2).to_string(index=False))
    s = pd.DataFrame(sens)[["auction", "scenario", "net_avoided_mt", "benefits_bn", "resource_cost_bn", "socio_npv_bn"]]
    print("\n=== Sensitivity: low / high emission scenario (placeholders for ef, social cost of carbon and avoided cost) ===")
    print(s.round(2).to_string(index=False))
    df.to_csv("socio_economic_results.csv", index=False)
