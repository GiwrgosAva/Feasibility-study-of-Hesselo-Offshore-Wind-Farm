"""
Auction 3 - Multi-criteria CfD auction (builds on auction_2.py)
(money in m DKK unless stated)

Structure of the bid
  * CfD on the minimum capacity (800 MW), 20 years, flat nominal strike  -> as Auction 1, no support cap
  * Overplanting is NOT remunerated by the CfD:
        - E MW of it is "paired" with an electrolyser (hybrid points), the energy goes to H2
        - any remaining overplanting is sold merchant (spot x capture)
  * Environmental measures, community fund and community co-ownership add costs and earn points

Score (100 points):  price 30 | environmental 30 | hybrid 20 | social 20   (see guidelines 2.3)
The optimiser looks for the combination of choices with the highest TOTAL score, where every
choice raises the cost -> raises the required strike -> lowers the price score.
"""
import math
from dataclasses import dataclass, replace
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize as opt

from auction_2 import Params2, ModelAuction2, tax_cf, irr, YEARS, EMISSION_SCENARIOS, _root

# ---------------------------------------------------------------------
# DATA FROM THE RESEARCH SHEET  (items marked RESEARCH are still missing / placeholders)
# ---------------------------------------------------------------------
EUR_DKK = 7.46                      # assumption 3 in the sheet
USD_DKK = 6.66                      # implied by the Gas LRMC conversion in the sheet (1443.888 / 216.8)

# Electrolyser CAPEX, EUR/kW, 2025 (sheet). Treated as real 2026 (assumption: inflation and tech progress cancel)
ELEC_CAPEX_EUR_KW = {
    "PEMEC OFFSHORE": 3859,      # DEA
}

# Competitors' strike range for the price score. UNKNOWN until all groups have submitted -> ASSUMPTION,
# always shown as a sensitivity (see rescoring table in __main__)
COMP_LO = 550.0                     # ASSUMPTION: lowest strike among the other groups (nominal DKK/MWh)
COMP_HI = 900.0                     # ASSUMPTION: highest strike among the other groups

PTS_PRICE, PTS_ENV, PTS_HYBRID, PTS_SOCIAL = 30.0, 30.0, 20.0, 20.0
ENV_OPTIONS = ("blades", "steel", "noise", "marine", "other")   # each = 20% of the 30 env points = 6 pts
ELEC_STEP_MW = 50.0                 # each 50 MWe = 25% of hybrid points
FUND_STEP = 7000.0                  # DKK/MW/yr, each step = 10% of social points (max 35,000)
OWN_STEP = 0.005                    # each 0.5% co-ownership = 5% of social points (max 5%)


@dataclass(frozen=True)
class Params3(Params2):
    # ---- structure ----
    cfd_mw: float = 800.0
    wind_lca: float = 0.010       # 14.5 kgCO2/MWh (sheet)
    # ---- hybrid operation (electrolyser) ----
    elec_mw: float = 0.0            # electrolyser input capacity (decision variable, multiples of 50)
    # --- electrolyser economics ---
    # No electricity cost: the power is our own. The cost of that power is the spot revenue we do NOT earn on the
    # energy sent to the electrolyser (already in the model, because only CfD + merchant MWh earn revenue).
    elec_capex_mode: str = "direct"     # "direct": base x (1+uplift) | "lcoh": from h2_capex_eur_kg | "table": ELEC_CAPEX_EUR_KW
    elec_capex_base_eur_kw: float = 1700   # EUR/kW large-scale electrolyser (group's sources)
    elec_offshore_uplift: float = 0      # +127% for offshore installation 
    elec_capex_years: int = 2           # CAPEX paid in the LAST n construction years (needed only from COD); 6 = spread evenly
    elec_om_pct: float = 0.025           # RESEARCH: non-electricity O&M (staff, maintenance, water, insurance), % of CAPEX p.a. real; 0 = none
    elec_degradation: float = 0.01
    elec_life: int = 10                 # years; system is replaced every elec_life years (2 replacements in a 25-yr life)
    elec_repl_pct: float = 0.5         # replacement cost as share of the initial electrolyser CAPEX (real, no cost decline)
    h2_price_dkk_kg: float = 40.0       # H2 SALE price, DKK/kg, real 2026 (group's source; ~5.4 EUR/kg)
    elec_eff_kwh_kg: float = 66.5       # RESEARCH: electrical consumption kWh/kg H2 (system level)
    # only for the cross-check modes:
    h2_capex_eur_kg: float = 2.42       # CAPEX component of LCOH Denmark (European Hydrogen Observatory), "lcoh" mode
    elec_type: str = "PEMEC OFFSHORE"   # "table" mode
    eur_dkk: float = EUR_DKK
    usd_dkk: float = USD_DKK
    # ---- environmental investments ----
    env_blades: bool = False
    steel_mode: str = "none"        # "none" | "green" | "dac"  (guidelines: green steel OR full CO2 compensation by DAC)
    env_noise: bool = False
    env_marine: bool = False
    env_other: bool = False
    blades_cost_mdkk: float = 0.0   # RESEARCH: extra cost of recyclable blades (sheet: Siemens RecyclableBlade, no cost given)
    steel_t_per_mw: float = 230.0   # RESEARCH: total steel (tower + foundation + TP) in t per MW installed
    green_share: float = 0.51       # "majority of steel" -> just above 50%
    green_steel_usd_t: float = 810.0    # sheet (CO2 price set to 0 to avoid double counting avoided emissions)
    ng_steel_usd_t: float = 680.0       # sheet
    dac_usd_t: float = 600.0        # sheet: 500 technology + 100 additional
    noise_cost_meur: float = 20.0   # sheet. CHECK what the "15% of CAPEX" next to it refers to
    marine_cost_mdkk: float = 100.0 # RESEARCH: protection of other marine life (placeholder)
    other_capex_usd: float = 150000.0   # bird-protection equipment CAPEX, USD (group's source); assumed for the whole park
    other_opex_usd_yr: float = 8000.0   # bird-protection equipment OPEX, USD per year (real 2026)
    # ---- social ----
    fund_dkk_mw_yr: float = 0.0     # community fund, DKK per installed MW per year (0-35,000), nominal, 6 years
    fund_years: int = 6             # starting with project investment (2026-2031)
    own_share: float = 0.0          # free co-ownership given to coastal community (0-5%)

    # ---------- derived ----------
    @property
    def ppa_mw(self) -> float:      # no PPA in Auction 3 (overplanting is merchant / hydrogen)
        return 0.0

    @property
    def merchant_mw(self) -> float:
        return max(0.0, self.tot_cap_mw - self.cfd_mw - self.elec_mw)

    @property
    def elec_capex_eur_kw(self) -> float:
        """Electrolyser CAPEX in EUR/kW. 'lcoh' mode inverts the annualised CAPEX component of the LCOH:
        CAPEX/kW = (EUR/kg capex) x (kg per kW per year at the park's CF) / CRF(WACC, electrolyser life)."""
        if self.elec_capex_mode == "table":
            return ELEC_CAPEX_EUR_KW[self.elec_type]
        if self.elec_capex_mode == "direct":
            return self.elec_capex_base_eur_kw * (1.0 + self.elec_offshore_uplift)
        kg_per_kw_yr = self.hrs * self.cf_eff * self.prod_mult / self.elec_eff_kwh_kg
        crf = self.wacc / (1.0 - (1.0 + self.wacc) ** -self.elec_life)
        return self.h2_capex_eur_kg * kg_per_kw_yr / crf

    @property
    def elec_capex_real(self) -> float:
        return self.elec_mw * 1000.0 * self.elec_capex_eur_kw * self.eur_dkk / 1e6

    @property
    def h2_kg_per_year(self) -> float:
        return self.elec_mw * self.hrs * self.cf_eff * self.prod_mult * 1000.0 / self.elec_eff_kwh_kg

    @property
    def green_steel_cost_real(self) -> float:
        return (self.steel_t_per_mw * self.tot_cap_mw * self.green_share
                * (self.green_steel_usd_t - self.ng_steel_usd_t) * self.usd_dkk / 1e6)

    @property
    def dac_annual_real(self) -> float:
        """Annual cost of compensating the lifecycle emissions of ALL generation (m DKK real/yr)."""
        mwh = self.tot_cap_mw * self.hrs * self.cf_eff * self.prod_mult
        return mwh * self.wind_lca * self.dac_usd_t * self.usd_dkk / 1e6

    @property
    def noise_cost_real(self) -> float:
        return self.noise_cost_meur * self.eur_dkk

    @property
    def other_cost_real(self) -> float:
        return self.other_capex_usd * self.usd_dkk / 1e6          # m DKK

    @property
    def other_opex_real(self) -> float:
        return self.other_opex_usd_yr * self.usd_dkk / 1e6        # m DKK per year

    @property
    def extra_capex_real(self) -> float:
        c = self.elec_capex_real
        if self.env_blades: c += self.blades_cost_mdkk
        if self.steel_mode == "green": c += self.green_steel_cost_real
        if self.env_noise: c += self.noise_cost_real
        if self.env_marine: c += self.marine_cost_mdkk
        if self.env_other: c += self.other_cost_real
        return c

    @property
    def capex_real_total(self) -> float:
        return super().capex_real_total + self.extra_capex_real


def n_for(p, E, n_extra=0):
    """Smallest whole number of turbines with >= cfd_mw + E MW (overplanting >= electrolyser MW)."""
    n = math.ceil((p.cfd_mw + E) / p.turb_mw - 1e-9)
    return max(n, math.ceil(p.cfd_mw / p.turb_mw - 1e-9)) + n_extra


class ModelAuction3(ModelAuction2):
    def __init__(self, p: Params3):
        assert p.tot_cap_mw - p.cfd_mw >= p.elec_mw - 1e-6, "Overplanting smaller than electrolyser"
        super().__init__(p)
        y = YEARS
        # reuse the "PPA" slot for merchant (non-CfD, non-electrolyser) energy
        self.mwh50_ppa = self.f_op * p.merchant_mw * p.hrs * p.cf_eff * p.prod_mult
        self.mwh75_ppa = self.mwh50_ppa * self.pfac
        # variable O&M applies to ALL wind generation (CfD + merchant + electrolyser energy)
        total50 = self.f_op * p.tot_cap_mw * p.hrs * p.cf_eff * p.prod_mult
        self.vopex50 = total50 * p.vom * p.opex_mult * self.idx / 1e6
        self.vopex75 = total50 * self.pfac * p.vom * p.opex_mult * self.idx / 1e6
        extra = np.zeros(len(y))
        extra += self.f_op * p.elec_om_pct * p.elec_capex_real * p.opex_mult * self.idx   # electrolyser O&M
        if p.env_other:
            extra += self.f_op * p.other_opex_real * p.opex_mult * self.idx           # bird-protection O&M
        if p.steel_mode == "dac":
            extra += self.f_op * p.dac_annual_real * self.idx
        fund_flag = ((y >= p.capex_start) & (y < p.capex_start + p.fund_years)).astype(float)
        extra += fund_flag * p.fund_dkk_mw_yr * p.tot_cap_mw / 1e6        # nominal, tax-deductible
        self.fopex = self.fopex + extra
        # electrolyser replacements every elec_life years inside the operating period (2042 and 2052 for COD 2032).
        # Booked in the `decom` array: expensed when paid (tax-deductible) and deducted from CFADS, i.e. lenders
        # see them in the DSCR. Real cost x inflation index.
        self.repl = np.zeros(len(y))
        j = 1
        while p.cod + j * p.elec_life < p.cod + p.life:
            yr = p.cod + j * p.elec_life
            self.repl[y == yr] = p.elec_repl_pct * p.elec_capex_real * self.idx[y == yr]
            j += 1
        self.decom = self.decom + self.repl
        self.extra_opex = extra

    def capex_real_profile(self):
        """Wind farm CAPEX spread over all construction years; electrolyser CAPEX only in the last
        `elec_capex_years` construction years."""
        p = self.p
        rest = self.f_con * (p.capex_real_total - p.elec_capex_real) * p.capex_mult / self.nconstr
        n = max(1, min(p.elec_capex_years, self.nconstr))
        last = ((YEARS >= p.cod - n) & (YEARS < p.cod)).astype(float)
        return rest + last * p.elec_capex_real * p.capex_mult / n

    def sculpt_sched(self, e75, k):
        """Same as the base class, but the tax-loss carry-forward starts with the losses of the construction years
        (e.g. the community fund paid before COD), so the debt schedule and the CFADS use the same tax."""
        p = self.p
        b = self.debt_cod
        loss = float(sum(max(0.0, -e75[i]) for i in range(len(YEARS)) if YEARS[i] < p.cod))
        I, D = np.zeros(len(YEARS)), np.zeros(len(YEARS))
        for i in range(len(YEARS)):
            if self.f_rep[i]:
                I[i] = b * p.ro
                ti = e75[i] - self.dep_l[i] - I[i] - self.decom[i]
                if ti <= 0:
                    loss += -ti
                    t = 0.0
                else:
                    u = min(loss, ti if ti <= p.thr else p.thr + p.lim * (ti - p.thr))
                    loss -= u
                    t = (ti - u) * p.tax
                D[i] = (e75[i] - t - self.decom[i]) / k
                b -= (D[i] - I[i])
        return I, D, b

    def revenue(self, strike, mwh_cfd, mwh_merch):
        p = self.p
        n = len(YEARS)
        rev, pay, payr = np.zeros(n), np.zeros(n), np.zeros(n)
        h2_ratio = p.elec_mw / p.cfd_mw
        kg_per_mwh = 1000.0 / p.elec_eff_kwh_kg
        for i in range(n):
            if self.f_op[i] == 0:
                continue
            pm = 0.0
            if self.f_cfd[i]:
                pm = (strike - self.spot[i]) * mwh_cfd[i] / 1e6
                payr[i] = pm / self.idx[i]
            pay[i] = pm
            r = p.capture * self.spot[i] * mwh_cfd[i] / 1e6 + pm                       # CfD part
            r += p.capture * self.spot[i] * mwh_merch[i] / 1e6                         # merchant overplanting
            h2_mwh = mwh_cfd[i] * h2_ratio

            # Electrolyser degradation (resets after replacement)
            age = int(YEARS[i] - p.cod) % p.elec_life
            degradation_factor = (1 - p.elec_degradation) ** age

            h2_production = h2_mwh * kg_per_mwh * degradation_factor

            r += h2_production * p.h2_price_dkk_kg * self.idx[i] / 1e6
            rev[i] = r
        return rev, pay, payr

    # developer's share of cash flows: community co-ownership is a free carried interest from COD
    def _dev_share(self):
        return np.where(YEARS >= self.p.cod, 1.0 - self.p.own_share, 1.0)

    def fcf(self, strike):
        rev, _, _ = self.revenue(strike, self.mwh50_cfd, self.mwh50_ppa)
        e = rev - self.fopex - self.vopex50
        tax = tax_cf(self.p, e - self.dep_u - self.decom)
        return (e - tax - self.decom) * self._dev_share() - self.capex

    def equity_cf(self, strike):
        b = self.bank(strike)
        return (b['cfads'] - b['D']) * self._dev_share() - self.capex * (1 - self.p.debt)


def solve_auction3(p: Params3, full=False):
    m = ModelAuction3(p)
    hi = 4000.0
    s_npv = opt.brentq(m.npv, 10.0, hi) if m.npv(10.0) * m.npv(hi) < 0 else np.nan
    s_dscr = opt.brentq(lambda s: m.min_dscr(s) - p.dscr_min, 10.0, hi)
    # return hurdles (developer's cash flows, i.e. after the co-ownership given away)
    s_pirr = _root(lambda s: m.npv_rate(s, p.target_proj_irr), hi=hi) if p.target_proj_irr > 0 else np.nan
    s_eirr = _root(lambda s: m.eq_npv(s, p.target_eq_irr), lo=s_dscr, hi=hi) if p.target_eq_irr > 0 else np.nan
    cands = {'NPV': s_npv, 'DSCR': s_dscr, 'PROJ_IRR': s_pirr, 'EQ_IRR': s_eirr}
    valid = {k: v for k, v in cands.items() if not np.isnan(v)}
    binding = max(valid, key=valid.get)
    bid = float(valid[binding])
    out = dict(cfd_bid=bid, binding=binding,
               strike_npv=s_npv, strike_dscr=s_dscr, strike_proj_irr=s_pirr, strike_eq_irr=s_eirr,
               support_bn=m.support(bid)['net_real_bn'],
               capex_real_bn=p.capex_real_total * p.capex_mult / 1000,
               extra_capex_mdkk=p.extra_capex_real)
    if full:
        b = m.bank(bid)
        out.update(elec_capex_eur_kw=p.elec_capex_eur_kw, n_repl=int((m.repl > 0).sum()),
                   repl_total_mdkk=float(m.repl.sum()),
                   min_dscr=float(np.nanmin(b['dscr'])),
                   project_irr=irr(list(m.fcf(bid))), equity_irr=irr(list(m.eq_cf(bid))),
                   equity_irr_p75=irr(list(m.equity_cf(bid))), equity_irr_p50=irr(list(m.equity_cf50(bid))),
                   project_npv=m.npv(bid))
        for s in EMISSION_SCENARIOS:
            e = m.emissions(s)
            out[f"co2_mt_{s}"] = e["mt_total"]
            out[f"co2_ben_pv_{s}"] = e["ben_total_pv"]
            out[f"support_per_t_{s}"] = out["support_bn"] * 1e9 / e["tco2_total"]
    return out


# ---------------------------------------------------------------------
# SCORING
# ---------------------------------------------------------------------
def score_df(df, comp_lo=COMP_LO, comp_hi=COMP_HI):
    """Points for every row of the results table. We are part of the ranking: if our strike is below
    comp_lo we are the lowest bid (30 pts); if above comp_hi we are the highest (0 pts)."""
    d = df.copy()
    lo = np.minimum(comp_lo, d.cfd_bid)
    hi = np.maximum(comp_hi, d.cfd_bid)
    span = np.where(hi > lo, hi - lo, 1.0)
    d["pts_price"] = PTS_PRICE * (hi - d.cfd_bid) / span
    d["pts_env"] = PTS_ENV * 0.20 * d.k_env
    d["pts_hybrid"] = PTS_HYBRID * np.minimum(1.0, 0.25 * np.floor(d.elec_mw / ELEC_STEP_MW + 1e-9))
    d["pts_social"] = PTS_SOCIAL * np.minimum(1.0, 0.10 * np.floor(d.fund / FUND_STEP + 1e-9)
                                                    + 0.05 * np.floor(d.own / OWN_STEP + 1e-9))
    d["pts_total"] = d.pts_price + d.pts_env + d.pts_hybrid + d.pts_social
    return d


# ---------------------------------------------------------------------
# DECISION SPACE
# ---------------------------------------------------------------------
def env_ranking(base):
    """Rank the env options by cost (cheapest first). All give the same 6 points, so for k options the
    cheapest k are optimal. Steel option: whichever of green steel / DAC is cheaper."""
    p = replace(base, n_turb=n_for(base, 100))
    green, dac = p.green_steel_cost_real, p.dac_annual_real * p.life
    steel_choice = "green" if green <= dac else "dac"
    cost = dict(blades=p.blades_cost_mdkk, steel=min(green, dac), noise=p.noise_cost_real,
                marine=p.marine_cost_mdkk, other=p.other_cost_real + p.other_opex_real * p.life)
    ranking = sorted(ENV_OPTIONS, key=lambda k: cost[k])
    return ranking, steel_choice, cost, dict(green_steel=green, dac_total=dac)


def n_extra_for(base, E, lvl):
    """Extra turbines beyond the electrolyser-paired capacity, sold at spot (capture x price):
    lvl 0 = none, 1 = half of the room left under the grid limit, 2 = all of it (grid limit 1,200 MW)."""
    avail = max(0, int(math.floor(base.grid_mw / base.turb_mw + 1e-9)) - n_for(base, E))
    return {0: 0, 1: int(math.ceil(avail / 2)), 2: avail}[lvl]


def make_params(base, E, k, fund, own, ranking, steel_choice, lvl=0, **kw):
    on = set(ranking[:k])
    return replace(base, n_turb=n_for(base, E, n_extra_for(base, E, lvl)), elec_mw=float(E),
                   env_blades="blades" in on, steel_mode=steel_choice if "steel" in on else "none",
                   env_noise="noise" in on, env_marine="marine" in on, env_other="other" in on,
                   fund_dkk_mw_yr=float(fund), own_share=float(own), **kw)


def _worker(args):
    E, k, fund, own, lvl, base, ranking, steel_choice = args
    p = make_params(base, E, k, fund, own, ranking, steel_choice, lvl=lvl)
    try:
        r = solve_auction3(p)
        r["err"] = ""
    except Exception as ex:
        r = dict(cfd_bid=np.nan, binding='ERR', support_bn=np.nan, capex_real_bn=np.nan,
                 extra_capex_mdkk=np.nan, err=repr(ex)[:80])
    r.update(elec_mw=float(E), k_env=k, fund=float(fund), own=float(own), extra_lvl=lvl,
             n_extra=p.n_turb - n_for(base, E),
             n_turb=p.n_turb, tot_mw=p.tot_cap_mw, merchant_mw=p.merchant_mw)
    return r


def run_grid(base, E_list, k_list, fund_list, own_list, ranking, steel_choice, lvl_list=(0, 1, 2)):
    jobs = [(E, k, f, o, lv, base, ranking, steel_choice)
            for E in E_list for k in k_list for f in fund_list for o in own_list for lv in lvl_list]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(_worker, jobs, chunksize=8))
    return pd.DataFrame(rows)


def describe(base, row, ranking, steel_choice):
    on = ranking[:int(row.k_env)]
    steel = f"steel via {steel_choice}" if "steel" in on else "no steel measure"
    return (f"{int(row.n_turb)} WTG = {row.tot_mw:.0f} MW (CfD {base.cfd_mw:.0f} MW | electrolyser {row.elec_mw:.0f} MW "
            f"| merchant {row.merchant_mw:.0f} MW) | env: {', '.join(o for o in on if o != 'steel')}"
            f"{' + ' + steel if 'steel' in on else ''} | fund {row.fund:,.0f} DKK/MW/yr | co-ownership {row.own*100:.1f}%")


def marginal_table(d, best):
    """Effect of removing ONE step of each decision from the best bid."""
    steps = dict(elec_mw=ELEC_STEP_MW, k_env=1, fund=FUND_STEP, own=OWN_STEP)
    rows = []
    for col, st in steps.items():
        if best[col] <= 1e-9:
            continue
        cond = (d.extra_lvl == best.extra_lvl).to_numpy().copy()
        for c in steps:
            tgt = best[c] - (st if c == col else 0.0)
            cond &= np.isclose(d[c], tgt)
        nb = d[cond]
        if nb.empty:
            continue
        nb = nb.iloc[0]
        rows.append(dict(removed_step=f"{col} -{st:g}",
                         d_strike=best.cfd_bid - nb.cfd_bid,                 # strike saved by NOT taking the step
                         d_price_pts=best.pts_price - nb.pts_price,
                         d_other_pts=(best.pts_total - best.pts_price) - (nb.pts_total - nb.pts_price),
                         d_total_pts=best.pts_total - nb.pts_total))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    base = Params3()

    # ---------------- reference: minimum bid, no extras ----------------
    p0 = make_params(base, 0, 0, 0, 0, [], "none")
    ref = solve_auction3(p0, full=True)
    print("=== REFERENCE: 58 WTG, CfD 800 MW, no hybrid / env / social ===")
    print(f"strike {ref['cfd_bid']:.1f} DKK/MWh | binding {ref['binding']} | equity IRR {ref['equity_irr']:.2%} "
          f"| support {ref['support_bn']:.2f} bn DKK real\n")

    lc0 = ModelAuction3(p0).lcoe()
    print(f"LCOE of the 58-WTG wind farm: {lc0['nominal']:.0f} DKK/MWh nominal-levelised | {lc0['real']:.0f} DKK/MWh real 2026")
    ranking, steel_choice, ecost, steel_cmp = env_ranking(base)
    print("Env options by cost (m DKK):", {k: round(ecost[k], 1) for k in ranking})
    print(f"Steel: green steel {steel_cmp['green_steel']:.0f} vs DAC {steel_cmp['dac_total']:.0f} m DKK -> {steel_choice}\n")

    # ---------------- grid over all decisions ----------------
    E_list = [0, 50, 100, 150, 200]
    k_list = list(range(0, len(ENV_OPTIONS) + 1))
    fund_list = [FUND_STEP * i for i in range(0, 6)]
    own_list = [OWN_STEP * i for i in range(0, 11)]
    df = run_grid(base, E_list, k_list, fund_list, own_list, ranking, steel_choice)
    nerr = (df.binding == "ERR").sum()
    print(f"Evaluated {len(df)} bids, {nerr} solver errors")
    if nerr:
        print(df[df.binding == "ERR"][["elec_mw", "k_env", "fund", "own", "err"]].head().to_string(index=False))
    df.to_csv("auction3_grid_results.csv", index=False)

    d = score_df(df.dropna(subset=["cfd_bid"]))
    best = d.sort_values(["pts_total", "cfd_bid"], ascending=[False, True]).iloc[0]
    print(f"\n=== BEST BID (competitors' strikes assumed {COMP_LO:.0f}-{COMP_HI:.0f}) ===")
    print(describe(base, best, ranking, steel_choice))
    print(f"strike {best.cfd_bid:.1f} DKK/MWh ({best.binding}) | net support {best.support_bn:.2f} bn DKK real")
    print(f"points: price {best.pts_price:.1f}/30 | env {best.pts_env:.1f}/30 | hybrid {best.pts_hybrid:.1f}/20 "
          f"| social {best.pts_social:.1f}/20 | TOTAL {best.pts_total:.1f}/100")

    lvl = int(best.extra_lvl)
    pb = make_params(base, int(best.elec_mw), int(best.k_env), best.fund, best.own, ranking, steel_choice, lvl=lvl)
    fb = solve_auction3(pb, full=True)
    plain = replace(pb, elec_mw=0.0, env_blades=False, steel_mode="none", env_noise=False, env_marine=False,
                    env_other=False, fund_dkk_mw_yr=0.0, own_share=0.0)
    lcb = ModelAuction3(plain).lcoe()
    print(f"LCOE of the wind farm ({pb.n_turb} WTG, without hybrid / env / social extras): "
          f"{lcb['nominal']:.0f} DKK/MWh nominal-levelised | {lcb['real']:.0f} DKK/MWh real 2026")
    print(f"electrolyser: CAPEX {fb['elec_capex_eur_kw']:.0f} EUR/kW | {fb['n_repl']} replacements totalling "
          f"{fb['repl_total_mdkk']:.0f} m DKK nominal | H2 sale price {pb.h2_price_dkk_kg:.0f} DKK/kg")
    print(f"project IRR {fb['project_irr']:.2%} | equity IRR {fb['equity_irr']:.2%} | min DSCR {fb['min_dscr']:.2f} "
          f"| NPV {fb['project_npv']:.1f} | extra CAPEX {fb['extra_capex_mdkk']:.0f} m DKK")
    for s in EMISSION_SCENARIOS:
        print(f"  CO2 [{s}]: {fb[f'co2_mt_{s}']:.1f} Mt net avoided | benefit PV {fb[f'co2_ben_pv_{s}']/1000:.1f} bn DKK "
              f"| support {fb[f'support_per_t_{s}']:.0f} DKK/tCO2")

    print("\n=== Top 10 combinations ===")
    cols = ["n_turb", "n_extra", "elec_mw", "k_env", "fund", "own", "cfd_bid", "pts_price", "pts_env", "pts_hybrid",
            "pts_social", "pts_total"]
    print(d.sort_values("pts_total", ascending=False).head(10)[cols].round(2).to_string(index=False))

    print("\n=== Marginal analysis: what each step of the best bid is worth ===")
    print(marginal_table(d, best).round(2).to_string(index=False))

    # ---------------- sensitivity 1: competitors' strike range (re-scoring only) ----------------
    rows = []
    for lo in (450, 500, 550, 600, 650):
        for hi in (800, 900, 1000, 1200):
            s = score_df(df.dropna(subset=["cfd_bid"]), lo, hi)
            b = s.sort_values(["pts_total", "cfd_bid"], ascending=[False, True]).iloc[0]
            rows.append(dict(comp_lo=lo, comp_hi=hi, elec_mw=b.elec_mw, k_env=b.k_env, fund=b.fund,
                             own_pct=b.own * 100, strike=b.cfd_bid, total_pts=b.pts_total))
    sens_range = pd.DataFrame(rows)
    print("\n=== Sensitivity: optimal bid vs competitors' strike range ===")
    print(sens_range.round(1).to_string(index=False))
    sens_range.to_csv("auction3_sens_competitor_range.csv", index=False)

    # ---------------- sensitivity 2: electrolyser cost basis x H2 sale price (other choices fixed at best) ----------------
    rows = []
    bases = [("direct 1,700 EUR/kW", dict(elec_capex_mode="direct")), ("LCOH-derived", dict(elec_capex_mode="lcoh"))] + \
            [(f"table: {t}", dict(elec_capex_mode="table", elec_type=t)) for t in ELEC_CAPEX_EUR_KW]
    for label, kw in bases:
        for h2 in (0.0, 20.0, 30.0, 40.0, 50.0):
            for E in E_list:
                p = make_params(base, E, int(best.k_env), best.fund, best.own, ranking, steel_choice, lvl=lvl,
                                h2_price_dkk_kg=h2, **kw)
                r = solve_auction3(p)
                rows.append(dict(electrolyser=label, h2_price=h2, elec_mw=E, strike=r['cfd_bid']))
    sens_h = pd.DataFrame(rows)
    piv = sens_h.pivot_table(index=["electrolyser", "h2_price"], columns="elec_mw", values="strike").round(1)
    print("\n=== Required strike vs electrolyser size (rows: cost basis, H2 sale price DKK/kg) ===")
    print(piv.to_string())
    sens_h.to_csv("auction3_sens_electrolyser.csv", index=False)

    # ---------------- plots ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    sc = ax[0].scatter(d.cfd_bid, d.pts_total, c=d.elec_mw, cmap="viridis", s=8, alpha=.6)
    ax[0].scatter([best.cfd_bid], [best.pts_total], c="red", s=70, marker="*", label="best bid")
    ax[0].set_xlabel("Required CfD strike (DKK/MWh)"); ax[0].set_ylabel("Total points")
    ax[0].grid(alpha=.3); ax[0].legend(); fig.colorbar(sc, ax=ax[0], label="Electrolyser MW")
    top = d.sort_values("pts_total", ascending=False).drop_duplicates(["elec_mw"]).sort_values("elec_mw")
    bottom = np.zeros(len(top))
    for col, lab in [("pts_price", "Price"), ("pts_env", "Environment"), ("pts_hybrid", "Hybrid"), ("pts_social", "Social")]:
        ax[1].bar([f"{int(e)} MW" for e in top.elec_mw], top[col], bottom=bottom, label=lab)
        bottom += top[col].values
    ax[1].set_title("Best bid for each electrolyser size"); ax[1].set_ylabel("Points"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig("auction3_points.png", dpi=200)
    print("\nSaved: auction3_grid_results.csv, auction3_sens_competitor_range.csv, "
          "auction3_sens_electrolyser.csv, auction3_points.png")