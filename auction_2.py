"""
Auction 2 - Hybrid CfD + PPA: discrete turbine count, scaled CAPEX, heatmaps
(money in m DKK unless stated)
"""
from dataclasses import dataclass, replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy.optimize as opt
from scipy.stats import norm
import pandas as pd
import matplotlib
#matplotlib.use("Agg")
import matplotlib.pyplot as plt

YEARS = np.arange(2026, 2057)

# (category, share of CAPEX at reference size, fraction that scales with MW)
# Turbines, foundations, array cables scale with number of turbines.
# Development, electrical (OSS + onshore sub) and export cables are sized for the
# 1200 MW grid connection -> treated as fixed. Change the 3rd column to relax this
# (e.g. 0.3 for electrical = part of the cost grows with capacity).
COST_SPLIT = (
    ("Project development", 0.06, 0.0),
    ("Wind turbines",       0.43, 1.0),
    ("Foundation",          0.19, 1.0),
    ("Electrical parts",    0.21, 0.0),
    ("Export cables",       0.09, 0.0),
    ("Array cables",        0.02, 1.0),
)

# =====================================================================
# AVOIDED EMISSIONS SCENARIOS (socio-economic, NOT part of the private DCF)
# SIMPLIFICATION: one constant value per scenario (the 2026 value, held flat over 2032-2056).
# !!! ALL VALUES BELOW ARE PLACEHOLDERS - replace with researched, referenced data !!!
#
#   ef   : emission factor of the DISPLACED generation, tCO2 per MWh_el
#          -> RESEARCH: fuel factor (kgCO2/MWh fuel) / plant efficiency
#             e.g. 55 kgCO2/GJ x 3.6 = 198 kg/MWh fuel -> CCGT 55% = 0.360, OCGT 40% = 0.495
#   co2  : value of CO2, DKK/tCO2 REAL 2026
#          -> RESEARCH: social cost of carbon (Energistyrelsen / EU Handbook on external costs).
#             If you use the EU ETS price, do NOT add it on top of a gas marginal cost that
#             already includes CO2 (double counting)
#   fuel : avoided VARIABLE cost of the displaced plant EXCLUDING CO2, DKK/MWh_el REAL 2026
#          -> RESEARCH: your Danish gas marginal cost for 2026 minus its CO2 component
#             (set to 0.0 if you cannot separate it = conservative, no double counting)
# =====================================================================
EMISSION_SCENARIOS = {
    "low":  dict(ef=0.330, co2=1200.,  fuel=1200.),     # RESEARCH: clean displaced mix, low carbon value
    "base": dict(ef=0.360, co2=1500.,  fuel=1444.),     # RESEARCH: CCGT displaced
    "high": dict(ef=0.495, co2=1700., fuel=1700.),     # RESEARCH: peaker displaced, high carbon value
}


@dataclass(frozen=True)
class Params2:
    cfd_mw: float = 800.0              # CfD capacity (MW) - fixed
    n_turb: float = 85                 # Number of turbines (decision variable)
    turb_mw: float = 14.0              # SG 14-236 DD
    grid_mw: float = 1200.0
    ppa_price: float = 554.53          # nominal DKK/MWh = midpoint of park LCOE (470.0) and mean spot 2032-41 (639.1); see ppa_benchmarks()
    ppa_years: int = 10
    cf: float = 0.525                  # Assignment requirement (base case)
    cf_drop_max: float = 0.0           # SENSITIVITY ONLY: CF loss (abs.) at n_full vs n_ref (wake/density)
    n_ref: float = 58.0                # turbines at which CF = cf (min. build-out)
    n_full: float = 85.0               # turbines at which the full cf_drop_max applies
    hrs: float = 8760.0
    life: int = 25
    cod: int = 2032
    base: int = 2026
    capex_start: int = 2026
    cfd_years: int = 20
    cv: float = 0.0921                 # production uncertainty sigma = 9.21% (P75 / P90), group's source
    bank_p: float = 0.75
    capex_mw: float = 18.453985   # m DKK/MW, real 2026: DEA 17.8 + onshore substation 0.653985 (group research)
    ref_mw: float = 800.0              # size the CAPEX figure refers to
    cost_split: tuple = COST_SPLIT
    index_capex: bool = True           # True: CAPEX in nominal terms (x inflation index)
    fom_kw: float = 254             # DKK/kW/yr, real 2026 (needs source)
    vom: float = 25.7                  # DKK/MWh, real 2026
    decom_mw: float = 3.009
    infl: float = 0.02
    tax: float = 0.22
    thr: float = 21.83
    lim: float = 0.60
    dep_years: int = 25
    wacc: float = 0.06
    debt: float = 0.70
    rc: float = 0.04
    ro: float = 0.05
    tenor: int = 20
    sculpt: bool = True
    dscr_min: float = 1.2
    # --- return hurdles: the bid is the LARGEST strike among NPV=0, DSCR>=dscr_min and these two (0 = switched off) ---
    target_proj_irr: float = 0.07      # project IRR hurdle = WACC 6% + 1 pp margin
    target_eq_irr: float = 0.10        # equity IRR hurdle 10% (bank-case P75 cash flows, as the Excel)
    eq_irr_case: str = "p75"           # "p75": bank-case cash flows (as the Excel) | "p50": expected-case cash flows
    pg_share: float = 0.05             # performance guarantee = share of total CAPEX (posted during construction)
    pg_fee: float = 0.01               # annual bank fee on the guarantee amount (1% p.a.)
    capture: float = 1.00
    cap_bn: float = np.inf
    r_soc: float = 0.035               # RESEARCH: social discount rate (DEA/Finansministeriet, typically 3-4%)
    wind_lca: float = 0.0145            # RESEARCH: lifecycle emissions of offshore wind, tCO2/MWh (= gCO2/kWh / 1000).
                                       # Look up an LCA for SG 14-236 DD / Vestas / IPCC AR5 / UNECE; typical 8-15 g/kWh
    price_pts: tuple = ((2026, 632.), (2030, 585.), (2035, 467.), (2050, 725.))
    spot_mult: float = 1.0
    prod_mult: float = 1.0
    capex_mult: float = 1.0
    opex_mult: float = 1.0

    @property
    def tot_cap_mw(self) -> float:
        return self.n_turb * self.turb_mw

    @property
    def cf_eff(self) -> float:
        """Park-wide CF; equals p.cf unless cf_drop_max > 0 (linear in turbine count)."""
        frac = np.clip((self.n_turb - self.n_ref) / (self.n_full - self.n_ref), 0.0, 1.0)
        return self.cf - self.cf_drop_max * frac

    @property
    def ppa_mw(self) -> float:
        return max(0.0, round(self.tot_cap_mw - self.cfd_mw, 6))

    @property
    def capex_real_total(self) -> float:
        """Real-2026 CAPEX (m DKK) for the chosen capacity."""
        scale = self.tot_cap_mw / self.ref_mw
        ref_total = self.capex_mw * self.ref_mw
        return ref_total * sum(s * ((1 - v) + v * scale) for _, s, v in self.cost_split)


def tax_cf(p, taxable):
    loss, out = 0.0, np.zeros(len(taxable))
    for i, ti in enumerate(taxable):
        if ti <= 0:
            loss += -ti
            continue
        use = min(loss, ti if ti <= p.thr else p.thr + p.lim * (ti - p.thr))
        loss -= use
        out[i] = (ti - use) * p.tax
    return out


def irr(c):
    f = lambda r: sum(x / (1 + r) ** k for k, x in enumerate(c))
    g = np.linspace(-0.2, 0.6, 161)
    for a, b in zip(g[:-1], g[1:]):
        if f(a) * f(b) < 0:
            return opt.brentq(f, a, b)
    return float('nan')


class ModelAuction2:
    def __init__(self, p: Params2):
        assert p.tot_cap_mw <= p.grid_mw + 1e-6, "Capacity exceeds grid connection"
        assert p.tot_cap_mw >= p.cfd_mw - 1e-6, "Capacity below CfD minimum"
        self.p = p
        y = YEARS
        self.idx = (1 + p.infl) ** (y - p.base)
        py, pp = zip(*p.price_pts)
        self.spot_real = np.interp(y, py, pp) * p.spot_mult
        self.spot = self.spot_real * self.idx

        self.f_con = ((y >= p.capex_start) & (y < p.cod)).astype(float)
        self.f_op = ((y >= p.cod) & (y < p.cod + p.life)).astype(float)
        self.f_cfd = ((y >= p.cod) & (y < p.cod + p.cfd_years)).astype(float)
        self.f_ppa = ((y >= p.cod) & (y < p.cod + p.ppa_years)).astype(float)
        self.f_post_ppa = ((y >= p.cod + p.ppa_years) & (y < p.cod + p.life)).astype(float)

        self.pfac = 1 - norm.ppf(p.bank_p) * p.cv

        self.p50_cfd = p.cfd_mw * p.hrs * p.cf_eff * p.prod_mult
        self.mwh50_cfd = self.f_op * self.p50_cfd
        self.mwh75_cfd = self.mwh50_cfd * self.pfac

        self.p50_ppa = p.ppa_mw * p.hrs * p.cf_eff * p.prod_mult
        self.mwh50_ppa = self.f_op * self.p50_ppa
        self.mwh75_ppa = self.mwh50_ppa * self.pfac

        self.fopex = self.f_op * p.fom_kw * p.opex_mult * p.tot_cap_mw / 1000 * self.idx
        self.vopex50 = (self.mwh50_cfd + self.mwh50_ppa) * p.vom * p.opex_mult * self.idx / 1e6
        self.vopex75 = (self.mwh75_cfd + self.mwh75_ppa) * p.vom * p.opex_mult * self.idx / 1e6
        self.decom = np.where(y == p.cod + p.life - 1, p.decom_mw * p.tot_cap_mw * self.idx, 0.)

        # CAPEX: scaled with capacity, optionally nominal
        self.nconstr = p.cod - p.capex_start
        capex_real = self.capex_real_profile()
        capex_core = capex_real * (self.idx if p.index_capex else 1.0)
        self.capex_total = capex_core.sum()          # pure CAPEX = tax depreciation base
        # Performance guarantee fee = CAPEX x 5% x 1% per year in every construction year (nominal, flat,
        # no tax shield). Added to the CAPEX cash flow, so it is funded 70% debt / 30% equity like CAPEX.
        self.pg_annual = self.capex_total * p.pg_share * p.pg_fee
        self.pg = self.f_con * self.pg_annual
        self.capex = capex_core + self.pg
        self.dep_u = np.where((y >= p.cod) & (y < p.cod + p.dep_years), self.capex_total / p.dep_years, 0.)

        draw = self.capex * p.debt
        bal = 0.0
        idc = np.zeros(len(y))
        for i in range(len(y)):
            idc[i] = self.f_con[i] * bal * p.rc
            bal += idc[i] + draw[i]
        self.idc, self.debt_cod, self.draw = idc, bal, draw
        self.dep_l = np.where((y >= p.cod) & (y < p.cod + p.dep_years),
                              (self.capex_total + idc.sum()) / p.dep_years, 0.)
        self.f_rep = ((y >= p.cod) & (y < p.cod + p.tenor)).astype(float)

    def lcoe(self):
        """LCOE of the wind farm in DKK/MWh: PV(CAPEX + O&M + decommissioning) / PV(P50 MWh), pre-tax, discounted at WACC.
        'nominal' = flat nominal price (comparable with the strike); 'real' = real-2026 price (costs deflated, real WACC)."""
        p = self.p
        cost = self.capex + self.fopex + self.vopex50 + self.decom        # nominal, incl. performance guarantee
        mwh = self.mwh50_cfd + self.mwh50_ppa
        df = 1 / (1 + p.wacc) ** (YEARS - p.base)
        rw = (1 + p.wacc) / (1 + p.infl) - 1
        dfr = 1 / (1 + rw) ** (YEARS - p.base)
        return dict(nominal=(cost * df).sum() * 1e6 / (mwh * df).sum(),
                    real=((cost / self.idx) * dfr).sum() * 1e6 / (mwh * dfr).sum())

    def capex_real_profile(self):
        """Real-2026 CAPEX per year (m DKK). Subclasses may override to phase parts of the CAPEX differently."""
        p = self.p
        return self.f_con * p.capex_real_total * p.capex_mult / self.nconstr

    def revenue(self, strike, mwh_cfd, mwh_ppa):
        p = self.p
        n = len(YEARS)
        rev_cfd, pay_cfd, payr_cfd, rev_ppa = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        for i in range(n):
            if self.f_op[i] == 0:
                continue
            market_cfd = p.capture * self.spot[i] * mwh_cfd[i] / 1e6
            pm = 0.0
            if self.f_cfd[i]:
                pm = (strike - self.spot[i]) * mwh_cfd[i] / 1e6
                payr_cfd[i] = pm / self.idx[i]
            pay_cfd[i] = pm
            rev_cfd[i] = market_cfd + pm
            if self.f_ppa[i]:
                rev_ppa[i] = p.ppa_price * mwh_ppa[i] / 1e6
            elif self.f_post_ppa[i]:
                rev_ppa[i] = p.capture * self.spot[i] * mwh_ppa[i] / 1e6
        return rev_cfd + rev_ppa, pay_cfd, payr_cfd

    def fcf(self, strike):
        rev, _, _ = self.revenue(strike, self.mwh50_cfd, self.mwh50_ppa)
        e = rev - self.fopex - self.vopex50
        tax = tax_cf(self.p, e - self.dep_u - self.decom)
        return e - tax - self.capex - self.decom

    def npv(self, strike):
        df = 1 / (1 + self.p.wacc) ** (YEARS - self.p.base)
        return float((self.fcf(strike) * df).sum())

    def _e75(self, strike):
        rev, _, _ = self.revenue(strike, self.mwh75_cfd, self.mwh75_ppa)
        return rev - self.fopex - self.vopex75

    def sculpt_sched(self, e75, k):
        p = self.p
        b = self.debt_cod
        loss = 0.0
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

    def k_of(self, e75):
        f = lambda k: self.sculpt_sched(e75, k)[2]
        if f(0.3) > 0: return 0.0
        if f(20.0) < 0: return 20.0
        return opt.brentq(f, 0.3, 20.0)

    def bank(self, strike):
        p = self.p
        e75 = self._e75(strike)
        k = self.k_of(e75)
        I, D, _ = self.sculpt_sched(e75, k)
        tax = tax_cf(p, e75 - self.dep_l - I - self.decom)
        cfads = e75 - tax - self.decom
        m = D > 0
        dscr = np.where(m, cfads / np.where(m, D, 1), np.nan)
        return dict(cfads=cfads, D=D, I=I, dscr=dscr)

    def min_dscr(self, strike):
        return self.k_of(self._e75(strike))

    def _dev_share(self):
        """Developer's share of post-COD cash flows (subclasses may give part away, e.g. community ownership)."""
        return np.ones(len(YEARS))

    def equity_cf(self, strike):
        """Equity cash flow on BANK-CASE (P75) cash flows - this is what the Excel shows."""
        b = self.bank(strike)
        return (b['cfads'] - b['D']) * self._dev_share() - self.capex * (1 - self.p.debt)

    def equity_cf50(self, strike):
        """Equity cash flow in the EXPECTED case (P50 revenue), with the debt service sized on P75."""
        p = self.p
        b = self.bank(strike)
        rev, _, _ = self.revenue(strike, self.mwh50_cfd, self.mwh50_ppa)
        e = rev - self.fopex - self.vopex50
        tax = tax_cf(p, e - self.dep_l - b['I'] - self.decom)
        return (e - tax - self.decom - b['D']) * self._dev_share() - self.capex * (1 - p.debt)

    def eq_cf(self, strike):
        return self.equity_cf50(strike) if self.p.eq_irr_case == "p50" else self.equity_cf(strike)

    def npv_rate(self, strike, rate):
        """Project NPV at an arbitrary discount rate (NPV = 0 <=> project IRR = rate)."""
        df = 1 / (1 + rate) ** (YEARS - self.p.base)
        return float((self.fcf(strike) * df).sum())

    def eq_npv(self, strike, rate):
        """Equity NPV at an arbitrary rate (= 0 <=> equity IRR = rate)."""
        df = 1 / (1 + rate) ** (YEARS - self.p.base)
        return float((self.eq_cf(strike) * df).sum())

    def emissions(self, scenario="base"):
        """Avoided emissions + socio-economic benefit for one scenario (P50 generation).
        Money in m DKK real 2026, discounted at the social rate p.r_soc (NOT the WACC)."""
        p = self.p
        sc = EMISSION_SCENARIOS[scenario]
        ef, co2, fuel = sc["ef"], sc["co2"], sc["fuel"]     # constants (tCO2/MWh, DKK/tCO2 real, DKK/MWh real)
        mwh = self.mwh50_cfd + self.mwh50_ppa               # zero outside operating years
        ef_net = np.maximum(ef - p.wind_lca, 0.0)           # net of the wind farm's own lifecycle emissions
        tco2_gross = mwh * ef
        tco2 = mwh * ef_net                                 # NET avoided tonnes (used for all benefits)
        dfs = 1 / (1 + p.r_soc) ** (YEARS - p.base)
        ben_co2 = tco2 * co2 / 1e6
        ben_fuel = mwh * fuel / 1e6
        return dict(
            tco2_total=tco2.sum(),
            mt_gross=tco2_gross.sum() / 1e6,
            mt_lifecycle=(tco2_gross - tco2).sum() / 1e6,
            mt_total=tco2.sum() / 1e6,
            ben_co2_pv=(ben_co2 * dfs).sum(),               # m DKK
            ben_fuel_pv=(ben_fuel * dfs).sum(),             # m DKK
            ben_total_pv=((ben_co2 + ben_fuel) * dfs).sum(),
        )

    def support(self, strike):
        _, pay, payr = self.revenue(strike, self.mwh50_cfd, self.mwh50_ppa)
        return dict(net_real_bn=payr.sum() / 1000)


def _root(f, lo=10.0, hi=4000.0):
    """Smallest strike with f(strike) = 0 for an increasing f. nan if the target is unreachable."""
    if f(lo) >= 0:
        return lo
    if f(hi) < 0:
        return np.nan
    return opt.brentq(f, lo, hi)


def solve_auction2(p: Params2):
    m = ModelAuction2(p)
    s_npv = opt.brentq(m.npv, 10.0, 2000.0) if m.npv(10.0) * m.npv(2000.0) < 0 else np.nan
    s_dscr = opt.brentq(lambda s: m.min_dscr(s) - p.dscr_min, 10.0, 2000.0)
    s_pirr = _root(lambda s: m.npv_rate(s, p.target_proj_irr)) if p.target_proj_irr > 0 else np.nan
    # equity IRR only makes sense where the debt can be repaid -> search from the DSCR strike upwards
    s_eirr = _root(lambda s: m.eq_npv(s, p.target_eq_irr), lo=s_dscr) if p.target_eq_irr > 0 else np.nan
    cands = {'NPV': s_npv, 'DSCR': s_dscr, 'PROJ_IRR': s_pirr, 'EQ_IRR': s_eirr}
    valid = {k: v for k, v in cands.items() if not np.isnan(v)}
    binding = max(valid, key=valid.get)
    bid = valid[binding]
    b = m.bank(bid)
    support_bn = m.support(bid)['net_real_bn']
    L = m.lcoe()
    em = {}
    for s in EMISSION_SCENARIOS:
        e = m.emissions(s)
        em[f"co2_mt_{s}"] = e["mt_total"]                          # NET avoided Mt
        em[f"co2_mt_gross_{s}"] = e["mt_gross"]
        em[f"co2_ben_pv_{s}"] = e["ben_total_pv"]                  # m DKK (CO2 + fuel)
        em[f"co2_ben_co2only_pv_{s}"] = e["ben_co2_pv"]            # m DKK (CO2 only)
        em[f"support_per_t_{s}"] = support_bn * 1e9 / e["tco2_total"]
    return dict(
        **em,
        cfd_bid=bid, binding=binding, lcoe_nominal=L['nominal'], lcoe_real=L['real'],
        strike_npv=s_npv, strike_dscr=s_dscr, strike_proj_irr=s_pirr, strike_eq_irr=s_eirr,
        min_dscr=np.nanmin(b['dscr']),
        project_irr=irr(list(m.fcf(bid))),
        equity_irr=irr(list(m.eq_cf(bid))),                        # case chosen by p.eq_irr_case
        equity_irr_p75=irr(list(m.equity_cf(bid))),
        equity_irr_p50=irr(list(m.equity_cf50(bid))),
        project_npv=m.npv(bid),
        support_bn=support_bn,
        capex_real_bn=p.capex_real_total * p.capex_mult / 1000,
    )


def ppa_benchmarks(p, n_turb=None):
    """Reference points for the PPA price (nominal DKK/MWh), following the course approach:
    seller's minimum = LCOE, offtaker's ceiling = expected spot over the PPA years; price = somewhere between (e.g. midpoint)."""
    n = int(n_turb or p.n_turb)
    n0 = int(np.ceil(p.cfd_mw / p.turb_mw))

    def pv(nn):
        m = ModelAuction2(replace(p, n_turb=nn))
        df = 1 / (1 + p.wacc) ** (YEARS - p.base)
        cost = m.capex + m.fopex + m.vopex50 + m.decom                 # nominal, pre-tax, incl. performance guarantee
        return (cost * df).sum(), ((m.mwh50_cfd + m.mwh50_ppa) * df).sum(), m
    c1, w1, m1 = pv(n)
    c0, w0, _ = pv(n0)
    spot = m1.spot[(YEARS >= p.cod) & (YEARS < p.cod + p.ppa_years)]
    out = dict(lcoe_park=c1 * 1e6 / w1,
               lcoe_marginal=(c1 - c0) * 1e6 / (w1 - w0) if n > n0 else np.nan,
               spot_mean=spot.mean(), spot_median=float(np.median(spot)), spot_min=spot.min(), spot_max=spot.max())
    out["mid_park"] = (out["lcoe_park"] + out["spot_mean"]) / 2
    out["mid_marginal"] = (out["lcoe_marginal"] + out["spot_mean"]) / 2
    return out


# =====================================================================
# GRID SEARCH: number of turbines (PPA MW) x PPA price
# =====================================================================
def _worker(args):
    n, price, base_p = args
    try:
        r = solve_auction2(replace(base_p, n_turb=n, ppa_price=price))
    except Exception as e:
        r = dict(cfd_bid=np.nan, binding='ERR', equity_irr=np.nan,
                 support_bn=np.nan, min_dscr=np.nan, project_npv=np.nan,
                 project_irr=np.nan, capex_real_bn=np.nan)
    r.update(n_turb=n, ppa_price=price,
             tot_mw=n * base_p.turb_mw,
             ppa_mw=max(0.0, n * base_p.turb_mw - base_p.cfd_mw))
    return r


def run_grid(base_p, n_list, price_list):
    jobs = [(n, pr, base_p) for n in n_list for pr in price_list]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(_worker, jobs, chunksize=4))
    return pd.DataFrame(rows)


def heatmap(df, value, title, fname, fmt="{:.0f}", cmap="viridis_r", scale=1.0, base_p=None):
    piv = df.pivot(index="n_turb", columns="ppa_price", values=value) * scale
    piv = piv.sort_index(ascending=False)           # largest capacity on top
    mw = df.drop_duplicates("n_turb").set_index("n_turb")["ppa_mw"]
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * piv.shape[1], 1.5 + 0.28 * piv.shape[0]))
    im = ax.imshow(piv.values, aspect="auto", cmap=cmap)
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([f"{c:.0f}" for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels([f"{int(n)} WTG / {mw[n]:.0f} MW PPA" for n in piv.index], fontsize=7)
    ax.set_xlabel("PPA price (nominal DKK/MWh)")
    ax.set_title(title)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6, color="white")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.show()


if __name__ == "__main__":
    base_p = Params2()

    # Reference: 800 MW, CfD only (fractional turbine count = exactly 800 MW)
    ref = solve_auction2(replace(base_p, n_turb=base_p.cfd_mw / base_p.turb_mw))
    print("=== BASELINE: 800 MW CfD only ===")
    print(f"CfD bid {ref['cfd_bid']:.1f} DKK/MWh | binding {ref['binding']} | "
          f"equity IRR {ref['equity_irr']:.2%} | support {ref['support_bn']:.2f} bn DKK (real)")
    print(f"  LCOE of the 800 MW farm: {ref['lcoe_nominal']:.0f} DKK/MWh nominal-levelised | {ref['lcoe_real']:.0f} DKK/MWh real 2026")
    print(f"  strikes: NPV {ref['strike_npv']:.1f} | DSCR {ref['strike_dscr']:.1f} | "
          f"project IRR {base_p.target_proj_irr:.0%}: {ref['strike_proj_irr']:.1f} | "
          f"equity IRR {base_p.target_eq_irr:.0%}: {ref['strike_eq_irr']:.1f}\n")

    bm = ppa_benchmarks(base_p, 85)
    print("=== PPA price reference points (nominal DKK/MWh, 85 WTG, PPA years) ===")
    print(f"seller minimum: LCOE park {bm['lcoe_park']:.0f} | marginal LCOE of extra turbines {bm['lcoe_marginal']:.0f}")
    print(f"offtaker ceiling: spot mean {bm['spot_mean']:.0f} | median {bm['spot_median']:.0f} "
          f"(range {bm['spot_min']:.0f}-{bm['spot_max']:.0f})")
    r85 = solve_auction2(replace(base_p, n_turb=85))
    print(f"LCOE of the 85-WTG farm: {r85['lcoe_nominal']:.0f} DKK/MWh nominal-levelised | {r85['lcoe_real']:.0f} DKK/MWh real 2026")
    if abs(base_p.ppa_price - bm['mid_park']) > 1.0:
        print(f"WARNING: ppa_price {base_p.ppa_price:.2f} differs from the LCOE-spot midpoint {bm['mid_park']:.2f} - update Params2.ppa_price")
    print(f"midpoint: park LCOE-spot {bm['mid_park']:.0f} | marginal LCOE-spot {bm['mid_marginal']:.0f} | model uses {base_p.ppa_price:.2f}\n")

    # Turbine counts: min 58 (>=800 MW) up to 85 (<=1200 MW grid limit)
    n_min = int(np.ceil(base_p.cfd_mw / base_p.turb_mw))
    n_max = int(np.floor(base_p.grid_mw / base_p.turb_mw))
    n_list = list(range(n_min, n_max + 1))
    price_list = sorted({400, 450, 500, 550, 600, 650, 700, round(base_p.ppa_price, 2)})

    df = run_grid(base_p, n_list, price_list)
    df.to_csv("auction2_grid_results.csv", index=False)

    heatmap(df, "cfd_bid", "Required CfD strike (DKK/MWh)", "heatmap_strike.png")
    heatmap(df, "support_bn", "Net state support (bn DKK, real 2026)", "heatmap_support.png",
            fmt="{:.1f}")
    heatmap(df, "equity_irr", "Equity IRR at required strike (%)", "heatmap_equity_irr.png",
            fmt="{:.1f}", cmap="viridis", scale=100)

    print("=== Best capacity (lowest CfD strike) for each PPA price ===")
    best = df.loc[df.groupby("ppa_price")["cfd_bid"].idxmin()]
    print(best[["ppa_price", "n_turb", "tot_mw", "ppa_mw", "lcoe_nominal", "cfd_bid", "binding",
                "equity_irr", "support_bn"]].round(2).to_string(index=False))
    print(f"\nPlots saved: heatmap_strike.png, heatmap_support.png, heatmap_equity_irr.png")

    # Avoided emissions for the best configuration of each PPA price, 3 scenarios
    print("\n=== Avoided emissions (best capacity per PPA price) ===")
    cols = ["ppa_price", "n_turb"]
    for s in EMISSION_SCENARIOS:
        cols += [f"co2_mt_{s}", f"co2_ben_pv_{s}", f"support_per_t_{s}"]
    print(best[cols].round(1).to_string(index=False))
    print("Units: Mt CO2 | benefit PV m DKK real 2026 (CO2 + fuel, social rate) | support DKK/tCO2")