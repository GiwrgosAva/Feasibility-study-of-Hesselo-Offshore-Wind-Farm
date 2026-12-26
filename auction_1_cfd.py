"""
Auction 1 - base-case model v4  (money in m DKK unless stated)
Changes vs v3:
 (1) Proper two-sided CfD mechanism with ANNUAL reference price and wind capture rate:
       revenue = capture_rate x spot x MWh  +  (strike - spot) x MWh      (while CfD is active)
     The state pays when spot < strike and RECEIVES when spot > strike. After the CfD period (or once the
     support cap is exhausted) the farm sells at capture_rate x spot.
 (2) State support computed in real 2026 prices and checked against the DKK 21.9 bn cap
     (cap_basis = 'net' or 'gross'; once the cap is used up the CfD stops).
 (3) Variable O&M, decommissioning (default 3.385 m DKK/MW real 2026), CAPEX/OPEX multipliers for sensitivities.
 (4) Performance guarantee: bank fee = CAPEX x pg_share (5%) x pg_fee (1%) per year in every construction year,
     added to the yearly CAPEX cash flow (70% debt / 30% equity, no tax shield). Same logic as the Excel
     (Model rows 58 and 40, Inputs B29).
"""
from dataclasses import dataclass, replace, field
import numpy as np
import scipy.optimize as opt
from scipy.stats import norm

YEARS = np.arange(2026, 2057)

@dataclass(frozen=True)
class Params:
    cap_mw: float = 800.0
    cf: float = 0.525
    hrs: float = 8760.0
    life: int = 25
    cod: int = 2032
    base: int = 2026
    capex_start: int = 2026           # first CAPEX year (assumption)
    cfd_years: int = 20
    cv: float = 0.0921                # production uncertainty sigma = 9.21% (P75 / P90), group's source
    bank_p: float = 0.75
    capex_mw: float = 18.453985   # m DKK/MW, real 2026: DEA 17.8 + onshore substation 0.653985 (group research)
    fom_kw: float = 254.0             # DKK/kW/yr, real 2026 (DEA)
    vom: float = 25.7                 # DKK/MWh, real 2026
    decom_mw: float = 3.009           # m DKK/MW, real 2026, paid in last operating year
    infl: float = 0.02
    tax: float = 0.22
    thr: float = 21.83                # m DKK, loss offset without limit
    lim: float = 0.60                 # share of income above thr that can be offset
    dep_years: int = 25
    wacc: float = 0.06
    debt: float = 0.70
    rc: float = 0.04
    ro: float = 0.05
    tenor: int = 20
    sculpt: bool = True
    dscr_min: float = 1.2
    # --- return hurdles: bid = LARGEST strike among NPV=0, DSCR>=dscr_min and these two (0 = switched off) ---
    target_proj_irr: float = 0.07      # project IRR hurdle = WACC 6% + 1 pp margin
    target_eq_irr: float = 0.10        # equity IRR hurdle 10% (bank-case P75 cash flows, as the Excel)
    eq_irr_case: str = "p75"          # "p75": bank-case cash flows (as the Excel) | "p50": expected-case cash flows
    pg_share: float = 0.05            # performance guarantee = share of total CAPEX (bank guarantee posted during construction)
    pg_fee: float = 0.01              # annual bank fee on the guarantee amount (1% p.a.)
    capture: float = 1.00             # wind capture price / annual spot. BASE = 1.0 (assignment: annual reference prices, no profile data); <1 used as a sensitivity
    cap_bn: float = 21.9              # state support cap, bn DKK real 2026
    cap_basis: str = 'net'            # 'net' (payments minus paybacks) or 'gross' (payments only)
    price_pts: tuple = ((2026, 632.), (2030, 585.), (2035, 467.), (2050, 725.))   # DEA, real 2026 DKK/MWh (assumed)
    cfd_mw: float = 0.0               # MW covered by the CfD (0 = all installed MW). Overplanting above this earns capture x spot only
    fixed_share: float = 0.36         # share of CAPEX that does NOT scale with installed MW: development 6% + electrical 21% + export cables 9% (as COST_SPLIT in auction_2.py)
    turb_mw: float = 14.0             # SG 14-236 DD
    grid_mw: float = 1200.0
    index_capex: bool = True          # CAPEX in nominal terms (x inflation index) - same as auction_2.py
    ref_mw: float = 800.0             # capacity at which capex_mw is quoted
    # sensitivity multipliers
    spot_mult: float = 1.0
    prod_mult: float = 1.0
    capex_mult: float = 1.0
    opex_mult: float = 1.0            # applies to fixed and variable O&M

def tax_cf(p, taxable):
    """Corporate tax with loss carry-forward (60% rule above threshold)."""
    loss, out = 0.0, np.zeros(len(taxable))
    for i, ti in enumerate(taxable):
        if ti <= 0: loss += -ti; continue
        use = min(loss, ti if ti <= p.thr else p.thr + p.lim*(ti - p.thr)); loss -= use
        out[i] = (ti - use) * p.tax
    return out

def irr(c):
    f = lambda r: sum(x/(1+r)**k for k, x in enumerate(c))
    g = np.linspace(-0.2, 0.6, 161)
    for a, b in zip(g[:-1], g[1:]):
        if f(a)*f(b) < 0: return opt.brentq(f, a, b)
    return float('nan')

class Model:
    def __init__(self, p: Params):
        self.p = p
        y = YEARS
        self.idx = (1+p.infl)**(y-p.base)
        py, pp = zip(*p.price_pts)
        self.spot_real = np.interp(y, py, pp) * p.spot_mult
        self.spot = self.spot_real * self.idx                         # nominal annual average (reference price)
        self.f_con = ((y >= p.capex_start) & (y < p.cod)).astype(float)
        self.f_op  = ((y >= p.cod) & (y < p.cod+p.life)).astype(float)
        self.f_cfd = ((y >= p.cod) & (y <= p.cod+p.cfd_years-1)).astype(float)
        self.p50 = p.cap_mw*p.hrs*p.cf*p.prod_mult
        self.pfac = 1 - norm.ppf(p.bank_p)*p.cv
        self.p75 = self.p50*self.pfac
        self.cfd_share = min(1.0, p.cfd_mw/p.cap_mw) if p.cfd_mw > 0 else 1.0
        self.mwh50 = self.f_op*self.p50; self.mwh75 = self.f_op*self.p75
        self.fopex = self.f_op*p.fom_kw*p.opex_mult*p.cap_mw/1000*self.idx
        self.vopex50 = self.mwh50*p.vom*p.opex_mult*self.idx/1e6
        self.vopex75 = self.mwh75*p.vom*p.opex_mult*self.idx/1e6
        self.decom = np.where(y == p.cod+p.life-1, p.decom_mw*p.cap_mw*self.idx, 0.)
        capex_real_total = p.capex_mw*p.capex_mult*(p.fixed_share*p.ref_mw + (1-p.fixed_share)*p.cap_mw)
        self.nconstr = p.cod - p.capex_start
        capex_core = self.f_con*capex_real_total/self.nconstr*(self.idx if p.index_capex else 1.0)
        self.capex_total = capex_core.sum()          # pure CAPEX (nominal if index_capex) = tax depreciation base
        # Performance guarantee fee = CAPEX x 5% x 1% per year, paid in every construction year (nominal, not indexed,
        # same as CAPEX; not depreciated and no tax shield - matches Excel Model rows 58 and 40).
        # It is added to the yearly CAPEX spend, so it is 70% debt-funded and 30% equity-funded like the rest of CAPEX.
        # self.capex_total stays the pure CAPEX and is the tax depreciation base.
        self.pg_annual = self.capex_total*p.pg_share*p.pg_fee
        self.pg = self.f_con*self.pg_annual
        self.capex = capex_core + self.pg
        self.dep_u = np.where((y >= p.cod) & (y < p.cod+p.dep_years), self.capex_total/p.dep_years, 0.)
        # construction loan (interest capitalised)
        draw = self.capex*p.debt; bal = 0.0; idc = np.zeros(len(y))
        for i in range(len(y)):
            idc[i] = self.f_con[i]*bal*p.rc; bal += idc[i] + draw[i]
        self.idc, self.debt_cod, self.draw = idc, bal, draw
        self.dep_l = np.where((y >= p.cod) & (y < p.cod+p.dep_years), (self.capex_total+idc.sum())/p.dep_years, 0.)
        self.f_rep = ((y >= p.cod) & (y < p.cod+p.tenor)).astype(float)

    def lcoe(self):
        """LCOE in DKK/MWh: PV(CAPEX + O&M + decommissioning) / PV(P50 MWh), pre-tax, at WACC.
        'nominal' = flat nominal price (comparable with the strike); 'real' = real-2026 price."""
        p = self.p
        cost = self.capex + self.fopex + self.vopex50 + self.decom
        df = 1/(1+p.wacc)**(YEARS-p.base); rw = (1+p.wacc)/(1+p.infl) - 1; dfr = 1/(1+rw)**(YEARS-p.base)
        return dict(nominal=(cost*df).sum()*1e6/(self.mwh50*df).sum(),
                    real=((cost/self.idx)*dfr).sum()*1e6/(self.mwh50*dfr).sum())

    # ------------ CfD mechanism ------------
    def revenue(self, strike, mwh):
        """Returns revenue (m DKK nominal), state payment (m DKK nominal, + = state pays), and payment in real 2026."""
        p = self.p; n = len(YEARS)
        rev = np.zeros(n); pay = np.zeros(n); payr = np.zeros(n)
        cum, active = 0.0, True
        for i in range(n):
            if self.f_op[i] == 0: continue
            market = p.capture*self.spot[i]*mwh[i]/1e6
            pm = 0.0
            if self.f_cfd[i] and active:
                raw = (strike - self.spot[i])*mwh[i]*self.cfd_share/1e6
                rr = raw/self.idx[i]
                if rr > 0 and cum + rr > p.cap_bn*1000:
                    rr = p.cap_bn*1000 - cum; raw = rr*self.idx[i]; active = False
                cum += rr if p.cap_basis == 'net' else max(rr, 0.0)
                if cum >= p.cap_bn*1000 - 1e-9: active = False
                pm = raw; payr[i] = rr
            pay[i] = pm; rev[i] = market + pm
        return rev, pay, payr

    # ------------ A. economic feasibility ------------
    def fcf(self, strike):
        rev, _, _ = self.revenue(strike, self.mwh50)
        e = rev - self.fopex - self.vopex50
        tax = tax_cf(self.p, e - self.dep_u - self.decom)
        return e - tax - self.capex - self.decom
    def npv(self, strike):
        df = 1/(1+self.p.wacc)**(YEARS-self.p.base)
        return float((self.fcf(strike)*df).sum())

    # ------------ B. bankability ------------
    def _e75(self, strike):
        rev, _, _ = self.revenue(strike, self.mwh75)
        return rev - self.fopex - self.vopex75
    def annuity(self):
        p = self.p; pmt = self.debt_cod*p.ro/(1-(1+p.ro)**-p.tenor); b = self.debt_cod
        I = np.zeros(len(YEARS)); D = np.zeros(len(YEARS))
        for i in range(len(YEARS)):
            if self.f_rep[i]: I[i] = b*p.ro; b -= pmt - I[i]; D[i] = pmt
        return I, D
    def sculpt_sched(self, e75, k):
        p = self.p; b = self.debt_cod; loss = 0.0
        I = np.zeros(len(YEARS)); D = np.zeros(len(YEARS)); tx = np.zeros(len(YEARS))
        for i in range(len(YEARS)):
            if self.f_rep[i]:
                I[i] = b*p.ro
                ti = e75[i] - self.dep_l[i] - I[i] - self.decom[i]
                if ti <= 0: loss += -ti; t = 0.0
                else:
                    u = min(loss, ti if ti <= p.thr else p.thr + p.lim*(ti-p.thr)); loss -= u; t = (ti-u)*p.tax
                D[i] = (e75[i] - t - self.decom[i])/k
                b -= D[i] - I[i]
        return I, D, b
    def k_of(self, e75):
        f = lambda k: self.sculpt_sched(e75, k)[2]
        if f(0.3) > 0: return 0.0
        if f(20.0) < 0: return 20.0
        return opt.brentq(f, 0.3, 20.0)
    def bank(self, strike):
        """Returns dict with CFADS, debt service, DSCR series (bank case P75)."""
        p = self.p; e75 = self._e75(strike)
        if p.sculpt:
            k = self.k_of(e75); I, D, _ = self.sculpt_sched(e75, k)
        else:
            I, D = self.annuity()
        tax = tax_cf(p, e75 - self.dep_l - I - self.decom)
        cfads = e75 - tax - self.decom
        m = D > 0
        dscr = np.where(m, cfads/np.where(m, D, 1), np.nan)
        return dict(cfads=cfads, D=D, I=I, dscr=dscr)
    def min_dscr(self, strike):
        if self.p.sculpt:                      # sculpted: DSCR is the constant k that repays the loan exactly
            return self.k_of(self._e75(strike))
        d = self.bank(strike)['dscr']
        return np.nanmin(d) if np.isfinite(d).any() else 0.0

    # ------------ C. equity and support ------------
    def equity_cf(self, strike):
        """Equity cash flow on BANK-CASE (P75) cash flows - this is what the Excel shows."""
        b = self.bank(strike)
        return b['cfads'] - b['D'] - self.capex*(1-self.p.debt)
    def equity_cf50(self, strike):
        """Equity cash flow in the EXPECTED case (P50 revenue), debt service sized on P75."""
        p = self.p; b = self.bank(strike)
        rev, _, _ = self.revenue(strike, self.mwh50)
        e = rev - self.fopex - self.vopex50
        tax = tax_cf(p, e - self.dep_l - b['I'] - self.decom)
        return e - tax - self.decom - b['D'] - self.capex*(1-p.debt)
    def eq_cf(self, strike):
        return self.equity_cf50(strike) if self.p.eq_irr_case == "p50" else self.equity_cf(strike)
    def npv_rate(self, strike, rate):
        """Project NPV at an arbitrary rate (= 0 <=> project IRR = rate)."""
        return float((self.fcf(strike)/(1+rate)**(YEARS-self.p.base)).sum())
    def eq_npv(self, strike, rate):
        """Equity NPV at an arbitrary rate (= 0 <=> equity IRR = rate)."""
        return float((self.eq_cf(strike)/(1+rate)**(YEARS-self.p.base)).sum())
    def support(self, strike):
        _, pay, payr = self.revenue(strike, self.mwh50)
        return dict(net_real_bn=payr.sum()/1000, paid_real_bn=payr[payr > 0].sum()/1000,
                    received_real_bn=-payr[payr < 0].sum()/1000, net_nominal_bn=pay.sum()/1000)

def first_root(f, lo=50., hi=3000., n=120):
    """Smallest strike where f turns from negative to non-negative. A grid scan is used because with the
    support cap the revenue is NOT monotonic in the strike (a very high strike exhausts the cap early)."""
    g = np.linspace(lo, hi, n); prev = f(g[0])
    if prev >= 0: return g[0]
    for a, b in zip(g[:-1], g[1:]):
        fb = f(b)
        if fb >= 0: return opt.brentq(f, a, b)
        prev = fb
    return float('nan')

def solve(p: Params):
    m = Model(p)
    s_npv = first_root(m.npv)
    s_dscr = first_root(lambda s: m.min_dscr(s)-p.dscr_min)
    s_pirr = first_root(lambda s: m.npv_rate(s, p.target_proj_irr)) if p.target_proj_irr > 0 else float('nan')
    # equity IRR only makes sense where the debt can be repaid -> search from the DSCR strike upwards
    s_eirr = first_root(lambda s: m.eq_npv(s, p.target_eq_irr), lo=s_dscr) if p.target_eq_irr > 0 else float('nan')
    cands = {'NPV': s_npv, 'DSCR': s_dscr, 'PROJ_IRR': s_pirr, 'EQ_IRR': s_eirr}
    valid = {k: v for k, v in cands.items() if not np.isnan(v)}
    binding = max(valid, key=valid.get); bid = valid[binding]
    sup = m.support(bid); b = m.bank(bid)
    return dict(p=p, model=m, strike_npv=s_npv, strike_dscr=s_dscr, strike_proj_irr=s_pirr, strike_eq_irr=s_eirr,
                bid=bid, binding=binding,
                min_dscr=np.nanmin(b['dscr']), avg_dscr=np.nanmean(b['dscr']),
                project_irr=irr(list(m.fcf(bid))), equity_irr=irr(list(m.eq_cf(bid))),
                equity_irr_p75=irr(list(m.equity_cf(bid))), equity_irr_p50=irr(list(m.equity_cf50(bid))),
                project_npv=m.npv(bid), support=sup, within_cap=sup['net_real_bn'] <= p.cap_bn)

def run_capacity(base, n_list=None, cfd_mw=800.0):
    """Auction 1 with capacity choice: the CfD covers cfd_mw only, every MW above is sold at capture x spot."""
    n_min = int(np.ceil(cfd_mw/base.turb_mw)); n_max = int(np.floor(base.grid_mw/base.turb_mw))
    rows = []
    for n in (n_list or range(n_min, n_max+1)):
        p = replace(base, cap_mw=n*base.turb_mw, cfd_mw=cfd_mw)
        r = solve(p)
        rows.append(dict(n_turb=n, mw=p.cap_mw, strike_npv=r['strike_npv'], strike_dscr=r['strike_dscr'],
                         strike_proj_irr=r['strike_proj_irr'], strike_eq_irr=r['strike_eq_irr'], bid=r['bid'],
                         binding=r['binding'], equity_irr=r['equity_irr'], support_bn=r['support']['net_real_bn'],
                         lcoe_nominal=r['model'].lcoe()['nominal']))
    return rows

if __name__ == "__main__":
    base = Params()
    for name, p in [('Sculpted 20y (capture 1.0)', base),
                    ('Annuity 14y (capture 1.0)', replace(base, sculpt=False, tenor=14))]:
        r = solve(p); s = r['support']
        print(f"{name:30s} NPV-strike {r['strike_npv']:6.1f} | DSCR-strike {r['strike_dscr']:6.1f} | "
              f"PIRR-strike {r['strike_proj_irr']:6.1f} | EIRR-strike {r['strike_eq_irr']:6.1f} | BID {r['bid']:6.1f} ({r['binding']}) | "
              f"minDSCR {r['min_dscr']:.2f} | EqIRR {r['equity_irr']:.1%} | support net {s['net_real_bn']:.2f} bn "
              f"(paid {s['paid_real_bn']:.2f} / received {s['received_real_bn']:.2f}) real 2026 | cap {'OK' if r['within_cap'] else 'EXCEEDED'} | LCOE {r['model'].lcoe()['nominal']:.0f} nominal / {r['model'].lcoe()['real']:.0f} real")

    print("\n=== Capacity choice (CfD on 800 MW, extra MW sold at spot) ===")
    print(" WTG     MW | NPV-strike | DSCR | PIRR | EIRR |  BID (binding) | eq.IRR | support bn | LCOE")
    for r in run_capacity(base)[::3]:
        print(f"{r['n_turb']:4d} {r['mw']:6.0f} | {r['strike_npv']:10.1f} | {r['strike_dscr']:4.0f} | {r['strike_proj_irr']:4.0f} | "
              f"{r['strike_eq_irr']:4.0f} | {r['bid']:6.1f} ({r['binding']}) | {r['equity_irr']:.1%} | {r['support_bn']:.1f} | {r['lcoe_nominal']:.0f}")