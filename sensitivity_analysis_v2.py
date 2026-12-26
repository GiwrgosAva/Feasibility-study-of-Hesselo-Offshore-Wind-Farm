"""
Sensitivity analysis v2 for the three auctions  (strikes in DKK/MWh, money in m DKK unless stated)

Runs on the FINAL bid configuration of each auction and measures how the BID (required strike) moves.
 bid = largest of four criteria: NPV=0 | DSCR>=1.2 | project IRR >= WACC+margin | equity IRR >= hurdle
 floor = largest of NPV=0 and DSCR (break-even strike, no return margin)

 1. Tornado          one parameter at a time (ranges: DEA Technology Catalogue where it gives them, otherwise own)
 2. Sweeps           multi-point sweeps: WACC, project-IRR margin (+1..+3 pp), equity-IRR hurdle (9..12%),
                     gearing (WACC fixed and WACC recomputed), capture rate, PPA price (A2), H2 price (A3)
                     -> bid AND the four criterion strikes, so you see which criterion binds
 3. Two-way grids    project margin x equity hurdle | WACC x gearing | CAPEX x spot
 4. Scenarios        optimistic / base / stress / severe -> margin needed in the bid
 5. Capacity x wake  does the capacity choice survive a lower capacity factor?  + Auction 2: PPA price x wake -> best turbines
 6. Screening        EVERY numeric input +/-10% -> ranks all parameters, shows which ones do not matter
 7. Auction 3        electrolyser size vs H2 price (points included)
Limitation: COD is fixed to 2032 (model horizon ends in 2056), so a construction delay is not tested.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dataclasses import replace

import auction_1_cfd as a1
import auction_2 as a2
import auction_3 as a3

N_FULL = 85                       # 85 x 14 MW = 1,190 MW (grid limit 1,200 MW)
ALL = ("Auction 1", "Auction 2", "Auction 3")


# ---------------------------------------------------------------------
# Final bid configurations and solvers (same interface for the three auctions)
# ---------------------------------------------------------------------
def base_a1():
    return a1.Params(cap_mw=N_FULL * 14.0, cfd_mw=800.0)          # CfD 800 MW, rest sold at spot


def base_a2():
    return a2.Params2(n_turb=N_FULL)                              # CfD 800 MW + PPA on the rest


def base_a3():
    b = a3.Params3()
    ranking, steel, _, _ = a3.env_ranking(b)
    # final package: 200 MW electrolyser, all 5 env measures, fund 35,000 DKK/MW/yr, 5% co-ownership, max capacity
    return a3.make_params(b, 200, 5, 35000, 0.05, ranking, steel, lvl=2)


def _floor(npv, dscr):
    v = [x for x in (npv, dscr) if x is not None and not np.isnan(x)]
    return max(v) if v else np.nan


def _pack(bid, binding, npv, dscr, proj, eq, support, **extra):
    return dict(bid=bid, binding=binding, floor=_floor(npv, dscr), strike_npv=npv, strike_dscr=dscr,
                strike_proj=proj, strike_eq=eq, support=support, **extra)


def solve1(p):
    r = a1.solve(p)
    return _pack(r['bid'], r['binding'], r['strike_npv'], r['strike_dscr'], r['strike_proj_irr'],
                 r['strike_eq_irr'], r['support']['net_real_bn'])


def solve2(p):
    r = a2.solve_auction2(p)
    return _pack(r['cfd_bid'], r['binding'], r['strike_npv'], r['strike_dscr'], r['strike_proj_irr'],
                 r['strike_eq_irr'], r['support_bn'])


def solve3(p):
    r = a3.solve_auction3(p)
    n_env = sum([p.env_blades, p.steel_mode != "none", p.env_noise, p.env_marine, p.env_other])
    row = pd.DataFrame([dict(cfd_bid=r['cfd_bid'], k_env=n_env, elec_mw=p.elec_mw,
                             fund=p.fund_dkk_mw_yr, own=p.own_share)])
    pts = a3.score_df(row).iloc[0]
    return _pack(r['cfd_bid'], r['binding'], r['strike_npv'], r['strike_dscr'], r['strike_proj_irr'],
                 r['strike_eq_irr'], r['support_bn'], points=pts['pts_total'], price_pts=pts['pts_price'])


AUCTIONS = {"Auction 1": (base_a1, solve1), "Auction 2": (base_a2, solve2), "Auction 3": (base_a3, solve3)}


def wake(au, drop):
    """Park-wide capacity-factor loss at 85 WTG (absolute, e.g. 0.03 = 3 pp)."""
    if au == "Auction 1":
        return dict(prod_mult=(0.525 - drop) / 0.525)
    return dict(cf_drop_max=drop)


def hk(p, wacc=None, margin=None, eq=None, debt=None):
    """Hurdle kwargs: project IRR hurdle is always WACC + margin (base margin = 8% - 6% = 2 pp)."""
    w = p.wacc if wacc is None else wacc
    m = (p.target_proj_irr - p.wacc) if margin is None else margin
    kw = dict(wacc=w, target_proj_irr=w + m)
    if eq is not None:
        kw['target_eq_irr'] = eq
    if debt is not None:
        kw['debt'] = debt
    return kw


def wacc_from_gearing(p, debt, ke=0.11):
    """WACC implied by the financing structure: debt at the operating interest rate, after tax; cost of equity ke."""
    return debt * p.ro * (1 - p.tax) + (1 - debt) * ke


# ---------------------------------------------------------------------
# 1. TORNADO: (label, fn(p, auction) -> (kwargs low, kwargs high), applies to)
# ---------------------------------------------------------------------
PARAMS = [
    ("CAPEX -20% / +20%", lambda p, au: (dict(capex_mult=0.8), dict(capex_mult=1.2)), ALL),
    ("OPEX -20% / +20%", lambda p, au: (dict(opex_mult=0.8), dict(opex_mult=1.2)), ALL),
    ("Spot price -20% / +20%", lambda p, au: (dict(spot_mult=0.8), dict(spot_mult=1.2)), ALL),
    ("P50 production -5% / +5%", lambda p, au: (dict(prod_mult=0.95), dict(prod_mult=1.05)), ALL),
    ("Wake loss: CF -3 pp / base", lambda p, au: (wake(au, 0.03), {}), ALL),
    ("Capture rate 0.85 / 0.96 (base 1.0)", lambda p, au: (dict(capture=0.85), dict(capture=0.96)), ALL),
    ("WACC -1 pp / +1 pp (hurdle = WACC+margin)", lambda p, au: (hk(p, wacc=p.wacc - 0.01), hk(p, wacc=p.wacc + 0.01)), ALL),
    ("Project IRR margin +1 pp / +3 pp", lambda p, au: (hk(p, margin=0.01), hk(p, margin=0.03)), ALL),
    ("Equity IRR hurdle 9% / 12%", lambda p, au: (hk(p, eq=0.09), hk(p, eq=0.12)), ALL),
    ("Gearing 60% / 80% (WACC fixed)", lambda p, au: (dict(debt=0.60), dict(debt=0.80)), ALL),
    ("Loan interest -1 pp / +1 pp", lambda p, au: (dict(ro=p.ro - 0.01, rc=p.rc - 0.01), dict(ro=p.ro + 0.01, rc=p.rc + 0.01)), ALL),
    ("Loan tenor 15 yrs / base 20", lambda p, au: (dict(tenor=15), {}), ALL),
    ("Min DSCR 1.1 / 1.3", lambda p, au: (dict(dscr_min=1.1), dict(dscr_min=1.3)), ALL),
    ("Production sigma 7% / 12%", lambda p, au: (dict(cv=0.07), dict(cv=0.12)), ALL),
    ("Bank case P75 / P90", lambda p, au: ({}, dict(bank_p=0.90)), ALL),
    ("Inflation 1% / 3%", lambda p, au: (dict(infl=0.01), dict(infl=0.03)), ALL),
    ("Decommissioning 1.29 (TNO) / +45%", lambda p, au: (dict(decom_mw=1.29), dict(decom_mw=p.decom_mw * 1.45)), ALL),
    ("Construction 3 yrs / 4 yrs (DEA)", lambda p, au: (dict(capex_start=2029), dict(capex_start=2028)), ALL),
    # auction specific
    ("PPA price 458 (LCOE) / 639 (spot)", lambda p, au: (dict(ppa_price=458.0), dict(ppa_price=639.0)), ("Auction 2",)),
    ("H2 sale price 30 / 50 DKK/kg", lambda p, au: (dict(h2_price_dkk_kg=30.0), dict(h2_price_dkk_kg=50.0)), ("Auction 3",)),
    ("Electrolyser CAPEX -20% / +20%", lambda p, au: (
        dict(elec_capex_base_eur_kw=p.elec_capex_base_eur_kw * 0.8),
        dict(elec_capex_base_eur_kw=p.elec_capex_base_eur_kw * 1.2)), ("Auction 3",)),
]


def tornado(au):
    make, solve = AUCTIONS[au]
    p0 = make()
    base = solve(p0)
    rows = []
    for label, fn, applies in PARAMS:
        if au not in applies:
            continue
        lo_kw, hi_kw = fn(p0, au)
        lo, hi = solve(replace(p0, **lo_kw)), solve(replace(p0, **hi_kw))
        rows.append(dict(parameter=label, bid_low=lo['bid'], bid_high=hi['bid'],
                         floor_low=lo['floor'], floor_high=hi['floor'],
                         binding_low=lo['binding'], binding_high=hi['binding'],
                         swing=np.nanmax([abs(lo['bid'] - base['bid']), abs(hi['bid'] - base['bid'])])))
    return base, pd.DataFrame(rows).sort_values("swing", ascending=False).reset_index(drop=True)


def plot_tornado(au, base, df, fname):
    d = df.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 0.40 * len(d) + 1.6))
    b0 = base['bid']
    for i, r in d.iterrows():
        ax.barh(i, r.bid_low - b0, left=b0, color="#3C78B4", height=0.6)
        ax.barh(i, r.bid_high - b0, left=b0, color="#E09F3E", height=0.6)
        for v in (r.bid_low, r.bid_high):
            if abs(v - b0) > 0.5:
                ax.text(v + (2 if v > b0 else -2), i, f"{v:.0f}", va="center", ha="left" if v > b0 else "right", fontsize=7)
    ax.axvline(b0, color="k", lw=1)
    ax.set_yticks(range(len(d))); ax.set_yticklabels(d.parameter, fontsize=8)
    ax.set_xlabel("Required strike / bid (DKK/MWh)")
    ax.set_title(f"{au}: tornado on the bid (base {b0:.0f} DKK/MWh, binding: {base['binding']})")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#3C78B4"), plt.Rectangle((0, 0), 1, 1, color="#E09F3E")],
              labels=["first value", "second value"], fontsize=8, loc="lower right")
    ax.grid(alpha=.3, axis="x")
    fig.tight_layout(); fig.savefig(fname, dpi=200); plt.close(fig)


# ---------------------------------------------------------------------
# 2. SWEEPS (multi-point)
# ---------------------------------------------------------------------
SWEEPS = [
    ("WACC (hurdle = WACC + margin)", [.05, .055, .06, .065, .07], lambda p, v: hk(p, wacc=v), ALL),
    ("Project IRR margin over WACC", [.01, .015, .02, .025, .03], lambda p, v: hk(p, margin=v), ALL),
    ("Equity IRR hurdle", [.09, .095, .10, .105, .11, .115, .12], lambda p, v: hk(p, eq=v), ALL),
    ("Gearing (WACC fixed at 6%)", [.5, .6, .7, .8, .85], lambda p, v: dict(debt=v), ALL),
    ("Gearing (WACC recomputed, Ke 11%)", [.5, .6, .7, .8, .85],
     lambda p, v: hk(p, wacc=wacc_from_gearing(p, v), debt=v), ALL),
    ("Capture rate", [.80, .85, .90, .96, 1.0], lambda p, v: dict(capture=v), ALL),
    ("PPA price (DKK/MWh)", [400, 458, 500, 548.54, 600, 639, 700], lambda p, v: dict(ppa_price=v), ("Auction 2",)),
    ("H2 sale price (DKK/kg)", [20, 30, 40, 50, 60], lambda p, v: dict(h2_price_dkk_kg=v), ("Auction 3",)),
]


def sweeps():
    rows = []
    for au in ALL:
        make, solve = AUCTIONS[au]
        p0 = make()
        for name, values, fn, applies in SWEEPS:
            if au not in applies:
                continue
            for v in values:
                r = solve(replace(p0, **fn(p0, v)))
                rows.append(dict(auction=au, sweep=name, value=v, **{k: r[k] for k in
                                 ("bid", "binding", "strike_npv", "strike_dscr", "strike_proj", "strike_eq", "support")},
                                 **({"points": r['points']} if au == "Auction 3" else {})))
    return pd.DataFrame(rows)


def plot_sweeps(sw, fname):
    names = [s[0] for s in SWEEPS]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, name in zip(axes.ravel(), names):
        sub = sw[sw.sweep == name]
        for au, col in zip(ALL, ("#3C78B4", "#E09F3E", "#2A7F62")):
            s = sub[sub.auction == au]
            if len(s):
                ax.plot(s.value, s.bid, marker="o", ms=4, color=col, label=au)
        ax.set_title(name, fontsize=10); ax.grid(alpha=.3); ax.set_ylabel("Bid (DKK/MWh)")
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fname, dpi=170); plt.close(fig)


# ---------------------------------------------------------------------
# 3. TWO-WAY GRIDS
# ---------------------------------------------------------------------
def grid_margin_eq(au, margins=(.01, .015, .02, .025, .03), eqs=(.09, .10, .11, .12)):
    make, solve = AUCTIONS[au]
    p0 = make()
    bid = pd.DataFrame(index=[f"margin +{m*100:.1f}pp" for m in margins], columns=[f"Ke {e*100:.0f}%" for e in eqs], dtype=float)
    who = bid.astype(object).copy()
    for m in margins:
        for e in eqs:
            r = solve(replace(p0, **hk(p0, margin=m, eq=e)))
            bid.loc[f"margin +{m*100:.1f}pp", f"Ke {e*100:.0f}%"] = r['bid']
            who.loc[f"margin +{m*100:.1f}pp", f"Ke {e*100:.0f}%"] = r['binding']
    return bid, who


def grid_wacc_gearing(au, waccs=(.05, .055, .06, .065, .07), debts=(.5, .6, .7, .8)):
    make, solve = AUCTIONS[au]
    p0 = make()
    out = pd.DataFrame(index=[f"WACC {w*100:.1f}%" for w in waccs], columns=[f"debt {d*100:.0f}%" for d in debts], dtype=float)
    for w in waccs:
        for d in debts:
            out.loc[f"WACC {w*100:.1f}%", f"debt {d*100:.0f}%"] = solve(replace(p0, **hk(p0, wacc=w, debt=d)))['bid']
    return out


def grid_capex_spot(au, mults=(0.8, 0.9, 1.0, 1.1, 1.2)):
    make, solve = AUCTIONS[au]
    p0 = make()
    out = pd.DataFrame(index=[f"CAPEX x{c:.1f}" for c in mults], columns=[f"spot x{s:.1f}" for s in mults], dtype=float)
    for c in mults:
        for s in mults:
            out.loc[f"CAPEX x{c:.1f}", f"spot x{s:.1f}"] = solve(replace(p0, capex_mult=c, spot_mult=s))['bid']
    return out


# ---------------------------------------------------------------------
# 4. SCENARIOS
# ---------------------------------------------------------------------
def scenarios(au):
    make, solve = AUCTIONS[au]
    p0 = make()
    scen = {
        "Optimistic (CAPEX -10%, OPEX -10%)": dict(capex_mult=0.9, opex_mult=0.9),
        "Base": {},
        "Stress (CAPEX +20%, OPEX +20%, capture 0.90, wake -2 pp, sigma 12%)":
            dict(capex_mult=1.2, opex_mult=1.2, capture=0.90, cv=0.12, **wake(au, 0.02)),
        "Severe (stress + spot -20%)":
            dict(capex_mult=1.2, opex_mult=1.2, capture=0.90, cv=0.12, spot_mult=0.8, **wake(au, 0.02)),
    }
    base = solve(p0)
    rows = []
    for name, kw in scen.items():
        r = solve(replace(p0, **kw))
        rows.append(dict(auction=au, scenario=name, bid=r['bid'], floor=r['floor'], binding=r['binding'],
                         bid_vs_base=r['bid'] - base['bid'], support_bn=r['support']))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 5. CAPACITY vs WAKE, and Auction 2: PPA price x wake -> best number of turbines
# ---------------------------------------------------------------------
def capacity_vs_wake(au, drops=(0.0, 0.01, 0.02, 0.03, 0.04)):
    """CF loss at the maximum density (85 WTG); it grows linearly from 0 at 58 WTG (as in Params2.cf_drop_max)."""
    make, solve = AUCTIONS[au]
    p0 = make()
    if au == "Auction 1":
        variants = {n: replace(p0, cap_mw=n * 14.0) for n in (58, 72, 85)}
    elif au == "Auction 2":
        variants = {n: replace(p0, n_turb=n) for n in (58, 72, 85)}
    else:   # Auction 3: electrolyser fixed, extra merchant turbines on top (72 / 79 / 85 WTG)
        b = a3.Params3(); ranking, steel, _, _ = a3.env_ranking(b)
        variants = {}
        for lvl in (0, 1, 2):
            p = a3.make_params(b, 200, 5, 35000, 0.05, ranking, steel, lvl=lvl)
            variants[p.n_turb] = p
    out = pd.DataFrame(index=[f"CF -{d*100:.0f} pp" for d in drops], columns=[f"{n} WTG" for n in variants], dtype=float)
    for d in drops:
        for n, p in variants.items():
            if au == "Auction 1":
                frac = float(np.clip((n - 58) / (85 - 58), 0.0, 1.0))
                kw = dict(prod_mult=(0.525 - d * frac) / 0.525)
            else:
                kw = dict(cf_drop_max=d)
            out.loc[f"CF -{d*100:.0f} pp", f"{n} WTG"] = solve(replace(p, **kw))['bid']
    return out


def a2_ppa_wake_best(prices=(458, 500, 548.54, 600, 639), drops=(0.0, 0.02, 0.04)):
    """For every PPA price and wake loss: best number of turbines (lowest bid) and the bid."""
    p0 = base_a2()
    rows = []
    for pr in prices:
        for d in drops:
            res = [(n, solve2(replace(p0, n_turb=n, ppa_price=pr, cf_drop_max=d))['bid']) for n in range(58, N_FULL + 1)]
            n_best, b_best = min(res, key=lambda t: t[1])
            rows.append(dict(ppa_price=pr, wake_pp=d * 100, best_n=n_best, best_bid=b_best,
                             bid_at_58=res[0][1], bid_at_85=res[-1][1]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 6. SCREENING: every numeric input +/-10%
# ---------------------------------------------------------------------
SCREEN_COMMON = ["capex_mw", "fom_kw", "vom", "decom_mw", "infl", "tax", "wacc", "debt", "rc", "ro", "tenor",
                 "dscr_min", "cv", "pg_share", "pg_fee", "dep_years", "cf", "spot_mult", "lim",
                 "target_proj_irr", "target_eq_irr"]
SCREEN_EXTRA = {"Auction 1": [], "Auction 2": ["ppa_price", "ppa_years"],
                "Auction 3": ["elec_capex_base_eur_kw", "elec_om_pct", "elec_eff_kwh_kg", "h2_price_dkk_kg",
                              "elec_life", "elec_repl_pct", "usd_dkk", "eur_dkk", "noise_cost_meur",
                              "marine_cost_mdkk", "steel_t_per_mw", "elec_degradation"]}


def screening(au, rel=0.10):
    make, solve = AUCTIONS[au]
    p0 = make()
    base = solve(p0)
    rows = []
    for name in SCREEN_COMMON + SCREEN_EXTRA[au]:
        v = getattr(p0, name, None)
        if v is None or isinstance(v, (str, bool)):
            continue
        if isinstance(v, int):
            step = max(1, int(round(abs(v) * rel)))
            lo_v, hi_v = v - step, v + step
        else:
            lo_v, hi_v = v * (1 - rel), v * (1 + rel)
        if name == "wacc":                                   # keep the project hurdle at WACC + margin
            lo_kw, hi_kw = hk(p0, wacc=lo_v), hk(p0, wacc=hi_v)
        else:
            lo_kw, hi_kw = {name: lo_v}, {name: hi_v}
        lo, hi = solve(replace(p0, **lo_kw)), solve(replace(p0, **hi_kw))
        rows.append(dict(parameter=name, base_value=v, low_value=lo_v, high_value=hi_v,
                         bid_low=lo['bid'], bid_high=hi['bid'],
                         pct_low=100 * (lo['bid'] / base['bid'] - 1), pct_high=100 * (hi['bid'] / base['bid'] - 1),
                         swing=abs(hi['bid'] - lo['bid'])))
    return base, pd.DataFrame(rows).sort_values("swing", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------
# 7. AUCTION 3: electrolyser size vs H2 price
# ---------------------------------------------------------------------
def a3_electrolyser_vs_h2(prices=(20, 30, 40, 50, 60)):
    b = a3.Params3(); ranking, steel, _, _ = a3.env_ranking(b)
    rows = []
    for h2 in prices:
        for E in (0, 50, 100, 150, 200):
            p = a3.make_params(b, E, 5, 35000, 0.05, ranking, steel, lvl=2, h2_price_dkk_kg=float(h2))
            r = solve3(p)
            rows.append(dict(h2_price=h2, elec_mw=E, bid=r['bid'], price_pts=r['price_pts'], points=r['points']))
    df = pd.DataFrame(rows)
    best = df.loc[df.groupby("h2_price")["points"].idxmax()][["h2_price", "elec_mw", "bid", "points"]]
    return df, best


# ---------------------------------------------------------------------
# 8. CAPACITY ECONOMICS: how much of the CAPEX is fixed (grid sized for 1,200 MW)? Drives the gain from overplanting
# ---------------------------------------------------------------------
def split_for(f):
    """COST_SPLIT with total fixed share f (base 0.36 = development + electrical + export cables)."""
    fixed = ("Project development", "Electrical parts", "Export cables")
    if f <= 0.36:
        vf, vs = 1 - f / 0.36, 1.0
    else:
        vf, vs = 0.0, 1 - (f - 0.36) / 0.64
    return tuple((n, sh, (vf if n in fixed else vs)) for n, sh, _ in a2.COST_SPLIT)


def fixed_share_sensitivity(fs=(0.20, 0.36, 0.50, 0.65)):
    rows = []
    for f in fs:
        p1 = base_a1(); p2 = base_a2(); p3 = base_a3()
        small3 = a3.make_params(a3.Params3(), 200, 5, 35000, 0.05, *a3.env_ranking(a3.Params3())[:2], lvl=0)
        r = dict(fixed_share=f)
        r["A1 58 WTG"] = solve1(replace(p1, cap_mw=58 * 14.0, fixed_share=f))['bid']
        r["A1 85 WTG"] = solve1(replace(p1, fixed_share=f))['bid']
        r["A2 58 WTG"] = solve2(replace(p2, n_turb=58, cost_split=split_for(f)))['bid']
        r["A2 85 WTG"] = solve2(replace(p2, cost_split=split_for(f)))['bid']
        r["A3 72 WTG"] = solve3(replace(small3, cost_split=split_for(f)))['bid']
        r["A3 85 WTG"] = solve3(replace(p3, cost_split=split_for(f)))['bid']
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)
    all_scen = []
    for k, au in enumerate(ALL):
        base, tdf = tornado(au)
        print(f"\n{'='*22} {au}: base bid {base['bid']:.1f} DKK/MWh (binding {base['binding']}, floor {base['floor']:.1f}) {'='*22}")
        print("-- Tornado --")
        print(tdf[["parameter", "bid_low", "bid_high", "floor_low", "floor_high", "binding_low", "binding_high", "swing"]]
              .round(1).to_string(index=False))
        tdf.to_csv(f"sens_tornado_{k+1}.csv", index=False)
        plot_tornado(au, base, tdf, f"sens_tornado_auction{k+1}.png")

        sc = scenarios(au); all_scen.append(sc)
        print(f"\n-- Scenarios --")
        print(sc.drop(columns="auction").round(1).to_string(index=False))

        bid, who = grid_margin_eq(au)
        print("\n-- Bid: project IRR margin (rows) x equity IRR hurdle (columns) --")
        print(bid.round(0).to_string()); print("binding:"); print(who.to_string())
        bid.to_csv(f"sens_margin_equity_{k+1}.csv")
        wg = grid_wacc_gearing(au)
        print("\n-- Bid: WACC (rows, hurdle = WACC+2pp) x debt share (columns) --")
        print(wg.round(0).to_string()); wg.to_csv(f"sens_wacc_gearing_{k+1}.csv")
        cs = grid_capex_spot(au); cs.to_csv(f"sens_capex_spot_{k+1}.csv")
        print("\n-- Bid: CAPEX x spot --"); print(cs.round(0).to_string())

        cw = capacity_vs_wake(au)
        print("\n-- Bid by capacity and wake loss --"); print(cw.round(1).to_string())
        cw.to_csv(f"sens_capacity_wake_{k+1}.csv")

        base_s, sdf = screening(au)
        print("\n-- Screening: all numeric inputs +/-10% (sorted by bid swing) --")
        print(sdf[["parameter", "base_value", "bid_low", "bid_high", "pct_low", "pct_high", "swing"]].round(3).to_string(index=False))
        sdf.to_csv(f"sens_screening_{k+1}.csv", index=False)
        print("No effect on the bid (< 0.5 DKK/MWh swing):", ", ".join(sdf[sdf.swing < 0.5].parameter) or "none")

    pd.concat(all_scen).to_csv("sens_scenarios.csv", index=False)

    sw = sweeps(); sw.to_csv("sens_sweeps.csv", index=False)
    plot_sweeps(sw, "sens_sweeps.png")
    print("\n" + "=" * 22 + " SWEEPS (bid, with the four criterion strikes) " + "=" * 22)
    for name, *_ in SWEEPS:
        sub = sw[sw.sweep == name]
        print(f"\n-- {name} --")
        print(sub[["auction", "value", "bid", "binding", "strike_npv", "strike_dscr", "strike_proj", "strike_eq"]]
              .round(3).to_string(index=False))

    ppa = a2_ppa_wake_best(); ppa.to_csv("sens_a2_ppa_wake.csv", index=False)
    print("\n-- Auction 2: PPA price x wake loss -> best number of turbines --")
    print(ppa.round(1).to_string(index=False))

    fs = fixed_share_sensitivity(); fs.to_csv("sens_fixed_share.csv", index=False)
    print("\n-- Capacity economics: bid at small vs maximum capacity for different fixed shares of CAPEX --")
    print(fs.round(2).to_string(index=False))

    e_df, e_best = a3_electrolyser_vs_h2()
    print("\n-- Auction 3: electrolyser size vs H2 price --")
    print(e_df.pivot(index="h2_price", columns="elec_mw", values="bid").round(0).to_string())
    print(e_best.round(1).to_string(index=False))
    e_df.to_csv("sens_a3_electrolyser_h2.csv", index=False)
    print("\nSaved: sens_*.csv and sens_tornado_auction1-3.png, sens_sweeps.png")