# Feasibility-study-of-Hesselo-Offshore-Wind-Farm
# Hesselø Offshore Wind Farm — Feasibility Analysis & Bidding Strategy

A techno-economic, financial, and socio-economic feasibility study for the **Hesselø Offshore Wind Farm** (Kattegat, Denmark), evaluating bidding strategies across three auction designs under the **DTU Course 46205: Feasibility Studies of Energy Projects** (2026).

---

## Project Overview

- **Location:** Kattegat, ~30 km from coast, ~50 km from onshore substation (water depth ~20–35 m, monopile foundations).
- **Grid Connection:** 1,200 MW | **Installed Capacity:** Up to 1,190 MW (85 × **SG 14-236 DD**, 14 MW turbines).
- **Capacity Factor:** 52.5% net (P50) | **Annual Generation:** ~5.5 TWh/yr (at 1,190 MW).
- **Timeline:** Construction 2026–2031 | **COD:** 2032 | **Lifetime:** 25 years.
- **Cost Base:** Turbines, foundations, array & export cables, offshore substation, onshore substation (paid by bidder), development, and decommissioning.

---

## Auction Designs & Bidding Results

A bid is defined as the lowest strike price that satisfies all four investment criteria:
1. **Profitability:** $\text{NPV} \ge 0$ (P50, real/nominal 2026 evaluation, WACC = 6%)
2. **Bankability:** Sculpted 20-year debt, $\text{DSCR} \ge 1.2$ at P75
3. **Project Return:** Project IRR $\ge 7\%$ ($\text{WACC} + 1\text{ pp}$)
4. **Equity Return:** Equity IRR $\ge 10\%$ (bank-case cash flows)

| Auction | Design | Recommended Bid (nominal DKK/MWh) | Break-even (NPV = 0) | Net State Support (real 2026 DKK) | Binding Criterion | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Auction 1** | 20-yr Two-Sided CfD (Cap: 21.9 bn DKK) | **401** | 286 | -21.6 bn | Equity IRR | **Bid** |
| **Auction 2** | 20-yr CfD (800 MW) + 10-yr PPA (390 MW @ 555 DKK/MWh) | **424** | 310 | -20.3 bn | Equity IRR | **Bid** |
| **Auction 3** | Multi-Criteria CfD (Price 30, Env 30, Hybrid 20, Social 20) | **608** | 496 | -10.3 bn | Project IRR | **Bid (if H2 buyer)** |

> **Note:** Negative net state support indicates net payback **to the Danish state** over the contract lifetime.  
> **Real-world benchmark:** Vattenfall won the actual Hesselø tender at **542 DKK/MWh** (August 2026).

---

## Key Technical & Financial Assumptions

| Parameter | Value |
| :--- | :--- |
| **CAPEX** | 18.45 m DKK/MW (17.8 + 0.65 onshore substation) |
| **O&M** | 254 DKK/kW/yr fixed, 25.7 DKK/MWh variable |
| **Decommissioning** | 3.0 m DKK/MW |
| **Financing** | 70% debt, 20-year tenor, 4% construction / 5% operation interest |
| **Corporate Tax / Inflation** | 22% / 2% |
| **Spot Prices (real 2026)** | 632 (2026), 585 (2030), 467 (2035), 725 (2050) DKK/MWh |
| **Electrolyser (Auction 3)** | 200 MW PEM onshore, 1,700 EUR/kW, 66.5 kWh/kg, 1%/yr degradation, H2 price: 40 DKK/kg |

---

## Socio-Economic & Environmental Highlights

Discounted at **3.5%** (Danish Ministry of Finance guidelines), with a social cost of carbon of **1,500 DKK/tCO₂**:

| Metric (bn DKK, real 2026) | Auction 1 & 2 | Auction 3 |
| :--- | :---: | :---: |
| **Net Avoided $\text{CO}_2$ (Mt)** | 47.9 | 39.8 |
| **Socio-Economic NPV** | **103.8** | **84.9** |
| **Resource Cost per $\text{tCO}_2$ (DKK)** | 949 | 1,351 |
| **State Support per $\text{tCO}_2$ (DKK)** | -451 / -424 | -259 |

- **Auction 3 Package (70 non-price points + price):** Full recyclable blades, bird protection, green steel, noise reduction, suction bucket foundations, 200 MW electrolyser, community fund (35,000 DKK/MW/yr), and 5% coastal community co-ownership.

---

## Sensitivity Analysis & Key Risks

- **Biggest Bid Movers:** Return hurdle (+1 to +3 pp adds +203 to +238 DKK/MWh), wind capture rate (0.85 adds +159 to +188), and CAPEX (±20% shifts ±139 to ±176).
- **Overplanting Lever:** Overplanting from 800 MW to 1,190 MW reduces the Auction 1 bid from **579** to **401 DKK/MWh** and remains optimal up to 4 pp wake loss.
- **Hydrogen Sensitivity (Auction 3):** The electrolyser breaks even at roughly **~69 DKK/kg $\text{H}_2$**. Without a confirmed off-taker above 40 DKK/kg, scaling down the electrolyser is recommended.
- **Stress Case** (CAPEX +20%, OPEX +20%, capture 0.90, wake -2 pp, $\sigma$ 12%): Bids rise to **762**, **766**, and **986 DKK/MWh**.

---

## Repository Structure

```text
├── README.md
├── Hesselo_presentation_v3.pptx   # Final executive presentation
└── [model/spreadsheet files]      # Supporting financial & techno-economic calculations
```

*(Note: Keep third-party course guideline PDFs out of public repositories if restricted by course policy.)*

---

## Team — Group 26 (DTU 46205)

- **Avatangelos Georgios**
- **Kastas Evangelos**
- **Panagopoulos Filippos**
- **Kaparis Theofilos Alexios**

---

## Key References

- Danish Energy Agency (Energistyrelsen) — *Technology Data for Offshore Wind & Hydrogen Electrolysis*
- Lee, J.C.Y. & Fields, M.J. (2021) — *Wind Energy Science*
- Bonou, A., Laurent, A., & Olsen, S.I. (2016) — *Life Cycle Assessment of Offshore Wind Energy*, Applied Energy
- Finansministeriet (2021) & Klimarådet — *Socio-economic discount rate and $\text{CO}_2$ pricing*
- offshoreWIND.biz (Aug 2026) — *Vattenfall Hesselø tender benchmark*
