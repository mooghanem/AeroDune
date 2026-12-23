from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np

app = FastAPI(title="AeroDune V2 API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Physical constants for North Sinai silica sand
RHO_AIR = 1.225          # kg/m^3
RHO_SAND = 2650.0        # kg/m^3
G = 9.81                 # m/s^2
D_GRAIN = 0.00025        # 0.25 mm median grain diameter (m)
KAPPA = 0.4              # von Karman constant
Z0 = 0.0005              # Surface roughness length (m)
Z_REF = 10.0             # Standard meteorological wind height (m)
C_BAGNOLD = 1.8          # Naturally graded dune sand constant
D_REF = 0.00025          # Standard reference grain diameter (m)
POROSITY = 0.4           # Dune sand bed porosity

# Critical threshold shear velocity (Bagnold)
U_STAR_T = 0.1 * np.sqrt(((RHO_SAND - RHO_AIR) / RHO_AIR) * G * D_GRAIN)

class SimRequest(BaseModel):
    wind_speed_10m: float = 11.5     # m/s at 10m height
    days: int = 30
    windbreak_reduction: float = 0.0 # 0.0 (none) to 0.75 (dense shelterbelt)
    silica_million_tons: float = 3.5
    scenario: str = "base"           # conservative | base | optimistic

@app.post("/api/simulate")
def simulate(req: SimRequest):
    # 1. Logarithmic wind profile -> friction velocity u*
    u_effective = req.wind_speed_10m * (1.0 - req.windbreak_reduction)
    u_star = (u_effective * KAPPA) / np.log(Z_REF / Z0)

    # 2. Bagnold saltation flux q (kg / m / s)
    if u_star > U_STAR_T:
        q_mass = (
            C_BAGNOLD
            * np.sqrt(D_GRAIN / D_REF)
            * (RHO_AIR / G)
            * (u_star ** 3)
            * (1.0 - (U_STAR_T / u_star) ** 2)
        )
    else:
        q_mass = 0.0

    q_vol_per_day = (q_mass / (RHO_SAND * (1.0 - POROSITY))) * 86400.0 # m^3 / m / day
    total_vol_moved = q_vol_per_day * req.days

    # 3. 1D/2D simplified Exner dune crest migration profile (20 cells, 50m each)
    x = np.linspace(0, 1000, 20)
    dx = x[1] - x[0]
    elevation = 4.0 + 12.0 * np.exp(-((x - 350) / 140.0) ** 2) # initial dune profile (m)
    dq_dx = np.gradient(q_vol_per_day * (1.0 + 0.02 * elevation), dx)
    dh_dt = -dq_dx / (1.0 - POROSITY)
    new_elevation = np.maximum(0.0, elevation + dh_dt * req.days * 8.0)

    # 4. Road clearing cost saved vs no-windbreak baseline
    u_star_base = (req.wind_speed_10m * KAPPA) / np.log(Z_REF / Z0)
    q_base = (
        C_BAGNOLD * np.sqrt(D_GRAIN / D_REF) * (RHO_AIR / G)
        * (u_star_base ** 3) * max(0.0, 1.0 - (U_STAR_T / u_star_base) ** 2)
        if u_star_base > U_STAR_T else 0.0
    )
    reduction_pct = (1.0 - (q_mass / q_base)) * 100.0 if q_base > 0 else 0.0

    # 5. Silica economic valuation with scenario sensitivity
    multipliers = {
        "conservative": 265.0, # $/ton net value-add
        "base": 335.0,         # matches $1.1725B on 3.5M tons
        "optimistic": 410.0,
    }
    net_per_ton = multipliers.get(req.scenario, 335.0)
    net_value_usd_b = (req.silica_million_tons * 1e6 * net_per_ton) / 1e9
    egypt_gdp_pct = (net_value_usd_b / 380.0) * 100.0

    return {
        "u_star": round(float(u_star), 3),
        "u_star_threshold": round(float(U_STAR_T), 3),
        "saltation_active": bool(u_star > U_STAR_T),
        "flux_m3_per_m_day": round(float(q_vol_per_day), 4),
        "total_vol_m3_per_m": round(float(total_vol_moved), 2),
        "flux_reduction_pct": round(float(reduction_pct), 1),
        "x_meters": x.tolist(),
        "initial_elevation": np.round(elevation, 2).tolist(),
        "final_elevation": np.round(new_elevation, 2).tolist(),
        "net_value_add_usd_b": round(float(net_value_usd_b), 4),
        "egypt_gdp_contribution_pct": round(float(egypt_gdp_pct), 3),
        "scenario": req.scenario,
    }
