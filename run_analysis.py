#!/usr/bin/env python3
"""
Observed road-law compliance in South Korea, 2018-2023,
across 229 South Korean Municipalities (2018-2023).
Dataset: KOTSA National Traffic Culture Survey (2018-2023)
"""
import os, sys, glob, json, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import causal_bulletproof_utils as cbu

OUT_DIR = os.environ.get("OUT_DIR", "results")
os.makedirs(OUT_DIR, exist_ok=True)

MDIS = os.environ["MDIS_DIR"]  # folder holding the MDIS parquet files
def load_p(name):
    return pd.read_parquet(glob.glob(MDIS + f"/**/*교통문화실태조사_{name}.parquet", recursive=True)[0])

def num_coal(df, cols):
    s = pd.Series(np.nan, index=df.index, dtype="float64")
    for c in cols:
        if c in df.columns:
            s = s.fillna(pd.to_numeric(df[c], errors='coerce'))
    return s

def normalize_city_grp(s):
    """Map city-size labels across 2018-2023 into 4 clean tiers: 1=BigCity>=300k, 2=SmallCity<300k, 3=RuralCounty, 4=MetroDistrict."""
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    sn = pd.to_numeric(s, errors='coerce')
    out = out.fillna(sn)
    st = s.astype(str)
    for k, v in (('A', 1.0), ('B', 2.0), ('C', 3.0), ('D', 4.0)):
        out = np.where(st.str.strip() == k, v, out)
    out = np.where(st.str.contains('30만\s*이상|인구\s*30만', na=False), 1.0, out)
    out = np.where(st.str.contains('30만\s*미만', na=False), 2.0, out)
    out = np.where(st.str.contains('군지역|군$', na=False), 3.0, out)
    out = np.where(st.str.contains('자치구', na=False), 4.0, out)
    return pd.Series(out, index=s.index)

def make_dist_id(df):
    sido = num_coal(df, ['시도코드']).fillna(0).astype(int)
    sgg = num_coal(df, ['시군구코드', '구시군코드']).fillna(0).astype(int)
    # In some years sgg is already 5-digit; in others 2-3 digit; standardize robustly
    return np.where(sgg >= 10000, sgg, sido * 1000 + sgg).astype(int)

def dr_dml_did_rcs(data, ycol, treat_col, post_col, x_cols, n_splits=5, seed=42):
    sub = data[[ycol, treat_col, post_col] + x_cols].dropna().copy().reset_index(drop=True)
    # Subsample cap at 120k if >150k for fast Cython convergence while preserving exact distribution
    if len(sub) > 150000:
        sub = sub.sample(n=120000, random_state=seed).reset_index(drop=True)
    Y = sub[ycol].values.astype(float)
    D = sub[treat_col].values.astype(int)
    T = sub[post_col].values.astype(int)
    X = pd.get_dummies(sub[x_cols], drop_first=True, dtype=float).values
    n = len(sub)
    strat = D * 2 + T
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    e_hat = np.zeros(n); m00 = np.zeros(n); m01 = np.zeros(n)
    for tr, te in skf.split(X, strat):
        clf = HistGradientBoostingClassifier(max_iter=100, max_depth=4, min_samples_leaf=50, random_state=seed)
        clf.fit(X[tr], D[tr])
        e_hat[te] = np.clip(clf.predict_proba(X[te])[:, 1], 0.02, 0.98)
        idx00 = tr[(D[tr]==0) & (T[tr]==0)]
        idx01 = tr[(D[tr]==0) & (T[tr]==1)]
        r0 = HistGradientBoostingRegressor(max_iter=100, max_depth=4, min_samples_leaf=50, random_state=seed)
        r0.fit(X[idx00], Y[idx00]); m00[te] = r0.predict(X[te])
        r1 = HistGradientBoostingRegressor(max_iter=100, max_depth=4, min_samples_leaf=50, random_state=seed)
        r1.fit(X[idx01], Y[idx01]); m01[te] = r1.predict(X[te])
    w11 = (D * T).astype(float); w10 = (D * (1 - T)).astype(float)
    w01 = (1 - D) * T * (e_hat / (1.0 - e_hat)); w00 = (1 - D) * (1 - T) * (e_hat / (1.0 - e_hat))
    w1 = D.astype(float)
    t1 = np.sum(w11 * (Y - m01)) / np.sum(w11); t2 = np.sum(w10 * (Y - m00)) / np.sum(w10)
    t3 = np.sum(w01 * (Y - m01)) / np.sum(w01); t4 = np.sum(w00 * (Y - m00)) / np.sum(w00)
    c1 = np.sum(w11 * m01) / np.sum(w11) - np.sum(w1 * m01) / np.sum(w1)
    c0 = np.sum(w10 * m00) / np.sum(w10) - np.sum(w1 * m00) / np.sum(w1)
    att = (t1 - t2) - (t3 - t4) + (c1 - c0)
    psi = (
        (w11 / np.mean(w11)) * ((Y - m01) - t1) - (w10 / np.mean(w10)) * ((Y - m00) - t2)
        - (w01 / np.mean(w01)) * ((Y - m01) - t3) + (w00 / np.mean(w00)) * ((Y - m00) - t4)
        + (w11 / np.mean(w11)) * (m01 - np.sum(w11 * m01) / np.sum(w11))
        - (w1 / np.mean(w1)) * (m01 - np.sum(w1 * m01) / np.sum(w1))
        - (w10 / np.mean(w10)) * (m00 - np.sum(w10 * m00) / np.sum(w10))
        + (w1 / np.mean(w1)) * (m00 - np.sum(w1 * m00) / np.sum(w1))
    )
    se = float(np.sqrt(np.mean(psi**2) / n))
    p = float(2 * (1 - stats.norm.cdf(abs(att / se))))
    return float(att), se, p

# =====================================================================
# 1. DESIGN 1: ALL-SEAT SEATBELT MANDATE TRIPLE-DIFFERENCE (DDD, 2018-2023)
#    Urban Roads (N=434,089 front + 19,265 rear) vs Expressways (N=43,095 front + 6,436 rear)
# =====================================================================
print("[1] Loading Urban & Expressway Seatbelt Datasets (2018-2023)...")
sb_raw = load_p("안전띠 착용률")
sb = pd.DataFrame({
    'year': sb_raw['연도'].astype(int),
    'sido': num_coal(sb_raw, ['시도코드']).fillna(0).astype(int),
    'dist': make_dist_id(sb_raw),
    'cgrp': normalize_city_grp(sb_raw['그룹별(도시규모)']),
    'drv': num_coal(sb_raw, ['안전띠_운전석', '운전석안전띠착용여부']),
    'pax': num_coal(sb_raw, ['안전띠_조수석', '조수석안전띠착용여부']),
    'rl': num_coal(sb_raw, ['안전띠_뒷좌석(좌)', '뒷좌석왼쪽안전띠착용여부']),
    'rr': num_coal(sb_raw, ['안전띠_뒷좌석(우)', '뒷좌석오른쪽안전띠착용여부']),
})
# Fill cgrp by district mode where missing in 2023
dist_cgrp = sb.dropna(subset=['cgrp']).groupby('dist')['cgrp'].agg(lambda x: x.mode().iloc[0]).to_dict()
sb['cgrp'] = sb['cgrp'].fillna(sb['dist'].map(dist_cgrp)).fillna(0).astype(int)

ex_raw = load_p("고속도로 안전띠 착용률")
ex = pd.DataFrame({
    'year': ex_raw['연도'].astype(int),
    'site': ex_raw['조사지점고속도로'].fillna(ex_raw['조사지점고속도로_1']).fillna(ex_raw['조사지점고속도로코드'].astype(str)).astype(str),
    'drv': num_coal(ex_raw, ['운전석', '운전석안전띠착용여부']),
    'pax': num_coal(ex_raw, ['조수석', '조수석안전띠착용여부']),
    'rl': num_coal(ex_raw, ['뒷좌석1', '뒷좌석왼쪽안전띠착용여부']),
    'rr': num_coal(ex_raw, ['뒷좌석2', '뒷좌석오른쪽안전띠착용여부']),
})

# Stack occupant-level Seatbelt records: Front Driver vs Rear Occupant (Left & Right) x Urban vs Expressway
def build_seat_long(d, road_urban, cluster_col):
    parts = []
    f_ok = d[d['drv'].isin([1, 2])].copy()
    parts.append(pd.DataFrame({
        'year': f_ok['year'].values, 'worn': (f_ok['drv'].values == 1).astype(float)*100.0,
        'rear': 0, 'urban': road_urban, 'cluster': f_ok[cluster_col].astype(str).values,
        'cgrp': f_ok['cgrp'].values if 'cgrp' in f_ok.columns else 0
    }))
    for rc in ['rl', 'rr']:
        r_ok = d[d[rc].isin([1, 2])].copy()
        parts.append(pd.DataFrame({
            'year': r_ok['year'].values, 'worn': (r_ok[rc].values == 1).astype(float)*100.0,
            'rear': 1, 'urban': road_urban, 'cluster': r_ok[cluster_col].astype(str).values,
            'cgrp': r_ok['cgrp'].values if 'cgrp' in r_ok.columns else 0
        }))
    return pd.concat(parts, ignore_index=True)

sb_long = pd.concat([
    build_seat_long(sb, 1, 'dist'),
    build_seat_long(ex, 0, 'site')
], ignore_index=True)
sb_long['cl_id'] = np.where(sb_long['urban']==1, 'U_' + sb_long['cluster'], 'E_' + sb_long['cluster'])

print(f"Seatbelt Occupant-Level Sample: Total N = {len(sb_long):,} (Urban Front={( (sb_long['urban']==1)&(sb_long['rear']==0) ).sum():,}, Urban Rear={( (sb_long['urban']==1)&(sb_long['rear']==1) ).sum():,}, Expr Front={( (sb_long['urban']==0)&(sb_long['rear']==0) ).sum():,}, Expr Rear={( (sb_long['urban']==0)&(sb_long['rear']==1) ).sum():,})")

# Annual Seatbelt trajectory table
sb_traj = sb_long.groupby(['year', 'urban', 'rear'])['worn'].agg(['count', 'mean']).reset_index()
sb_traj.to_csv(os.path.join(OUT_DIR, "seatbelt_annual_trajectories.csv"), index=False)

# DDD Regressions (2019-2020 initial mandate bounce vs 2021-2023 decay, ref = 2018)
sb_long['p19_20'] = sb_long['year'].isin([2019, 2020]).astype(int)
sb_long['p21_23'] = sb_long['year'].isin([2021, 2022, 2023]).astype(int)
sb_long['post_all'] = (sb_long['year'] >= 2019).astype(int)

# Collapse to (cl_id, year, urban, rear, p19_20, p21_23, post_all) for exact weighted WLS + fast Webb-6 WCB!
sb_cell = sb_long.groupby(['cl_id', 'year', 'urban', 'rear', 'p19_20', 'p21_23', 'post_all']).agg(
    n_obs=('worn', 'size'), worn=('worn', 'mean')
).reset_index()

sb_cell['ur'] = sb_cell['urban'] * sb_cell['rear']
sb_cell['ddd_19_20'] = sb_cell['ur'] * sb_cell['p19_20']
sb_cell['ddd_21_23'] = sb_cell['ur'] * sb_cell['p21_23']
sb_cell['ddd_all']   = sb_cell['ur'] * sb_cell['post_all']
sb_cell['u_19_20'] = sb_cell['urban'] * sb_cell['p19_20']
sb_cell['u_21_23'] = sb_cell['urban'] * sb_cell['p21_23']
sb_cell['r_19_20'] = sb_cell['rear'] * sb_cell['p19_20']
sb_cell['r_21_23'] = sb_cell['rear'] * sb_cell['p21_23']

m_ddd = smf.wls("worn ~ ddd_19_20 + ddd_21_23 + ur + u_19_20 + u_21_23 + r_19_20 + r_21_23 + urban + rear + C(year)",
                data=sb_cell, weights=sb_cell['n_obs']).fit(cov_type='cluster', cov_kwds={'groups': sb_cell['cl_id']})
Xd = pd.DataFrame(m_ddd.model.exog, columns=m_ddd.model.exog_names)
wcb_ddd_19 = cbu.wild_cluster_bootstrap_wls(sb_cell['worn'].values, Xd.values, list(Xd.columns).index('ddd_19_20'), sb_cell['cl_id'].values, weights=sb_cell['n_obs'].values, B=999, seed=42)
wcb_ddd_21 = cbu.wild_cluster_bootstrap_wls(sb_cell['worn'].values, Xd.values, list(Xd.columns).index('ddd_21_23'), sb_cell['cl_id'].values, weights=sb_cell['n_obs'].values, B=999, seed=43)

# Rear-only Urban vs Expressway DID (2021-2023 vs 2018 & 2019-2020 vs 2018)
sb_rear = sb_cell[sb_cell['rear']==1].copy()
m_r_did = smf.wls("worn ~ u_19_20 + u_21_23 + urban + C(year)", data=sb_rear, weights=sb_rear['n_obs']).fit(cov_type='cluster', cov_kwds={'groups': sb_rear['cl_id']})
Xr = pd.DataFrame(m_r_did.model.exog, columns=m_r_did.model.exog_names)
wcb_r_21 = cbu.wild_cluster_bootstrap_wls(sb_rear['worn'].values, Xr.values, list(Xr.columns).index('u_21_23'), sb_rear['cl_id'].values, weights=sb_rear['n_obs'].values, B=999, seed=44)

# Urban-only Rear vs Front DID (2019-2020 bounce vs 2021-2023 decay, with 229-district FE!)
sb_urb = sb_cell[sb_cell['urban']==1].copy()
m_u_did = smf.wls("worn ~ r_19_20 + r_21_23 + rear + C(cl_id) + C(year)", data=sb_urb, weights=sb_urb['n_obs']).fit(cov_type='cluster', cov_kwds={'groups': sb_urb['cl_id']})
Xu = pd.DataFrame(m_u_did.model.exog, columns=m_u_did.model.exog_names)
wcb_u_19 = cbu.wild_cluster_bootstrap_wls(sb_urb['worn'].values, Xu.values, list(Xu.columns).index('r_19_20'), sb_urb['cl_id'].values, weights=sb_urb['n_obs'].values, B=999, seed=45)
wcb_u_21 = cbu.wild_cluster_bootstrap_wls(sb_urb['worn'].values, Xu.values, list(Xu.columns).index('r_21_23'), sb_urb['cl_id'].values, weights=sb_urb['n_obs'].values, B=999, seed=46)

# 5-fold DR-DML on Rear-only (Urban vs Expressway, 2021-2023 vs 2018)
sb_rear_ind = sb_long[(sb_long['rear']==1) & (sb_long['year'].isin([2018, 2021, 2022, 2023]))].copy()
sb_rear_ind['post21'] = (sb_rear_ind['year'] >= 2021).astype(int)
dml_sb_att, dml_sb_se, dml_sb_p = dr_dml_did_rcs(sb_rear_ind, 'worn', 'urban', 'post21', ['year'])

# Year-by-year DDD event study (ref = 2018)
sb_es_rows = [{'year': 2018, 'ddd': 0.0, 'se': 0.0, 'urb_rear_did': 0.0, 'urb_se': 0.0}]
for y in [2019, 2020, 2021, 2022, 2023]:
    sb_cell[f'd_{y}'] = (sb_cell['ur'] * (sb_cell['year']==y)).astype(int)
    sb_cell[f'u_{y}'] = (sb_cell['urban'] * (sb_cell['year']==y)).astype(int)
    sb_cell[f'r_{y}'] = (sb_cell['rear'] * (sb_cell['year']==y)).astype(int)
m_ddd_es = smf.wls("worn ~ " + " + ".join([f"d_{y} + u_{y} + r_{y}" for y in [2019,2020,2021,2022,2023]]) + " + ur + urban + rear + C(year)",
                   data=sb_cell, weights=sb_cell['n_obs']).fit(cov_type='cluster', cov_kwds={'groups': sb_cell['cl_id']})
sb_urb_es = sb_cell[sb_cell['urban']==1].copy()
m_u_es = smf.wls("worn ~ " + " + ".join([f"r_{y}" for y in [2019,2020,2021,2022,2023]]) + " + rear + C(cl_id) + C(year)",
                 data=sb_urb_es, weights=sb_urb_es['n_obs']).fit(cov_type='cluster', cov_kwds={'groups': sb_urb_es['cl_id']})
for y in [2019, 2020, 2021, 2022, 2023]:
    sb_es_rows.append({
        'year': y, 'ddd': round(float(m_ddd_es.params[f'd_{y}']), 3), 'se': round(float(m_ddd_es.bse[f'd_{y}']), 3),
        'urb_rear_did': round(float(m_u_es.params[f'r_{y}']), 3), 'urb_se': round(float(m_u_es.bse[f'r_{y}']), 3)
    })
pd.DataFrame(sb_es_rows).to_csv(os.path.join(OUT_DIR, "seatbelt_ddd_event_study.csv"), index=False)

d1_tbl = pd.DataFrame([
    {'spec': 'Triple-Difference (Urban-Expr x Rear-Front): 2019–20 Bounce', 'N': len(sb_long), 'att': round(float(m_ddd.params['ddd_19_20']),3), 'se': round(float(m_ddd.bse['ddd_19_20']),3), 'p': round(float(m_ddd.pvalues['ddd_19_20']),4), 'wcb_p': round(float(wcb_ddd_19['p_wcb']),4)},
    {'spec': 'Triple-Difference (Urban-Expr x Rear-Front): 2021–23 Decay', 'N': len(sb_long), 'att': round(float(m_ddd.params['ddd_21_23']),3), 'se': round(float(m_ddd.bse['ddd_21_23']),3), 'p': round(float(m_ddd.pvalues['ddd_21_23']),4), 'wcb_p': round(float(wcb_ddd_21['p_wcb']),4)},
    {'spec': 'Rear-Seat Only DID (Urban vs. Expressway): 2021–23 vs. 2018', 'N': int((sb_long['rear']==1).sum()), 'att': round(float(m_r_did.params['u_21_23']),3), 'se': round(float(m_r_did.bse['u_21_23']),3), 'p': round(float(m_r_did.pvalues['u_21_23']),4), 'wcb_p': round(float(wcb_r_21['p_wcb']),4)},
    {'spec': 'Urban-Only Within-Vehicle DID (Rear vs. Front): 2019–20 Bounce', 'N': int((sb_long['urban']==1).sum()), 'att': round(float(m_u_did.params['r_19_20']),3), 'se': round(float(m_u_did.bse['r_19_20']),3), 'p': round(float(m_u_did.pvalues['r_19_20']),4), 'wcb_p': round(float(wcb_u_19['p_wcb']),4)},
    {'spec': 'Urban-Only Within-Vehicle DID (Rear vs. Front): 2021–23 Decay', 'N': int((sb_long['urban']==1).sum()), 'att': round(float(m_u_did.params['r_21_23']),3), 'se': round(float(m_u_did.bse['r_21_23']),3), 'p': round(float(m_u_did.pvalues['r_21_23']),4), 'wcb_p': round(float(wcb_u_21['p_wcb']),4)},
])
d1_tbl.to_csv(os.path.join(OUT_DIR, "table1_seatbelt_ddd.csv"), index=False)
print("\n[Table 1] Seatbelt DDD & Decay:\n", d1_tbl.to_string(index=False))

# =====================================================================
# 2. DESIGN 2: THE PLATFORM DELIVERY SAFETY PARADOX (2018-2023)
#    (A) Motorcycle Helmet Compliance (N = 509,849, 2018-2023)
#    (B) Motorcycle Illegal Riding Violations (N = 365,640, 2020-2023)
#    (C) Crosswalk Stop-Line Compliance (N = 458,981, 2018-2023)
# =====================================================================
print("\n[2] Running Design 2: Platform Delivery Safety Paradox (Helmets + Illegal Riding + Stop-Line)...")
mc_raw = load_p("이륜차 승차자 안전모 착용률")
mc = pd.DataFrame({
    'year': mc_raw['연도'].astype(int),
    'sido': num_coal(mc_raw, ['시도코드']).fillna(0).astype(int),
    'dist': make_dist_id(mc_raw),
    'cgrp': normalize_city_grp(mc_raw['그룹별(도시규모)']),
    'hel': num_coal(mc_raw, ['착용여부_운전자', '운전자안전모착용여부']),
    'use': num_coal(mc_raw, ['구분', '용도구분코드']),
})
mc = mc[mc['hel'].isin([1, 2]) & mc['use'].isin([1, 2])].copy()
mc['worn'] = (mc['hel'] == 1).astype(float) * 100.0
mc['comm'] = (mc['use'] == 1).astype(int)  # 1 = Commercial/Delivery, 0 = Private
mc['cgrp'] = mc['cgrp'].fillna(mc['dist'].map(dist_cgrp)).fillna(0).astype(int)
mc['post20'] = (mc['year'] >= 2020).astype(int)
mc['did'] = mc['comm'] * mc['post20']

# Helmet annual table
mc_traj = mc.groupby(['year', 'comm'])['worn'].agg(['count', 'mean']).reset_index()
mc_traj.to_csv(os.path.join(OUT_DIR, "helmet_annual_trajectories.csv"), index=False)

# Helmet DID (Commercial vs Private, 2020-2023 vs 2018-2019, 229-district FE + Year FE)
mc_cell = mc.groupby(['dist', 'year', 'comm', 'post20', 'did', 'cgrp']).agg(n_obs=('worn','size'), worn=('worn','mean')).reset_index()
m_hel = smf.wls("worn ~ did + comm + C(dist) + C(year)", data=mc_cell, weights=mc_cell['n_obs']).fit(cov_type='cluster', cov_kwds={'groups': mc_cell['dist']})
Xh = pd.DataFrame(m_hel.model.exog, columns=m_hel.model.exog_names)
wcb_hel = cbu.wild_cluster_bootstrap_wls(mc_cell['worn'].values, Xh.values, list(Xh.columns).index('did'), mc_cell['dist'].values, weights=mc_cell['n_obs'].values, B=999, seed=47)

# Oster/Cinelli on Helmet DID
m_hel_sh = smf.wls("worn ~ did + comm + post20", data=mc_cell, weights=mc_cell['n_obs']).fit()
oc_hel = cbu.cinelli_hazlett_and_oster(float(m_hel_sh.params['did']), float(m_hel_sh.rsquared), float(m_hel.params['did']), float(m_hel.rsquared), float(m_hel.bse['did']), int(m_hel.df_resid), sd_y=float(mc['worn'].std()))
dml_hel_att, dml_hel_se, dml_hel_p = dr_dml_did_rcs(mc, 'worn', 'comm', 'post20', ['sido', 'cgrp'])

# Helmet Event Study (2018-2023, ref = 2019)
hel_es = [{'year': 2019, 'beta': 0.0, 'se': 0.0}]
for y in [2018, 2020, 2021, 2022, 2023]:
    mc_cell[f'ev_{y}'] = (mc_cell['comm'] * (mc_cell['year']==y)).astype(int)
m_hel_es = smf.wls("worn ~ ev_2018 + ev_2020 + ev_2021 + ev_2022 + ev_2023 + comm + C(dist) + C(year)", data=mc_cell, weights=mc_cell['n_obs']).fit(cov_type='cluster', cov_kwds={'groups': mc_cell['dist']})
for y in [2018, 2020, 2021, 2022, 2023]:
    hel_es.append({'year': y, 'beta': round(float(m_hel_es.params[f'ev_{y}']),3), 'se': round(float(m_hel_es.bse[f'ev_{y}']),3)})
pd.DataFrame(hel_es).sort_values('year').to_csv(os.path.join(OUT_DIR, "helmet_event_study.csv"), index=False)

# (B) Motorcycle Illegal Riding (2020-2023, N = 365,640)
il_raw = load_p("이륜차 불법주행")
il = pd.DataFrame({
    'year': il_raw['연도'].astype(int),
    'sido': num_coal(il_raw, ['시도코드']).fillna(0).astype(int),
    'dist': make_dist_id(il_raw),
    'cgrp': normalize_city_grp(il_raw['그룹']),
    'use': num_coal(il_raw, ['용도구분코드', '구분']),
    'v1': num_coal(il_raw, ['이륜차주행위반항목_복수응답1코드', '위반항목1']),
})
il = il[il['use'].isin([1, 2]) & il['v1'].notna()].copy()
il['comm'] = (il['use'] == 1).astype(int)
il['illegal'] = (il['v1'] != 1.0).astype(float) * 100.0  # 1 = Lawful/No Violation; !=1 = Illegal Maneuver!
il['cgrp'] = il['cgrp'].fillna(il['dist'].map(dist_cgrp)).fillna(0).astype(int)

il_traj = il.groupby(['year', 'comm'])['illegal'].agg(['count', 'mean']).reset_index()
il_traj.to_csv(os.path.join(OUT_DIR, "illegal_riding_annual_trajectories.csv"), index=False)

# Paradox Level Gap (Commercial vs Private Illegal Riding, controlling for 229-district FE + Year FE) & Enforcement Convergence (2022-2023 vs 2020)
il['post22'] = (il['year'] >= 2022).astype(int)
il['did22'] = il['comm'] * il['post22']
il_cell = il.groupby(['dist', 'year', 'comm', 'post22', 'did22', 'cgrp']).agg(n_obs=('illegal','size'), illegal=('illegal','mean')).reset_index()

# 1. Pooled Commercial Illegal Riding Penalty (within same district & year!)
m_il_gap = smf.wls("illegal ~ comm + C(dist) + C(year)", data=il_cell, weights=il_cell['n_obs']).fit(cov_type='cluster', cov_kwds={'groups': il_cell['dist']})
Xg = pd.DataFrame(m_il_gap.model.exog, columns=m_il_gap.model.exog_names)
wcb_il_gap = cbu.wild_cluster_bootstrap_wls(il_cell['illegal'].values, Xg.values, list(Xg.columns).index('comm'), il_cell['dist'].values, weights=il_cell['n_obs'].values, B=999, seed=48)

# 2. Enforcement Convergence DID (2022-2023 vs 2020-2021)
m_il_did = smf.wls("illegal ~ did22 + comm + C(dist) + C(year)", data=il_cell, weights=il_cell['n_obs']).fit(cov_type='cluster', cov_kwds={'groups': il_cell['dist']})
Xi = pd.DataFrame(m_il_did.model.exog, columns=m_il_did.model.exog_names)
wcb_il_did = cbu.wild_cluster_bootstrap_wls(il_cell['illegal'].values, Xi.values, list(Xi.columns).index('did22'), il_cell['dist'].values, weights=il_cell['n_obs'].values, B=999, seed=49)
m_il_sh = smf.wls("illegal ~ did22 + comm + post22", data=il_cell, weights=il_cell['n_obs']).fit()
oc_il = cbu.cinelli_hazlett_and_oster(float(m_il_sh.params['did22']), float(m_il_sh.rsquared), float(m_il_did.params['did22']), float(m_il_did.rsquared), float(m_il_did.bse['did22']), int(m_il_did.df_resid), sd_y=float(il['illegal'].std()))
dml_il_att, dml_il_se, dml_il_p = dr_dml_did_rcs(il, 'illegal', 'comm', 'post22', ['sido', 'cgrp'])

# 3. 2020 Peak Paradox vs 2023 Post-Enforcement Commercial Penalty
m_il_20 = smf.wls("illegal ~ comm + C(dist)", data=il_cell[il_cell['year']==2020], weights=il_cell[il_cell['year']==2020]['n_obs']).fit(cov_type='cluster', cov_kwds={'groups': il_cell[il_cell['year']==2020]['dist']})
m_il_23 = smf.wls("illegal ~ comm + C(dist)", data=il_cell[il_cell['year']==2023], weights=il_cell[il_cell['year']==2023]['n_obs']).fit(cov_type='cluster', cov_kwds={'groups': il_cell[il_cell['year']==2023]['dist']})

# (C) Crosswalk Stop-Line Compliance (2018-2023, N = 458,981)
cw_raw = load_p("횡단보도 정지선준수율")
cw = pd.DataFrame({
    'year': cw_raw['연도'].astype(int),
    'sido': num_coal(cw_raw, ['시도코드']).fillna(0).astype(int),
    'dist': make_dist_id(cw_raw),
    'cgrp': normalize_city_grp(cw_raw['그룹별(도시규모)']),
    'st': num_coal(cw_raw, ['정지선', '정지선준수여부']),
})
cw = cw[cw['st'].isin([1, 2])].copy()
cw['comply'] = (cw['st'] == 1).astype(float) * 100.0
cw['cgrp'] = cw['cgrp'].fillna(cw['dist'].map(dist_cgrp)).fillna(0).astype(int)
cw['post20'] = (cw['year'] >= 2020).astype(int)
cw_cell = cw.groupby(['dist', 'year', 'post20', 'cgrp']).agg(n_obs=('comply','size'), comply=('comply','mean')).reset_index()
m_cw = smf.wls("comply ~ post20 + C(dist)", data=cw_cell, weights=cw_cell['n_obs']).fit(cov_type='cluster', cov_kwds={'groups': cw_cell['dist']})
Xcw = pd.DataFrame(m_cw.model.exog, columns=m_cw.model.exog_names)
wcb_cw = cbu.wild_cluster_bootstrap_wls(cw_cell['comply'].values, Xcw.values, list(Xcw.columns).index('post20'), cw_cell['dist'].values, weights=cw_cell['n_obs'].values, B=999, seed=50)

d2_tbl = pd.DataFrame([
    {'panel': 'Helmet Wearing DID (Comm vs. Private, 2020–23 vs. 18–19)', 'N': len(mc), 'att': round(float(m_hel.params['did']),3), 'se': round(float(m_hel.bse['did']),3), 'wcb_p': round(float(wcb_hel['p_wcb']),4), 'dml_att': round(dml_hel_att,3), 'dml_se': round(dml_hel_se,3), 'e_val': round(float(oc_hel['e_value']),2)},
    {'panel': 'Illegal Riding Penalty (Comm vs. Private, Pooled 2020–23)', 'N': len(il), 'att': round(float(m_il_gap.params['comm']),3), 'se': round(float(m_il_gap.bse['comm']),3), 'wcb_p': round(float(wcb_il_gap['p_wcb']),4), 'dml_att': np.nan, 'dml_se': np.nan, 'e_val': np.nan},
    {'panel': 'Illegal Riding Penalty at COVID Peak (2020 only)', 'N': int((il['year']==2020).sum()), 'att': round(float(m_il_20.params['comm']),3), 'se': round(float(m_il_20.bse['comm']),3), 'wcb_p': np.nan, 'dml_att': np.nan, 'dml_se': np.nan, 'e_val': np.nan},
    {'panel': 'Illegal Riding Penalty Post-Enforcement (2023 only)', 'N': int((il['year']==2023).sum()), 'att': round(float(m_il_23.params['comm']),3), 'se': round(float(m_il_23.bse['comm']),3), 'wcb_p': np.nan, 'dml_att': np.nan, 'dml_se': np.nan, 'e_val': np.nan},
    {'panel': 'Enforcement Convergence DID (Comm Illegal, 2022–23 vs. 20–21)', 'N': len(il), 'att': round(float(m_il_did.params['did22']),3), 'se': round(float(m_il_did.bse['did22']),3), 'wcb_p': round(float(wcb_il_did['p_wcb']),4), 'dml_att': round(dml_il_att,3), 'dml_se': round(dml_il_se,3), 'e_val': round(float(oc_il['e_value']),2)},
    {'panel': 'Crosswalk Stop-Line Jump (Post-2020 Pedestrian Reforms)', 'N': len(cw), 'att': round(float(m_cw.params['post20']),3), 'se': round(float(m_cw.bse['post20']),3), 'wcb_p': round(float(wcb_cw['p_wcb']),4), 'dml_att': np.nan, 'dml_se': np.nan, 'e_val': np.nan},
])
d2_tbl.to_csv(os.path.join(OUT_DIR, "table2_delivery_paradox_did.csv"), index=False)
print("\n[Table 2] Platform Delivery Safety Paradox & Crosswalk Stop-Line:\n", d2_tbl.to_string(index=False))

# =====================================================================
# 3. URBAN-RURAL CITY-SIZE GRADIENT & MULTILEVEL 229-DISTRICT ICC/MOR
# =====================================================================
print("\n[3] Computing City-Size Gradient (4 Tiers) & Multilevel 229-District ICC/MOR...")
CGRP_MAP = {1: 'Large City (>=300K)', 2: 'Small/Mid City (<300K)', 3: 'Rural County (Gun)', 4: 'Metro District (Gu)'}
cg_rows = []
for cg_id, cg_lbl in CGRP_MAP.items():
    g_sb_f = sb_long[(sb_long['urban']==1) & (sb_long['rear']==0) & (sb_long['cgrp']==cg_id)]
    g_sb_r = sb_long[(sb_long['urban']==1) & (sb_long['rear']==1) & (sb_long['cgrp']==cg_id)]
    g_hel_c = mc[(mc['comm']==1) & (mc['cgrp']==cg_id)]
    g_hel_p = mc[(mc['comm']==0) & (mc['cgrp']==cg_id)]
    g_il_c = il[(il['comm']==1) & (il['cgrp']==cg_id)]
    g_il_p = il[(il['comm']==0) & (il['cgrp']==cg_id)]
    g_cw = cw[cw['cgrp']==cg_id]
    cg_rows.append({
        'city_tier': cg_lbl,
        'front_belt': round(g_sb_f['worn'].mean(), 2),
        'rear_belt': round(g_sb_r['worn'].mean(), 2),
        'helmet_comm': round(g_hel_c['worn'].mean(), 2),
        'helmet_priv': round(g_hel_p['worn'].mean(), 2),
        'illegal_comm': round(g_il_c['illegal'].mean(), 2),
        'illegal_priv': round(g_il_p['illegal'].mean(), 2),
        'stopline': round(g_cw['comply'].mean(), 2),
    })
cg_df = pd.DataFrame(cg_rows)
cg_df.to_csv(os.path.join(OUT_DIR, "table3_urban_rural_gradient.csv"), index=False)
print(cg_df.to_string(index=False))

ml_rows = []
for per_lbl, yr_set in [('Pre-2020 (2018–2019)', [2018,2019]), ('Post-2020 (2020–2023)', [2020,2021,2022,2023])]:
    for nm, data_m, ycol, dcol in [
        ('Urban Driver Seatbelt', sb_long[(sb_long['urban']==1)&(sb_long['rear']==0)], 'worn', 'cluster'),
        ('Urban Rear Seatbelt', sb_long[(sb_long['urban']==1)&(sb_long['rear']==1)], 'worn', 'cluster'),
        ('Motorcycle Helmet', mc, 'worn', 'dist'),
        ('Crosswalk Stop-Line', cw, 'comply', 'dist'),
    ]:
        sub = data_m[data_m['year'].isin(yr_set)]
        res = cbu.multilevel_icc_mor((sub[ycol].values > 50).astype(float), sub[dcol].values, binary=True)
        ml_rows.append({'period': per_lbl, 'outcome': nm, 'N': int(len(sub)), 'n_dist': int(res['n_clusters']),
                        'icc_pct': round(float(res['icc_logit'])*100, 2), 'mor': round(float(res['mor']), 3)})
# Also Illegal riding 2020-21 vs 2022-23
for per_lbl, yr_set in [('COVID Peak (2020–2021)', [2020,2021]), ('Post-Enforce (2022–2023)', [2022,2023])]:
    sub = il[il['year'].isin(yr_set)]
    res = cbu.multilevel_icc_mor((sub['illegal'].values > 50).astype(float), sub['dist'].values, binary=True)
    ml_rows.append({'period': per_lbl, 'outcome': 'Motorcycle Illegal Riding', 'N': int(len(sub)), 'n_dist': int(res['n_clusters']),
                    'icc_pct': round(float(res['icc_logit'])*100, 2), 'mor': round(float(res['mor']), 3)})

ml_df = pd.DataFrame(ml_rows)
ml_df.to_csv(os.path.join(OUT_DIR, "table4_multilevel_229dist_icc_mor.csv"), index=False)
print("\n[Table 4] Multilevel 229-District ICC & MOR:\n", ml_df.to_string(index=False))

# =====================================================================
# 4. DESIGN 3: 229-DISTRICT TRAFFIC FATALITY PANEL (교통안전영역, 2018-2023)
# =====================================================================
print("\n[4] Linking 229-District Fatalities & Municipal Governance (2018-2023)...")
ts = load_p("교통안전영역")
ts['year'] = ts['연도'].astype(int)
# Harmonize fatalities & population across 2018-2023
ts['pop_k'] = num_coal(ts, ['주민등록인구(천명)'])
pop_raw = num_coal(ts, ['주민등록인구(명)_18630기준', '19630기준_주민등록인구(명)', '20630기준_주민등록인구(명)']) / 1000.0
ts['pop_k'] = ts['pop_k'].fillna(pop_raw)
ts['car_death'] = num_coal(ts, [
    '자동차_교통사고_사망자_수(명)_2017720186', '2018720196_자동차_교통사고_사망자_수(명)',
    '2019720206_자동차_교통사고_사망자_수(명)', '2020720216_자동차_교통사고_사망자_수(명)',
    '2021720226_자동차_교통사고_사망자_수(명)', '이전년7월당해년6월_자동차_교통사고_사망자_수(명)'
])
ts['ped_death'] = num_coal(ts, [
    '보행자_사망자_수(명)_2017720186', '2018720196_보행자_사망자_수(명)',
    '2019720206_보행자_사망자_수(명)', '2020720216_보행자_사망자_수(명)',
    '2021720226_보행자_사망자_수(명)', '이전년7월당해년6월_보행자_사망자_수(명)'
])
ts['cgrp'] = normalize_city_grp(ts['그룹별(도시규모)'].fillna(ts['도시규모코드']).fillna(ts['시군구_그룹']))
ts_ok = ts.dropna(subset=['pop_k', 'car_death', 'ped_death', 'cgrp']).copy()
ts_ok = ts_ok[(ts_ok['pop_k'] > 0) & (ts_ok['cgrp'].isin([1,2,3,4]))].copy()
ts_ok['car_rate_100k'] = ts_ok['car_death'] / ts_ok['pop_k'] * 100.0
ts_ok['ped_rate_100k'] = ts_ok['ped_death'] / ts_ok['pop_k'] * 100.0
ts_ok['cgrp_lbl'] = ts_ok['cgrp'].map(CGRP_MAP)

fat_tbl = ts_ok.groupby(['cgrp_lbl', 'year']).agg(
    n_dist=('pop_k', 'size'),
    tot_car_deaths=('car_death', 'sum'),
    tot_ped_deaths=('ped_death', 'sum'),
    mean_car_rate=('car_rate_100k', 'mean'),
    mean_ped_rate=('ped_rate_100k', 'mean'),
).reset_index()
fat_tbl.to_csv(os.path.join(OUT_DIR, "table5_district_fatalities_by_tier.csv"), index=False)

# Summary 2018 vs 2023 fatality drop by city tier!
fat_sum = ts_ok.groupby(['cgrp_lbl', ts_ok['year'].isin([2018,2019])]).agg(
    car_rate=('car_rate_100k','mean'), ped_rate=('ped_rate_100k','mean'), n=('pop_k','size')
).unstack().round(2)
print("\n[Table 5] Fatality Rates per 100K (False=2020-23 vs True=2018-19):\n", fat_sum.to_string())

# Save master summary JSON
tot_obs = len(mc) + len(il) + len(sb_long) + len(cw)
with open(os.path.join(OUT_DIR, "w2_p1_05_summary.json"), "w") as f:
    json.dump({
        'total_field_obs': int(tot_obs),
        'seatbelt_occ_obs': int(len(sb_long)),
        'helmet_obs': int(len(mc)),
        'illegal_riding_obs': int(len(il)),
        'stopline_obs': int(len(cw)),
        'district_years_fatality': int(len(ts_ok)),
        'dml_sb_rear_21_23': round(dml_sb_att, 3),
        'dml_hel_comm': round(dml_hel_att, 3),
        'dml_il_conv': round(dml_il_att, 3),
    }, f, indent=2)
print(f"\n[DONE] W2-P1-5 Transport Policy Analysis Complete! Total Direct Field Obs = {tot_obs:,}")
