"""재배분 엔진·시나리오 (대시보드에서 사용)"""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "data" / "proc"
SLOTS = {"출근(7-9시)": [7, 8], "퇴근(17-19시)": [17, 18], "낮(9-17시)": list(range(9, 17)),
         "저녁(19-24시)": list(range(19, 24)), "새벽(5-7시)": [5, 6]}
METRICS = {"최대 구간 재차인원/회": "peak", "운행 1회당 승차": "board"}


def load():
    rh = pd.read_parquet(PROC / "route_hour.parquet")
    meta = pd.read_parquet(PROC / "route_meta.parquet")
    rh = rh.merge(meta[["route", "rtype"]], on="route", how="left")
    # 정류장 순서가 없거나, 하차 미태그 보정 뒤 비율이 비현실적인 노선(최대구간 통과 비율 <8% 또는 >50%)은
    # 같은 유형 중앙값 비율로 대체하고 '추정'으로 표시
    rh["peak_est"] = rh.peak_ratio.isna() | (rh.peak_ratio < 0.08) | (rh.peak_ratio > 0.5)
    rh.loc[rh.peak_est, "peak_ratio"] = np.nan
    med = rh.drop_duplicates("route").groupby("rtype").peak_ratio.median()
    miss = rh.peak_est
    rh.loc[miss, "peak_onboard"] = rh.loc[miss, "ride_real"] * rh.loc[miss, "rtype"].map(med)
    st = pd.read_parquet(PROC / "stop_features.parquet")
    # 커버리지: TAGO 정류장 순서 목록(대구 밖 정류장 포함) 중 대구 실제 자료에 있는 비율 → 경산 등 시외 구간이 긴 노선 제외
    od = pd.read_csv(PROC.parent / "tago_route_order.csv", dtype={"sttn_id": str, "route": str})
    # (대구 승차 자료 정류장 ID 체계가 TAGO와 같아 경산 정류장도 매칭될 수 있으므로, 그 노선의 국토부 대구 이용 기록 유무로 판단)
    pr = pd.read_parquet(PROC / "route_profile.parquet")[["route", "sttn_id"]].drop_duplicates()
    rec = set(zip(pr.route, pr.sttn_id))
    tc = od.groupby("route").apply(lambda g: np.mean([(g.name, s) in rec for s in g.sttn_id]))
    meta["coverage"] = meta.route.map(tc).fillna(meta.coverage)
    feats = __import__("json").load(open(PROC / "final_metrics.json", encoding="utf-8"))["feats"]
    return dict(rh=rh, meta=meta, stops=st, feats=feats,
                booster=lgb.Booster(model_str=(PROC / "final_model.txt").read_text(encoding="utf-8")),
                prof=pd.read_parquet(PROC / "route_profile.parquet"))


def table(D, hours, extra=None, min_cov=0.8):
    rh = D["rh"][D["rh"].tzon.isin(hours)]
    t = rh.groupby("route").agg(demand=("ride_real", "sum"), peak=("peak_onboard", "sum"), trips=("trips", "sum"),
                                has_order=("has_order", "max"), peak_est=("peak_est", "max"), peak_stop=("peak_stop", "first"))
    if extra is not None and len(extra):
        e = extra[extra.tzon.isin(hours)].groupby("route").delta.sum()
        ratio = (t.peak / t.demand).fillna(0.2)
        t["demand"] = t.demand.add(e, fill_value=0); t["peak"] = t.peak.add(e * ratio.reindex(e.index).fillna(0.2), fill_value=0)
    t = t.join(D["meta"].set_index("route")[["rtype", "n_stops", "coverage", "start", "end"]], how="left")
    t = t[(t.trips > 0) & (t.demand > 0) & (t.coverage >= min_cov)].copy()
    t["board"] = t.demand / t.trips
    t["peak_pt"] = t.peak / t.trips
    t["headway"] = 60 * len(hours) / t.trips
    return t


def recommend(t, hours, metric="peak", n_moves=10, same_type=True, min_keep=0.8, max_headway=20,
              protected=(), types=None):
    """가장 붐비는 노선에 가장 한산한 노선의 운행 1회를 옮기는 탐욕적 재배분(총 운행 불변).
    제약: 감회 노선은 원래의 min_keep 이상 / 감회 후 배차간격 ≤ max_headway / 보호 노선 감회 금지 / (선택) 같은 유형끼리"""
    t = t.copy()
    if types:
        t = t[t.rtype.isin(types)]
    col = "peak" if metric == "peak" else "demand"
    t["trips0"] = t.trips.astype(float); t["trips_new"] = t.trips0.copy()
    H = 60 * len(hours); floor = np.ceil(t.trips0 * min_keep)
    moves = []
    for _ in range(n_moves):
        load = t[col] / t.trips_new
        best = None
        for hi in load.sort_values(ascending=False).index:
            ok = (t.index != hi) & (t.trips_new - 1 >= np.maximum(floor, 1)) & (H / (t.trips_new - 1) <= max_headway) \
                 & (~t.index.isin(protected))
            if same_type:
                ok &= (t.rtype == t.at[hi, "rtype"])
            cand = t.index[ok]
            if len(cand) == 0:
                continue
            lo = load[cand].idxmin()
            if t.at[lo, col] / (t.at[lo, "trips_new"] - 1) < load[hi]:
                best = (hi, lo)
            break
        if best is None:
            break
        hi, lo = best
        moves.append({"단계": len(moves) + 1, "늘릴 노선": hi, "줄일 노선": lo,
                      "늘릴 노선 1회당 전→후": f"{load[hi]:.0f}→{t.at[hi, col] / (t.at[hi, 'trips_new'] + 1):.0f}",
                      "줄일 노선 1회당 전→후": f"{load[lo]:.0f}→{t.at[lo, col] / (t.at[lo, 'trips_new'] - 1):.0f}"})
        t.at[hi, "trips_new"] += 1; t.at[lo, "trips_new"] -= 1
    t["load0"] = t[col] / t.trips0; t["load_new"] = t[col] / t.trips_new
    t["headway_new"] = H / t.trips_new; t["change"] = (t.trips_new - t.trips0).astype(int)
    return t, pd.DataFrame(moves)


def effects(t):
    def m(tr, load, hw):
        return dict(max_load=float(load.max()), top10=float(load.nlargest(10).mean()),
                    wait=float((t.demand * hw / 2).sum() / t.demand.sum()), trips=float(tr.sum()),
                    veh=float((tr * t.n_stops.fillna(t.n_stops.median())).sum()))
    return m(t.trips0, t.load0, t.headway), m(t.trips_new, t.load_new, t.headway_new)


def scenario(D, stop_ids, households, jobs=0, n_routes=None, pph=2.3):
    """선택 정류장들 주변 격자에 세대·인구·일자리를 더하고(선택: 계획 노선 수) AI로 시간대별 승차 변화를 추정,
    정류장 안 노선 비율(국토부)로 나눠 노선×시간 증가분 반환"""
    st = D["stops"][D["stops"].sttn_id.isin(stop_ids) & D["stops"].lat.notna()].copy()
    if st.empty:
        return pd.DataFrame(columns=["route", "tzon", "delta"]), None, None
    base = st.merge(pd.DataFrame({"hour": range(5, 24)}), how="cross")
    new = base.copy(); nc = max(1, st.cell.nunique())
    for c, v in [("pop", households * pph), ("emp", jobs)]:
        new[c + "_1"] += v / nc; new[c + "_9"] += v
    if n_routes is not None:
        new["n_routes"] = n_routes
    b = D["booster"]; F = D["feats"]
    base["p0"] = b.predict(base[F]); base["p1"] = b.predict(new[F]); base["d"] = base.p1 - base.p0
    why = pd.Series((b.predict(new[F], pred_contrib=True)[:, :-1] - b.predict(base[F], pred_contrib=True)[:, :-1]).sum(0), index=F)
    pr = D["prof"]; sh = pr[pr.sttn_id.isin(st.sttn_id)].groupby(["sttn_id", "route"]).ride_nope.sum()
    sh = (sh / sh.groupby(level=0).transform("sum")).rename("share").reset_index()
    x = base[["sttn_id", "hour", "d"]].merge(sh, on="sttn_id")
    x["delta"] = x.d * x.share
    return x.groupby(["route", "hour"]).delta.sum().reset_index().rename(columns={"hour": "tzon"}), base, why
