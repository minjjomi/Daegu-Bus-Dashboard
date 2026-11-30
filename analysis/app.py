"""대구 시내버스 배차 재배분 추천 시스템 — Streamlit (제안서 캡처용 3화면)
실행: streamlit run app.py  (analysis 폴더의 step1~7 결과 사용)
화면 맨 위 숫자 카드 = 제안서 1번 '핵심 지표' 4개와 같은 값
"""
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E  # noqa: E402

RED, BLUE, GRAY, LIGHT, INK2 = "#e34948", "#2a78d6", "#8a8880", "#d9d7d0", "#52514e"
P = E.PROC
LAB = {"pop_1": "인구(정류장 1km 칸)", "pop_9": "인구(주변 3km)", "teen_r_1": "청소년 비율", "teen_r_9": "청소년 비율(주변)",
       "old_r_1": "고령 비율", "old_r_9": "고령 비율(주변)", "hh1_r_1": "1인가구 비율", "hh1_r_9": "1인가구 비율(주변)",
       "apt_r_1": "아파트 비율", "apt_r_9": "아파트 비율(주변)", "recent_r_1": "최근 건축 비율", "recent_r_9": "최근 건축 비율(주변)",
       "emp_1": "종사자 수(정류장 칸)", "emp_9": "종사자 수(주변)", "edu_med_1": "교육·보건 종사자", "edu_med_9": "교육·보건 종사자(주변)",
       "subway_m": "도시철도역까지 거리", "subway_ride": "가까운 역 승차 규모", "cbd_km": "도심(반월당)까지 거리",
       "hour": "시간대", "n_routes": "경유 노선 수"}

VIEW = st.query_params.get("view", "")  # 캡처용: ?view=1|2|3 이면 해당 화면만 (&side=1 이면 왼쪽 메뉴도 보임)
SIDE = st.query_params.get("side", "") == "1"
st.set_page_config(page_title="대구 버스 배차 재배분 추천", page_icon="🚌", layout="wide",
                   initial_sidebar_state="collapsed" if VIEW else "expanded")
st.markdown("""<style>
.block-container{padding-top:3.6rem;padding-bottom:1rem}
.head{font-size:1.35rem;font-weight:700;margin:.2rem 0 .1rem}
.sub{color:#52514e;font-size:.95rem;margin-bottom:.6rem}
[data-testid="stMetricValue"]{font-size:1.9rem}
[data-testid="stMetricLabel"] p{font-size:.95rem}
</style>""", unsafe_allow_html=True)


import streamlit.components.v1 as components  # noqa: E402

components.html("""<script>
const d = window.parent.document;
d.documentElement.lang = 'ko'; d.documentElement.setAttribute('translate', 'no');
d.body.classList.add('notranslate');
if (!d.querySelector('meta[name=google]')) { const m = d.createElement('meta'); m.name = 'google'; m.content = 'notranslate'; d.head.appendChild(m); }
</script>""", height=0)


@st.cache_resource
def data():
    return E.load()


@st.cache_data
def scen(ids, hh, jobs, nr):
    return E.scenario(D, list(ids), hh, jobs, nr)


def head(title, sub):
    st.markdown(f'<div class="head">{title}</div><div class="sub">{sub}</div>', unsafe_allow_html=True)


def ratio(s):
    return s.nlargest(5).mean() / max(s.nsmallest(5).mean(), 0.1)


D = data()
NT = pd.read_csv(P / "newtown_validation.csv")
SHAP = pd.read_csv(P / "shap_mean.csv", index_col=0).iloc[:, 0]
od = pd.read_csv(P.parent / "tago_route_order.csv", dtype={"sttn_id": str, "route": str})
od["nodeord"] = pd.to_numeric(od.nodeord); od[["lat", "lon"]] = od[["lat", "lon"]].apply(pd.to_numeric)

# ---------------------------------------------------------------- 사이드바 (담당자 조건)
st.sidebar.header("조건 선택")
st.sidebar.caption("공통 조건: 세 화면 모두에 반영")
def nice(k):
    for a, b in [("(7-9시)", "(07∼09시)"), ("(5-7시)", "(05∼07시)"), ("(9-17시)", "(09∼17시)")]:
        k = k.replace(a, b)
    return k.replace("-", "∼")


slot = st.sidebar.selectbox("시간대 (평일)", list(E.SLOTS), format_func=nice)
H = E.SLOTS[slot]
types = st.sidebar.multiselect("노선 유형", ["간선", "지선", "급행", "순환"], default=["간선"])
st.sidebar.divider()
st.sidebar.markdown("**② 재배분 추천 조건**")
st.sidebar.caption("아래 값을 바꾸면 ② 재배분 추천 화면이 다시 계산됩니다")
n_moves = st.sidebar.slider("옮길 운행 횟수(최대)", 0, 30, 10)
min_keep = st.sidebar.slider("감회 노선 최소 유지(%)", 60, 100, 80, 5) / 100
max_hw = st.sidebar.slider("감회 후 배차간격 상한(분)", 10, 60, 20, 5)
protected = st.sidebar.multiselect("보호 노선(감회 금지)", sorted(D["rh"].route.dropna().unique()))
st.sidebar.caption("버스 1,566대 고정: 같은 시간대 총 운행 횟수는 그대로 두고, 같은 유형 노선 사이에서만 운행을 옮깁니다. "
                   "혼잡 = 가장 붐비는 구간을 지날 때 버스 1대 안의 인원(최대 구간 재차인원).")

slot_txt = nice(slot)
T = E.table(D, H)
TT = T[T.rtype.isin(types)] if types else T
R, MV = E.recommend(T, H, "peak", n_moves, True, min_keep, max_hw, protected, types)
lc = "peak_pt"

st.markdown("### 🚌 대구 시내버스 배차 재배분 추천 시스템")
if VIEW in ("1", "2", "3"):
    st.markdown("<style>header,[data-testid='stSidebarCollapsedControl'],[data-testid='stExpander']{display:none!important}.block-container{padding-top:.8rem}</style>", unsafe_allow_html=True)
    tab1 = tab2 = tab3 = st.container()
else:
    tab1, tab2, tab3 = st.tabs(["① 혼잡 진단", "② 재배분 추천", "③ 신규 개발지 AI"])

# ================================================================ ① 혼잡 진단
if VIEW in ("", "1"):
    with tab1:
        v = TT[lc]
        hi5, lo5 = v.nlargest(5).mean(), v.nsmallest(5).mean()
        top = v.idxmax()
        head(f"같은 시간대 {'·'.join(types)} 노선인데, 붐비는 노선은 한산한 노선의 {hi5 / max(lo5, .1):.1f}배",
             f"평일 {slot_txt} · {'·'.join(types)} {len(TT)}개 노선 · 막대 = 가장 붐비는 구간을 지날 때 버스 1대 안의 평균 인원")
        c = st.columns(3)
        c[0].metric("① 노선 간 혼잡 격차", f"{hi5 / max(lo5, .1):.1f}배", help="가장 붐비는 5개 노선 평균 ÷ 가장 한산한 5개 노선 평균")
        c[1].metric(f"② 가장 붐비는 버스 ({top}번)", f"{v.max():.1f}명")
        c[2].metric(f"{len(TT)}개 노선 운행 합계 (이 안에서만 옮김)", f"{int(TT.trips.sum()):,}회")
        d = TT.reset_index()[["route", lc, "trips", "headway", "peak_stop"]].sort_values(lc, ascending=False)
        d["구분"] = "그 밖의 노선"
        d.loc[d[lc].rank(ascending=False, method="first") <= 5, "구분"] = "가장 붐비는 5개"
        d.loc[d[lc].rank(ascending=True, method="first") <= 5, "구분"] = "가장 한산한 5개"
        order = list(d.route)
        bars = alt.Chart(d).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("route:N", sort=order, title=None, axis=alt.Axis(labelAngle=-90, labelFontSize=9)),
            y=alt.Y(f"{lc}:Q", title="버스 1대 안의 인원(명)"),
            color=alt.Color("구분:N", scale=alt.Scale(domain=["가장 붐비는 5개", "가장 한산한 5개", "그 밖의 노선"], range=[RED, BLUE, LIGHT]),
                            legend=alt.Legend(orient="top", title=None, labelFontSize=12)),
            tooltip=[alt.Tooltip("route", title="노선"), alt.Tooltip(f"{lc}:Q", title="버스 1대 인원", format=".1f"),
                     alt.Tooltip("trips:Q", title="운행 횟수"), alt.Tooltip("headway:Q", title="배차간격(분)", format=".0f"),
                     alt.Tooltip("peak_stop", title="가장 붐비는 구간")])
        rules = pd.DataFrame({"y": [hi5, lo5], "t": [f"붐비는 5개 평균 {hi5:.0f}명", f"한산한 5개 평균 {lo5:.0f}명"], "c": [RED, BLUE]})
        rl = alt.Chart(rules).mark_rule(strokeDash=[5, 4], strokeWidth=1.5).encode(y="y:Q", color=alt.Color("c:N", scale=None))
        rules["route"] = order[len(order) // 2]
        halo = alt.Chart(rules).mark_text(align="center", dy=-9, fontSize=13, fontWeight="bold", stroke="white", strokeWidth=5,
                                          strokeJoin="round").encode(y="y:Q", x=alt.X("route:N", sort=order), text="t:N")
        rt = halo + alt.Chart(rules).mark_text(align="center", dy=-9, fontSize=13, fontWeight="bold").encode(
            y="y:Q", x=alt.X("route:N", sort=order), text="t:N", color=alt.Color("c:N", scale=None))
        lab = alt.Chart(d[d.route == top]).mark_text(align="left", dx=-6, dy=-8, fontSize=12, fontWeight="bold", color=RED).encode(
            x=alt.X("route:N", sort=order), y=f"{lc}:Q", text=alt.value(f"{top}번 {v.max():.1f}명"))
        st.altair_chart((bars + rl + rt + lab).properties(height=400), use_container_width=True)
        with st.expander("노선 지도 보기 (색: 붐빔 정도)"):
            sel = list(dict.fromkeys([top] + list(d.route[:4]) + list(d.route[-3:])))
            lo_, hi_ = v.min(), v.max(); paths = []
            for r in sel:
                g = od[od.route == r].sort_values("nodeord")
                if g.empty:
                    continue
                k = (v[r] - lo_) / max(hi_ - lo_, 1e-9)
                paths.append(dict(route=r, path=g[["lon", "lat"]].values.tolist(), val=round(float(v[r]), 1),
                                  color=[int(42 + k * 185), int(120 - k * 47), int(214 - k * 142)]))
            st.pydeck_chart(pdk.Deck(map_style="light", initial_view_state=pdk.ViewState(latitude=35.87, longitude=128.6, zoom=10.3),
                                     layers=[pdk.Layer("PathLayer", paths, get_path="path", get_color="color", width_min_pixels=3, pickable=True)],
                                     tooltip={"text": "{route}번 · 버스 1대 {val}명"}))

    # ================================================================ ② 재배분 추천
if VIEW in ("", "2"):
    with tab2:
        if SIDE:
            pnl, body = st.columns([1, 3.4], gap="large")
            with pnl.container(border=True):
                st.markdown("**담당자 추천 조건**")
                st.selectbox("시간대 (평일)", [nice(slot)], key="m1")
                st.multiselect("노선 유형", types, default=types, key="m2")
                st.slider("옮길 운행 횟수(최대)", 0, 30, n_moves, key="m3")
                st.slider("감회 노선 최소 유지(%)", 60, 100, int(min_keep * 100), 5, key="m4")
                st.slider("감회 후 배차간격 상한(분)", 10, 60, max_hw, 5, key="m5")
                st.multiselect("보호 노선(감회 금지)", ["232", "232-1"], key="m6", placeholder="예: 232번")
                st.caption("조건을 바꾸면 오른쪽 추천이 바로 다시 계산됨")
        else:
            body = st.container()
        with body:
            if len(MV) == 0:
                st.info("현재 조건에서 개선되는 이동이 없습니다. 배차간격 상한·최소 유지 비율을 완화해 보세요.")
            else:
                up = R[R.change > 0]
                r0, r1 = ratio(R.load0), ratio(R.load_new)
                ben0, ben1 = up.load0.mean(), up.load_new.mean()
                head(f"운행 {len(MV)}회만 옮겨도 가장 붐비는 버스 {R.load0.max():.1f}명 → {R.load_new.max():.1f}명",
                     f"평일 {slot_txt} · {'·'.join(types)} {len(R)}개 노선 · 버스와 총 운행 {int(R.trips0.sum()):,}회는 그대로, "
                     f"줄이는 노선은 원래 운행의 {int(min_keep * 100)}% 이상·배차 {max_hw}분 이하 유지")
                c = st.columns(4)
                c[0].metric("① 노선 간 혼잡 격차", f"{r1:.1f}배", f"{r1 - r0:+.1f}배 (현재 {r0:.1f}배)", delta_color="inverse")
                c[1].metric("② 가장 붐비는 버스", f"{R.load_new.max():.1f}명", f"{(R.load_new.max() / R.load0.max() - 1) * 100:+.0f}% (현재 {R.load0.max():.1f}명)", delta_color="inverse")
                c[2].metric("③ 혜택 승객", f"약 {round(up.demand.sum(), -1):,.0f}명",
                            f"{(ben1 / ben0 - 1) * 100:+.0f}% 버스 혼잡", delta_color="inverse",
                            help=f"운행을 늘린 {len(up)}개 노선의 {slot_txt} 승객 수와, 그 버스 1대 안 인원의 변화")
                c[3].metric("총 운행 횟수 (변화 없음)", f"{int(R.trips_new.sum()):,}회")
                ch = R[R.change != 0].reset_index()
                ch["구분"] = np.where(ch.change > 0, "운행 늘림", "운행 줄임")
                ch["lab"] = ch.apply(lambda x: f"{int(x.trips0)}→{int(x.trips_new)}회", axis=1)
                ch["name"] = ch.route + "번"
                ch = ch.sort_values(["change", "load0"], ascending=[False, False])
                order = list(ch.name)
                avg = R.load0.mean()
                y = alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelFontSize=12))
                base = alt.Chart(ch)
                xsc = alt.Scale(domain=[float(np.floor(min(ch.load0.min(), ch.load_new.min()) / 2) * 2 - 2), float(max(ch.load0.max(), ch.load_new.max()) + 4)])
                line = base.mark_rule(strokeWidth=2.5, color=LIGHT).encode(y=y, x=alt.X("load0:Q", title="버스 1대 안의 인원(명)", scale=xsc), x2="load_new:Q")
                p0 = base.mark_circle(size=110, color=GRAY, opacity=1).encode(y=y, x="load0:Q",
                                                                              tooltip=[alt.Tooltip("name", title="노선"), alt.Tooltip("load0:Q", title="현재", format=".1f")])
                p1 = base.mark_circle(size=170, opacity=1).encode(
                    y=y, x="load_new:Q", color=alt.Color("구분:N", scale=alt.Scale(domain=["운행 늘림", "운행 줄임"], range=[BLUE, "#eb8c00"]),
                                                         legend=alt.Legend(orient="top", title="추천 후 (회색 점 = 현재)", labelFontSize=12)),
                    tooltip=[alt.Tooltip("name", title="노선"), alt.Tooltip("load_new:Q", title="추천 후", format=".1f"), alt.Tooltip("lab", title="운행")])
                tx = base.mark_text(align="left", dx=10, fontSize=11, color=INK2).encode(
                    y=y, x=alt.X("max_x:Q"), text="lab:N").transform_calculate(max_x="max(datum.load0, datum.load_new)")
                ar = alt.Chart(pd.DataFrame({"x": [avg], "t": [f"{len(R)}개 노선 평균 {avg:.0f}명"]}))
                avg_rule = ar.mark_rule(strokeDash=[5, 4], color=INK2).encode(x="x:Q")
                avg_txt = ar.mark_text(align="left", dx=4, y=6, fontSize=12, color=INK2).encode(x="x:Q", text="t:N")
                st.altair_chart((line + p0 + p1 + tx + avg_rule + avg_txt).properties(height=34 * len(ch) + 60), use_container_width=True)
                st.caption("붐비던 노선(파랑)은 왼쪽으로, 한산하던 노선(주황)은 조금 오른쪽으로 → 모두 가운데(평균) 쪽으로 모입니다.")

                def why(x):
                    s = f"운행 {int(x.trips0)}→{int(x.trips_new)}회, 배차 {x.headway:.0f}→{x.headway_new:.0f}분, 버스 1대 {x.load0:.1f}→{x.load_new:.1f}명."
                    if x.change > 0:
                        return s + (f" 가장 붐비는 구간: {x.peak_stop} 부근." if isinstance(x.peak_stop, str) else "")
                    return s + f" 같은 유형 중 한산하고, 줄인 뒤에도 원래의 {int(min_keep * 100)}% 이상·배차 {max_hw}분 이하."
                tbl = ch.assign(추천=ch.change.map(lambda v: f"증회 +{v}" if v > 0 else f"감회 {v}"), 사유=ch.apply(why, axis=1))
                tbl = tbl[["route", "rtype", "추천", "사유"]].rename(columns={"route": "노선", "rtype": "유형"})
                l, r = st.columns([3, 1])
                with l.expander("노선별 추천과 사유 보기"):
                    st.dataframe(tbl, hide_index=True, use_container_width=True, column_config={"사유": st.column_config.TextColumn(width="large")})
                r.download_button("점검 보고서(CSV) 내려받기", tbl.to_csv(index=False).encode("utf-8-sig"), f"재배분추천_{slot}.csv", "text/csv")

        # ================================================================ ③ 신규 개발지 AI
if VIEW in ("", "3"):
    with tab3:
        err = lambda col: float(np.exp(np.abs(np.log(NT[col]))).mean())
        e0, e1 = err("시간대평균"), err("최종AI")
        good = int((np.abs(NT["최종AI"] - 1) <= 0.15).sum())
        head(f"실적 없는 동네의 수요, AI는 실제와 평균 {e1:.2f}배 차이로 맞힘 (AI 없이 {e0:.2f}배)",
             "학습에 쓰지 않은 신규 택지 5곳(기사로 노선 변경 확인) · 지구 면적과 같은 원 + 도보 0.3km 안 정류장의 하루 승차 합")
        c = st.columns(3)
        c[0].metric("④ 신규 개발지 AI 예측 오차", f"{e1:.2f}배", f"{e1 - e0:+.2f}배 (AI 없이 {e0:.2f}배)", delta_color="inverse",
                    help="예측이 실제의 몇 배인지(많거나 적거나)의 평균. 1배 = 정확")
        c[1].metric("실제와 ±15% 안으로 맞힌 곳", f"{good}곳 / 5곳")
        c[2].metric("남은 과제: 연경 (외곽 신도시)", f"{NT.set_index('지구').loc['연경지구', '최종AI']:.2f}배 과대")
        l, r = st.columns([1.15, 1])
        with l:
            nt = NT.copy(); nt["지구"] = nt.지구.str.replace("지구", "")
            long = pd.concat([nt.assign(방법="AI 없이 (시간대 평균)", v=nt.시간대평균), nt.assign(방법="최종 AI", v=nt.최종AI)])
            y = alt.Y("지구:N", sort=list(nt.지구), title=None, axis=alt.Axis(labelFontSize=13))
            xs = alt.Scale(type="log", domain=[0.45, 2.6])
            band = alt.Chart(pd.DataFrame({"a": [0.87], "b": [1.15]})).mark_rect(color="#2a78d6", opacity=0.08).encode(x=alt.X("a:Q", scale=xs), x2="b:Q")
            one = alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(color=INK2, strokeWidth=1.5).encode(x=alt.X("x:Q", scale=xs))
            onet = alt.Chart(pd.DataFrame({"x": [1], "t": ["정확(1배)"]})).mark_text(dy=4, y="height", fontSize=11, color=INK2, baseline="top", dx=30).encode(x=alt.X("x:Q", scale=xs), text="t:N")
            seg = alt.Chart(nt).mark_rule(strokeWidth=2, color=LIGHT).encode(y=y, x=alt.X("시간대평균:Q", scale=xs), x2="최종AI:Q")
            pts = alt.Chart(long).mark_circle(size=170, opacity=1).encode(
                y=y, x=alt.X("v:Q", scale=xs, title="예측 ÷ 실제 (1에 가까울수록 정확)", axis=alt.Axis(values=[0.5, 0.75, 1, 1.5, 2, 2.5], format=".2~f")),
                color=alt.Color("방법:N", scale=alt.Scale(domain=["AI 없이 (시간대 평균)", "최종 AI"], range=[GRAY, BLUE]),
                                legend=alt.Legend(orient="top", title=None, labelFontSize=12)),
                tooltip=["지구", "방법", alt.Tooltip("v:Q", title="예측÷실제", format=".2f")])
            txt = alt.Chart(nt).mark_text(dy=-14, fontSize=12, color=BLUE, fontWeight="bold").encode(
                y=y, x=alt.X("최종AI:Q", scale=xs), text=alt.Text("최종AI:Q", format=".2f"))
            st.altair_chart((band + one + onet + seg + pts + txt).properties(height=330, title="신규 개발지 5곳: 예측 ÷ 실제 (옅은 띠 = 실제의 ±15%)"), use_container_width=True)
        with r:
            s = SHAP.head(8).rename(LAB).reset_index(); s.columns = ["요인", "영향"]
            bar = alt.Chart(s).mark_bar(color=BLUE, cornerRadiusEnd=3, size=18).encode(
                y=alt.Y("요인:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=12, labelLimit=200)),
                x=alt.X("영향:Q", title="예측에 미친 평균 영향 (SHAP)", scale=alt.Scale(domain=[0, float(s.영향.max() * 1.15)])), tooltip=["요인", alt.Tooltip("영향:Q", format=".2f")])
            bt = alt.Chart(s).mark_text(align="left", dx=4, fontSize=11, color=INK2).encode(
                y=alt.Y("요인:N", sort="-x"), x="영향:Q", text=alt.Text("영향:Q", format=".2f"))
            st.altair_chart((bar + bt).properties(height=330, title="AI가 수요를 판단한 근거 (상위 8개)"), use_container_width=True)

        with st.expander("신규 개발지 시나리오 해보기: 입주 세대를 넣으면 승차 증가와 추천 변화를 추정"):
            S = D["stops"].dropna(subset=["lat"])
            q = st.text_input("정류장 이름 검색(포함 글자)", "연경")
            cand = S[S.name.str.contains(q, na=False)] if q else S.head(0)
            ids = st.multiselect("대상 정류장", list(cand.sttn_id), default=list(cand.sttn_id[:20]),
                                 format_func=lambda i: S.set_index("sttn_id").name.get(i, i))
            cc = st.columns(3)
            hh = cc[0].number_input("신규 입주 세대", 0, 30000, 3000, 500)
            jobs = cc[1].number_input("신규 일자리(명)", 0, 30000, 0, 500)
            nr = cc[2].number_input("계획 노선 수(정류장당, 0=현재 유지)", 0, 20, 0)
            if ids:
                rd, base, w = scen(tuple(ids), hh, jobs, nr if nr > 0 else None)
                if w is not None:
                    hr = base.groupby("hour").d.sum().reset_index()
                    cc = st.columns(2)
                    cc[0].metric(f"{slot_txt} 승차 증가(추정)", f"{hr[hr.hour.isin(H)].d.sum():+,.0f}명")
                    cc[1].metric("하루 승차 증가(추정)", f"{hr.d.sum():+,.0f}명")
                    st.altair_chart(alt.Chart(hr).mark_bar(color=BLUE, cornerRadiusEnd=3).encode(
                        x=alt.X("hour:O", title="시"), y=alt.Y("d:Q", title="승차 증가(명)")).properties(height=220), use_container_width=True)
                    T2 = E.table(D, H, extra=rd)
                    R2, _ = E.recommend(T2, H, "peak", n_moves, True, min_keep, max_hw, protected, types)
                    aff = rd[rd.tzon.isin(H)].groupby("route").delta.sum(); aff = aff[aff > 1].sort_values(ascending=False)
                    fmt = lambda x: "-" if pd.isna(x) else ("변화 없음" if x == 0 else f"{int(x):+d}회")
                    cmp = pd.DataFrame({"승차 증가(추정)": aff.round(0)}).join(R.change.rename("기존 추천")).join(R2.change.rename("시나리오 추천"))
                    cmp["기존 추천"] = cmp["기존 추천"].map(fmt); cmp["시나리오 추천"] = cmp["시나리오 추천"].map(fmt)
                    st.dataframe(cmp.reset_index().rename(columns={"route": "노선", "index": "노선"}), hide_index=True, use_container_width=True)

st.caption("수요: 대구시 정류소별 시간대별 승차(실제, 2025.3–12, 평일 보정) · 노선 분배: 국토부 노선별 경유 정류장별 이용량(합성데이터) · "
           "공급: 대구 BIS 시간표(2026.11.23) · 정류장 순서: TAGO · 동네 특성: SGIS 1km 격자")
