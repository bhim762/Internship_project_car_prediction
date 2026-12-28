import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="wide")

st.markdown(
    """
<style>
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding-top: 1.2rem; max-width: 1150px;}
.hero {background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
       border-radius: 18px; padding: 34px 40px; color: #fff; margin-bottom: 22px;}
.hero h1 {margin: 0; font-size: 2.3rem; font-weight: 800; letter-spacing: -0.5px;}
.hero p {margin: 8px 0 0; font-size: 1.05rem; color: #cfe3ee;}
.hero .tag {display:inline-block; background:#ff9f1c; color:#10222b; font-weight:700;
            padding:4px 14px; border-radius:20px; font-size:.8rem; margin-bottom:12px;}
.sec {font-weight:700; font-size:1.05rem; color:#203a43; border-left:5px solid #ff9f1c;
      padding-left:10px; margin: 4px 0 10px;}
.result {background: linear-gradient(135deg, #ff9f1c, #ff6b35); color:#fff; border-radius:18px;
         padding:28px 34px; margin-top:18px; box-shadow: 0 10px 30px rgba(255,107,53,.35);}
.result .lbl {font-size:.95rem; opacity:.9; letter-spacing:1px; text-transform:uppercase;}
.result .price {font-size:3rem; font-weight:800; line-height:1.1; margin:4px 0;}
.result .rng {font-size:1.05rem; opacity:.95;}
.chip {display:inline-block; background:#eef5f9; color:#203a43; border-radius:20px;
       padding:5px 14px; margin:4px 6px 0 0; font-size:.88rem; font-weight:600;}
.note {color:#5b6b75; font-size:.85rem; margin-top:14px;}
div[data-testid="stForm"] {border:1px solid #e3ecf1; border-radius:16px; padding:22px 24px; background:#fbfdfe;}
div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
    background:#203a43; color:#fff; font-weight:700; border-radius:12px; padding:.7rem 1rem; border:0;}
div[data-testid="stFormSubmitButton"] > button:hover {background:#ff6b35; color:#fff;}
</style>
""",
    unsafe_allow_html=True,
)


def inr(value: float) -> str:
    """Rupee ko Indian format (lakh / crore) mein dikhata hai."""
    value = float(value)
    if value >= 1e7:
        return f"₹ {value / 1e7:,.2f} Crore"
    return f"₹ {value / 1e5:,.2f} Lakh"


def inr_full(value: float) -> str:
    s = str(int(round(value)))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    return "₹ " + s


@st.cache_resource
def load_artifact():
    path = Path(__file__).parent / "car_model.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


art = load_artifact()

st.markdown(
    """
<div class="hero">
  <span class="tag">MACHINE LEARNING</span>
  <h1>🚗 Car Price Predictor</h1>
  <p>Apni gaadi ki details bharein aur pata karein ki used car market mein uska andaazan price kitna hoga.</p>
</div>
""",
    unsafe_allow_html=True,
)

if art is None:
    st.error("`car_model.pkl` nahi mili.")
    st.info("Pehle notebook (`car_prediction_fixed.ipynb`) ko Restart and Run All chalayein. "
            "Wo `car_model.pkl` banayega. Use `app.py` ke saath ek hi folder mein rakhein.")
    st.stop()

model, columns, meta, metrics = art["model"], art["columns"], art["meta"], art["metrics"]

tab_pred, tab_about = st.tabs(["💰 Price Prediction", "📊 About the Model"])

with tab_pred:
    with st.form("car_form"):
        c1, c2, c3 = st.columns(3, gap="large")

        with c1:
            st.markdown('<div class="sec">Car Details</div>', unsafe_allow_html=True)
            brand = st.selectbox("Brand", meta["brands"])
            year = st.slider("Manufacturing year", meta["year_min"], meta["year_max"],
                             min(meta["year_max"], meta["year_min"] + (meta["year_max"] - meta["year_min"]) * 2 // 3))
            seats = st.selectbox("Seats", meta["seats"], index=meta["seats"].index(5) if 5 in meta["seats"] else 0)
            fuel = st.selectbox("Fuel type", meta["fuels"])

        with c2:
            st.markdown('<div class="sec">Usage</div>', unsafe_allow_html=True)
            km = st.number_input("Kilometres driven", min_value=0, max_value=int(meta["km_max"]),
                                 value=min(50000, int(meta["km_max"])), step=1000)
            owner = st.selectbox("Owner", meta["owners"])
            seller = st.selectbox("Seller type", meta["seller_types"])
            transmission = st.radio("Transmission", ["Manual", "Automatic"], horizontal=True)

        with c3:
            st.markdown('<div class="sec">Engine and Performance</div>', unsafe_allow_html=True)
            mlo, mhi = meta["mileage_range"]
            mileage = st.slider("Mileage (kmpl)", float(mlo), float(mhi), float(round((mlo + mhi) / 2, 1)), 0.1)
            elo, ehi = meta["engine_range"]
            engine = st.number_input("Engine (CC)", min_value=int(elo), max_value=int(ehi),
                                     value=int(min(max(1200, elo), ehi)), step=50)
            plo, phi = meta["power_range"]
            power = st.number_input("Max power (bhp)", min_value=float(plo), max_value=float(phi),
                                    value=float(min(max(80.0, plo), phi)), step=1.0)

        submitted = st.form_submit_button("🔍 Predict Price", use_container_width=True)

    if submitted:
        row = {c: 0 for c in columns}
        row.update({
            "km_driven": km,
            "transmission": 1 if transmission == "Automatic" else 0,
            "owner": meta["owners"].index(owner) + 1,
            "mileage": mileage,
            "engine": engine,
            "max_power": power,
            "seats": seats,
            "car_age": meta["ref_year"] - year,
        })
        for col in (f"name_{brand}", f"fuel_{fuel}", f"seller_type_{seller}"):
            if col in row:  # drop_first ki wajah se pehli category ka column nahi hota
                row[col] = 1
        X = pd.DataFrame([row], columns=columns)
        raw = float(model.predict(X)[0])
        floor = float(meta.get("price_min", 50000))
        price = max(raw, floor)
        mae = float(metrics["mae"])
        low, high = max(price - mae, floor), price + mae

        st.markdown(
            f"""
<div class="result">
  <div class="lbl">Estimated selling price</div>
  <div class="price">{inr(price)}</div>
  <div class="rng">{inr_full(price)} &nbsp;|&nbsp; Typical range: {inr(low)} to {inr(high)}</div>
</div>
""",
            unsafe_allow_html=True,
        )
        chips = [f"{brand}", f"{year}", f"{km:,} km", fuel, transmission, owner, f"{engine} CC", f"{power:g} bhp"]
        st.markdown("".join(f'<span class="chip">{c}</span>' for c in chips), unsafe_allow_html=True)
        if raw < floor:
            st.warning("Model ka andaaza bahut kam aaya, isliye data ke sabse kam price ko dikhaya gaya hai. "
                       "Is gaadi ke liye result kam bharosemand hai.")
        st.markdown(
            '<div class="note">Ye sirf ek andaaza hai. Asli price gaadi ki condition, shehar aur market par depend karta hai.</div>',
            unsafe_allow_html=True,
        )

with tab_about:
    st.markdown('<div class="sec">Model performance</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R² score", f"{metrics['r2']:.3f}")
    m2.metric("Average error (MAE)", inr(metrics["mae"]))
    m3.metric("Training rows", f"{metrics['n_train']:,}")
    m4.metric("Test rows", f"{metrics['n_test']:,}")
    st.markdown('<div class="sec" style="margin-top:22px">Ye kaise kaam karta hai</div>', unsafe_allow_html=True)
    st.markdown(
        """
1. Model ko puraani gaadiyon ke data (brand, saal, km, fuel, engine aadi) se **Linear Regression** se train kiya gaya hai.
2. Aap jo details bharte hain, wo usi format mein badalkar model ko di jati hain.
3. Model price ka andaaza deta hai, aur hum uske saath **average galti (MAE)** dikhate hain taaki range samajh aaye.
        """
    )
    st.caption("R² jitna 1 ke paas, model utna achha. Linear Regression simple model hai, isliye kuch gaadiyon par andaaza door ho sakta hai.")
