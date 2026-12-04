import streamlit as st
import plotly.graph_objects as go
from car_agent import CarAgent, COMPANY, CURRENT_YEAR

st.set_page_config(page_title="Car Price & Alternatives Agent", layout="wide")
st.markdown("<style>h1{color:#e74c3c;}</style>", unsafe_allow_html=True)

@st.cache_resource
def get_agent():
    return CarAgent("car_data.csv")

agent = get_agent()
df = agent.df
st.title("Car Price & Alternatives Agent")
st.markdown("### Fair price estimate + similar cars from other companies")

st.sidebar.title("Car Details")
company = st.sidebar.selectbox("Company", sorted(df["company"].unique()))
model = st.sidebar.selectbox("Model", sorted(df[df["company"] == company]["model"].unique()),
                             format_func=str.title)
mdf = df[df["model"] == model]                        # rows for the chosen model
y_min, y_max = int(mdf["Year"].min()), int(mdf["Year"].max())
if y_min < y_max:
    year = st.sidebar.slider("Manufacturing Year", y_min, y_max, (y_min + y_max) // 2, key=f"y_{model}")
else:
    year = y_min
    st.sidebar.info(f"Data has only {model.title()} {year}")
km = st.sidebar.number_input("Kilometers Driven", 500, 300000, 40000, 1000)
fuels = sorted(mdf["fuel"].unique())
fuel = st.sidebar.radio("Fuel Type", fuels, horizontal=True, key=f"f_{model}")
transs = sorted(mdf[mdf["fuel"] == fuel]["trans"].unique())
trans = st.sidebar.radio("Transmission", transs, horizontal=True, key=f"t_{model}_{fuel}")
owner = st.sidebar.selectbox("Owner", ["1st", "2nd", "3rd"])
asking = st.sidebar.number_input("Asking price in lakhs (optional, 0 = use estimate)", 0.0, 50.0, 0.0, 0.1)
tol = st.sidebar.slider("Price tolerance ±%", 5, 30, 10)
go_btn = st.sidebar.button("Find alternatives", type="primary", use_container_width=True)

if go_btn:
    est, recs = agent.recommend(model, year, km, fuel, trans, owner, asking or None, tol / 100)
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated fair price", f"₹{est:.2f} L")
    c2.metric("Expected range", f"₹{est*0.9:.2f}L - ₹{est*1.1:.2f}L")
    c3.metric("Alternatives found", len(recs))
    fig = go.Figure(go.Indicator(mode="gauge+number", value=est, number={"prefix": "₹", "suffix": "L"},
                                 gauge={"axis": {"range": [0, max(est * 1.6, 1)]}, "bar": {"color": "#e74c3c"}}))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Alternatives from other companies at a similar price")
    if recs.empty:
        st.warning("No alternatives found - try a wider tolerance.")
    else:
        st.dataframe(recs.rename(columns={"price": "price (L)", "why": "why suggested"}),
                     use_container_width=True, hide_index=True)
else:
    st.info("Enter car details in the sidebar and click **Find alternatives**")

st.markdown("---")
m = agent.metrics
a, b, c, d = st.columns(4)
a.metric("Algorithm", "Random Forest")
b.metric("R² (test)", m["R2"])
c.metric("R² (5-fold CV)", m["CV_R2"])
d.metric("Cars in dataset", m["rows"])
