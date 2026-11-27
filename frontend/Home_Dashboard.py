"""Streamlit Home Dashboard for AgroPulse Copilot."""

import streamlit as st
import requests
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="AgroPulse Copilot", page_icon="🌾", layout="wide")

# --- Sidebar Configuration ---
st.sidebar.title("⚙️ System Configuration")
API_URL = st.sidebar.text_input("FastAPI Backend URL", "http://127.0.0.1:8000")
st.sidebar.markdown("---")
st.sidebar.info("AgroPulse Copilot v1.0.0\nEnterprise AI for Smallholder Farmers")

# --- Main Dashboard ---
st.title("🌾 AgroPulse Copilot: Stakeholder Command Center")
st.markdown("Real-time IoT telemetry, hydrological KPIs, and AI-driven crop insights.")

# ==========================================
# NEW: OpenWeatherMap Integration Section
# ==========================================
st.markdown("---")
st.subheader("🌍 Real-Time Farm Environment (OpenWeatherMap API)")
st.caption("Enter your farm's nearest city to fetch live weather telemetry.")

col_city, col_btn = st.columns([3, 1])
with col_city:
    city_name = st.text_input("City Name (e.g., Lahore, Multan)", value="Lahore", label_visibility="collapsed")
with col_btn:
    fetch_weather = st.button("🔄 Fetch Live Data", use_container_width=True)

if fetch_weather:
    with st.spinner(f"Connecting to OpenWeatherMap for {city_name}..."):
        try:
            # Call the backend endpoint we created
            response = requests.get(f"{API_URL}/api/v1/copilot/weather?city={city_name}", timeout=10)
            response.raise_for_status()
            st.session_state['live_weather'] = response.json()
            st.success(f"✅ Live data fetched for {st.session_state['live_weather']['city']}!")
        except requests.exceptions.HTTPError:
            st.error("❌ City not found or API Key invalid. Check backend logs.")
        except Exception as e:
            st.error(f"❌ Failed to fetch weather: {e}")

# Display Weather Metrics (Uses session state or fallback mock data)
weather = st.session_state.get('live_weather', {
    "city": "Mock City", "temperature_c": 25.0, "humidity_pct": 60.0, 
    "wind_speed_ms": 2.5, "description": "clear sky"
})

w1, w2, w3, w4 = st.columns(4)
w1.metric("🌡️ Live Temperature", f"{weather['temperature_c']}°C")
w2.metric("💧 Live Humidity", f"{weather['humidity_pct']}%")
w3.metric("💨 Wind Speed", f"{weather['wind_speed_ms']} m/s")
w4.metric("☁️ Conditions", weather['description'].title())


# ==========================================
# EXISTING: Mock Telemetry & Hydrology KPIs
# ==========================================
st.markdown("---")
st.subheader("💧 Hydrological KPIs & Irrigation Logic")

try:
    response = requests.post(f"{API_URL}/api/v1/telemetry/mock", timeout=5)
    data = response.json()
    hydrology = data.get("hydrology", {})
    action_window = data.get("action_window", {})
except Exception:
    st.warning("⚠️ FastAPI backend is offline. Displaying mock data for UI demonstration.")
    hydrology = {"et0_fao_mm_day": 5.4, "soil_moisture_pct": 22.5}
    action_window = {"can_spray_today": True, "irrigation_due_hours": 18, "wind_warning": False}

col1, col2, col3, col4 = st.columns(4)
col1.metric("Reference Evapotranspiration (ET0)", f"{hydrology.get('et0_fao_mm_day', 0):.2f} mm/day")
col2.metric("Current Soil Moisture", f"{hydrology.get('soil_moisture_pct', 0):.1f}%")
col3.metric("Irrigation Due In", f"{action_window.get('irrigation_due_hours', 0)} hours")
col4.metric("Safe to Spray Today", "✅ Yes" if action_window.get("can_spray_today") else "❌ No")


# ==========================================
# EXISTING: SHAP Explainability Chart
# ==========================================
st.markdown("---")
st.header("🧠 AI Crop Suitability & SHAP Explainability")
st.markdown("Why did the AI recommend this specific crop? The SHAP values show the exact impact of each soil feature.")

shap_data = pd.DataFrame({
    "Feature": ["Nitrogen", "Phosphorus", "Potassium", "Moisture", "pH", "Temperature"],
    "SHAP Value": [0.45, -0.12, 0.30, 0.65, -0.05, 0.20]
})

fig = px.bar(
    shap_data, x="Feature", y="SHAP Value", 
    color="SHAP Value", 
    color_continuous_scale="RdYlGn",
    title="Feature Attribution (SHAP) for Optimal Crop Prediction"
)
st.plotly_chart(fig, use_container_width=True)


# ==========================================
# EXISTING: System Status
# ==========================================
st.markdown("---")
st.header("🟢 System Health")
try:
    health = requests.get(f"{API_URL}/health", timeout=2).json()
    st.success(f"Backend Status: **{health.get('status', 'Unknown').upper()}**")
except Exception:
    st.error("Backend Status: **OFFLINE**")