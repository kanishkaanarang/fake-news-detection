import streamlit as st
from src.trust_pipeline import TrustedFakeNewsSystem

# -----------------------------
# App config
# -----------------------------
st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detection & Verification System")
st.markdown(
    """
This system **does not claim absolute truth**.  
It combines **machine learning predictions** with **cross-source verification**
to assess **risk and credibility** of news articles.
"""
)

# -----------------------------
# Load system (cached)
# -----------------------------
@st.cache_resource
def load_system():
    return TrustedFakeNewsSystem()

system = load_system()

# -----------------------------
# User input
# -----------------------------
st.subheader("Paste a news article or claim")
user_text = st.text_area(
    "News text",
    height=250,
    placeholder="Paste the full news article or claim here..."
)

# -----------------------------
# Run analysis
# -----------------------------
if st.button("Analyze News"):
    if not user_text.strip():
        st.warning("Please enter some news text.")
    else:
        with st.spinner("Analyzing with ML model and verifying sources..."):
            result = system.analyze(user_text)

        st.subheader("🔍 Analysis Result")

        # Prediction
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Model Prediction", result["model_prediction"])
        with col2:
            st.metric("Confidence", f"{result['confidence']:.4f}")

        # Verdict
        st.markdown("### 🧠 Final Verdict")
        st.info(result["final_verdict"])

        # Verification details
        st.markdown("### 🔗 Cross-Source Verification")
        st.write(
            f"**Trusted sources found:** {result['trusted_sources_found']}"
        )

        if result["sources_checked"]:
            with st.expander("Sources checked"):
                for src in result["sources_checked"]:
                    st.write(f"- {src}")
        else:
            st.write("No sources found.")

        # Disclaimer
        st.markdown("---")
        st.caption(
            "⚠️ This tool provides a **risk assessment**, not a fact-checking verdict. "
            "Always verify critical information with trusted sources."
        )
