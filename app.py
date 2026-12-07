
# -*- coding: utf-8 -*-
"""
BUS 458: Analytics - From Data to Decisions
Loan Data Analysis
Vincent Zou fzou
"""

import streamlit as st
import pickle
import pandas as pd
import sklearn 

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & MODEL LOADING
# ---------------------------------------------------------
st.set_page_config(page_title="Loan Advisor", page_icon="🏦", layout="wide")

# Standard, simple model loading
@st.cache_resource
def load_model():
    with open("my_model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

st.title("🏦 Loan Advisor")
st.write("BUS 458 Final Loan Data Analysis: Loan approval estimating and lender routing")
st.divider()

# ---------------------------------------------------------
# 2. INPUT FORM (4-COLUMN LAYOUT)
# ---------------------------------------------------------
# Make the input form with 4 columns
st.subheader("Applicant Profile")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("##### Credit")
    fico = st.slider("FICO Score", min_value=300, max_value=850, value=635, step=1)
    bankrupt = st.radio("Ever Bankrupt or Foreclosed?", ["No", "Yes"], horizontal=True)

with col2:
    st.markdown("##### Loan")
    loan_amount = st.number_input("Requested Loan Amount ($)", min_value=1000, max_value=500000, value=44000, step=1000)
    reason = st.selectbox("Reason for Loan", ["cover_an_unexpected_cost", "credit_card_refinancing",
                                              "debt_conslidation", "home_improvement",
                                              "major_purchase", "other"])


with col3:
    st.markdown("##### Income & Housing")
    income = st.number_input("Monthly Gross Income ($)", min_value=1000, max_value=50000, value=5000, step=100)
    housing = st.number_input("Monthly Housing Payment ($)", min_value=0, max_value=50000, value=1700, step=50)

with col4:
    st.markdown("##### Employment")
    status = st.selectbox("Employment Status", ["full_time", "part_time", "unemployed"])
    if status == "unemployed":
        sector = "Unknown"
        st.caption("Does not apply.")
    else:
        sector = st.selectbox("Employment Sector", ["communication_services", "consumer_discretionary",
                                                    "consumer_staples", "energy", "financials",
                                                    "health_care", "industrials", "information_technology",
                                                    "materials", "real_estate", "utilities"])

# ---------------------------------------------------------
# 3. DATA PREPROCESSING
# ---------------------------------------------------------
# Assemble the live user inputs into a 1-row DataFrame
input_data = pd.DataFrame({
    "FICO_score": [fico],
    "Monthly_Gross_Income": [income],
    "Ever_Bankrupt_or_Foreclose": [1 if bankrupt == "Yes" else 0],
    "Housing_to_Income": [housing / income],
    "Loan_to_Income": [loan_amount / income],
    "Reason": [reason],
    "Employment_Status": [status],
    "Employment_Sector": [sector]
})

# One-hot encode categorical variables
input_data_encoded = pd.get_dummies(input_data, columns=["Reason", "Employment_Status", "Employment_Sector"])

# Align columns to match the exact schema the model saw during training
model_columns = model.feature_names_in_
for col in model_columns:
    if col not in input_data_encoded.columns:
        input_data_encoded[col] = 0

input_data_encoded = input_data_encoded[model_columns]

# ---------------------------------------------------------
# 4. PREDICTION & BUSINESS LOGIC
# ---------------------------------------------------------
st.divider()

# Give outliers a warning about less reliable model prediction
if not (385 <= fico <= 850 and 2000 <= income <= 14005
        and 300 <= housing <= 3300 and 5000 <= loan_amount <= 125000):
    st.warning("Prediction may be less reliable because of inputs outside of range.")

# Payout per approved loan for each lender, and the cutoff chosen in the codebook
payouts = {"A": 250, "B": 350, "C": 150}
cutoff = 0.15

if st.button("Find the Best Lender", type="primary", width="stretch"):
    # Score the same applicant with each lender
    rows = []
    for lender, payout in payouts.items():
        applicant = input_data_encoded.copy()
        applicant["Lender_B"] = 1 if lender == "B" else 0
        applicant["Lender_C"] = 1 if lender == "C" else 0
        approval_prob = model.predict_proba(applicant)[0][1]
        rows.append({"Lender": lender,
                     "Approval Probability": approval_prob,
                     "Payout if Approved ($)": payout,
                     "Expected Payout ($)": approval_prob * payout})
    results = pd.DataFrame(rows)

    # Recommend the lender with the highest expected payout
    best = results.loc[results["Expected Payout ($)"].idxmax()]
    st.subheader(f"Recommended Lender: {best['Lender']}")
    st.write(f"**Approval Probability at Lender {best['Lender']}:** {best['Approval Probability']*100:.1f}%  |  "
             f"**Expected Payout:** ${best['Expected Payout ($)']:.2f}")

    # Using the 0.15 cutoff
    if best["Approval Probability"] >= cutoff:
        st.success(f"The prediction is: **Likely Approved** 🟢 (probability at or above {cutoff:.0%})")
    else:
        st.error(f"The prediction is: **Likely Rejected** 🔴 (probability below {cutoff:.0%})")

    # Comparison table of all lenders
    st.markdown("##### Comparison Across Lenders")
    st.dataframe(results.round(3), hide_index=True, width="stretch")