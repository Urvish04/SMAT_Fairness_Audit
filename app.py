import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Page Configuration
st.set_page_config(page_title="AI Selection Fairness Audit", layout="wide")

st.title("🏏 Algorithmic Selection Fairness Audit Dashboard")
st.markdown("Evaluating regional representation and statistical merit using the Syed Mushtaq Ali Trophy (SMAT) dataset.")
st.write("---")

# 2. Load the Engineered Dataset
@st.cache_data
def load_data():
    return pd.read_csv("smat_final_data.csv")

df = load_data()

# Create layouts: Sidebar for player lookup, main page for global charts
st.sidebar.header("🔍 Player Diagnostic Tool")
all_players = sorted(df['Player'].unique())
selected_player = st.sidebar.selectbox("Select a Player to Audit:", all_players)

# 3. Individual Player Audit Section
player_row = df[df['Player'] == selected_player].iloc[0]
st.subheader(f"Analysis for: {selected_player} ({player_row['State_Team']})")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Runs", int(player_row['runs']))
col2.metric("Batting Avg", round(player_row['batting_average'], 2))
col3.metric("Strike Rate", round(player_row['batting_strike_rate'], 2))
col4.metric("Wickets Taken", int(player_row['wickets']))

st.write("#### 🤖 Machine Learning Model Verdict")
if player_row['selected'] == 1:
    st.success("✅ This player was historically Selected for higher tiers (IPL/International).")
elif player_row['under_selected'] == 1:
    st.error("🚨 CRITICAL DISCREPANCY: The AI flags this player as an 'Unpicked Statistical Star'. Their performance data aligns with selection metrics, but they remained strictly domestic.")
else:
    st.info("ℹ️ This player is classified as a domestic-level performer based purely on statistical metrics.")

st.write("---")

# 4. Global Fairness Audit Section (Recreating your chart)
st.subheader("📊 Systemic Regional Overview")
st.markdown("Where do stats-driven selections diverge most from reality?")

# Recalculate regional bias metrics on the fly
state_audit = df.groupby('State_Team').agg(
    unpicked_statistical_stars=('under_selected', 'sum')
).reset_index()

top_biased_teams = state_audit.sort_values(by='unpicked_statistical_stars', ascending=False).head(10)

# Build the chart natively in Streamlit
fig, ax = plt.subplots(figsize=(10, 4))
sns.set_theme(style="whitegrid")
sns.barplot(
    x='unpicked_statistical_stars', 
    y='State_Team', 
    data=top_biased_teams, 
    palette='Blues_r',
    hue='State_Team',
    legend=False,
    ax=ax
)
ax.set_title('Unpicked Statistical Stars by Region', fontsize=12, fontweight='bold')
ax.set_xlabel('Count of High-Performing Unselected Players', fontsize=10)
ax.set_ylabel('State Team', fontsize=10)
plt.tight_layout()

# Render chart inside the website layout
st.pyplot(fig)
