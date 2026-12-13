"""Skill or Luck? Run: streamlit run app/streamlit_app.py"""
import streamlit as st

st.set_page_config(page_icon=":material/playing_cards:", layout="wide")

page = st.navigation(
    [
        st.Page(
            "app_pages/dashboard.py",
            title="Dashboard",
            icon=":material/query_stats:",
            url_path="Dashboard",
            default=True,
            help=(
                "See how win rate, variance, sample size, and bankroll change "
                "the chance of ruin and the hands needed to detect an edge."
            ),
        ),
        st.Page(
            "app_pages/skill_or_luck.py",
            title="Skill or luck?",
            icon=":material/playing_cards:",
            url_path="Skill_or_Luck",
            help=(
                "Guess whether a simulated player is a long-run winner from their "
                "profit curve, then compare your guess with the Bayesian posterior."
            ),
        ),
    ],
    position="top",
)

st.title(page.title, icon=page.icon)
page.run()
