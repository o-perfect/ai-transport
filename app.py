"""Corridor Risk Agent with a live map: Streamlit UI.

Run with:  streamlit run app.py
Input is natural language only: you ask the agent in the chat (right), and the
routes, chokepoint scenario and route decision from its latest answer are drawn on
the map (left), with route cards below it. They meet in st.session_state (keys
in shared_state.py). Presentation lives in ui/ (styles.css, components.py, map.py).
"""
import streamlit as st
from streamlit_folium import st_folium

from app_chat import chat_panel
from shared_state import AGENT_BUSY, AGENT_ROUTES
from ui import components as ui
from ui.map import route_map

MAP_HEIGHT = 640
CHAT_MESSAGES_HEIGHT = MAP_HEIGHT - 152  # chat card (title + messages + input) ends level with the map

st.set_page_config(page_title="Corridor Risk Agent", page_icon="🛰️", layout="wide")
ui.inject_css()
ui.header(busy=st.session_state.get(AGENT_BUSY, False))
if not st.session_state.get("intro_hidden"):
    with st.container(key="intro"):  # "How it works" card until the user closes it
        with st.container(horizontal=True, vertical_alignment="top"):
            ui.intro_lead()
            if st.button("Got it", icon=":material/close:", key="intro_close", width="content"):
                st.session_state["intro_hidden"] = True
                st.rerun()
        ui.intro_steps()



def draw_results(routes, live=False):
    """Map and route cards. live: drawn a second time in this run, while the agent is
    still writing its report, so widgets need other keys than in the first drawing."""
    features = routes.get("features", [])
    suffix = "_live" if live else ""
    with st.container(key=f"map_card{suffix}"):
        st_folium(route_map(routes), height=MAP_HEIGHT, use_container_width=True, returned_objects=[],
                  key=f"map{suffix}")
    if features:
        with st.container(horizontal=True, vertical_alignment="center", key=f"results_head{suffix}"):
            ui.results_title(features)
            if st.button("Clear map", icon=":material/layers_clear:", width="content", key=f"clear_map{suffix}",
                         disabled=st.session_state.get(AGENT_BUSY, False)):
                del st.session_state[AGENT_ROUTES]
                st.rerun()
        ui.kpi_strip(routes)
        ui.route_cards(routes)
        with st.expander("Table view"):
            st.dataframe(ui.route_table(features), hide_index=True, width="stretch", key=f"route_table{suffix}")


left, right = st.columns([3, 2], gap="medium")
with right:
    run_turn = chat_panel(height=CHAT_MESSAGES_HEIGHT)
results = left.empty()
with results.container():
    draw_results(st.session_state.get(AGENT_ROUTES, {}))
if run_turn:  # after the map is drawn, so it stays visible while the agent works
    shown = []

    def show_decision(routes):
        """Show the agent's decision at once; the report takes another half minute."""
        if not shown:  # with several trade lanes, the last one is drawn when the turn ends
            shown.append(True)
            with results.container():
                draw_results(routes, live=True)

    run_turn(on_decision=show_decision)
