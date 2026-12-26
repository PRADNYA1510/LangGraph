import streamlit as st
from matching_agent import MatchingAgent
st.title('Candidate Matching Agent - LangGraph')
if 'agent' not in st.session_state: st.session_state.agent=MatchingAgent(); st.session_state.msgs=[]
for role,txt in st.session_state.msgs: st.chat_message(role).markdown(txt)
if q:=st.chat_input('Find me candidates with React and 3+ years experience'):
    st.session_state.msgs += [('user',q),('assistant',st.session_state.agent.chat(q))]; st.rerun()