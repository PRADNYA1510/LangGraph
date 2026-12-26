

from typing import TypedDict, List, Dict, Annotated, Optional
import operator, re, os, glob, random
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

# ================= Milestone 1: File System Tools =================
@tool
def list_resume_files(folder: str = "resumes") -> List[str]:
    """List all resume files in a folder."""
    return glob.glob(f"{folder}/*.*")

@tool
def read_resume_file(path: str) -> str:
    """Read a resume file as text."""
    return open(path, encoding="utf-8", errors="ignore").read() if os.path.exists(path) else ""

# ================= Milestone 2: RAG Search Tool =================
# TODO: replace SAMPLE_CORPUS search with your Milestone 2 retriever, e.g.
# docs = vectorstore.similarity_search(query, k=k)
# return [{"id":d.metadata["id"],"name":d.metadata["name"],"text":d.page_content} for d in docs]
def _corpus():
    base=[
      ("C001","John","React TypeScript Node.js AWS 5 years led frontend team GraphQL"),
      ("C002","Jane","React JavaScript CSS 3 years UI design"),
      ("C003","Aisha","Python LangGraph RAG LLM React 4 years FastAPI"),
      ("C004","Rahul","Java Spring React 6 years microservices"),
      ("C005","Meera","React TypeScript GraphQL AWS 4 years testing Jest"),
    ]
    skills=["React","Python","Java","AWS","TypeScript","Node.js","RAG","LLM","GraphQL","Docker"]
    random.seed(42)
    for i in range(6,101):  # 100 resumes total for Part C screening
        s=random.sample(skills,3)
        base.append((f"C{i:03d}",f"Candidate{i}",f"{' '.join(s)} {random.randint(1,7)} years experience"))
    return [{"id":i,"name":n,"text":t} for i,n,t in base]
CORPUS=_corpus()

@tool
def rag_search_resumes(query: str, k: int = 10) -> List[Dict]:
    """RAG search over resumes. Returns top-k semantically relevant candidates."""
    q=set(re.findall(r"[a-z+#.]+",query.lower()))
    scored=[{**c,"rag_score":len(q & set(re.findall(r"[a-z+#.]+",c["text"].lower())))} for c in CORPUS]
    return sorted(scored,key=lambda x:-x["rag_score"])[:k]

# ================= Part A: Additional Tools =================
KNOWN=["react","typescript","javascript","node.js","python","java","spring","aws","docker","graphql","langgraph","rag","llm","fastapi","css","jest"]
@tool
def extract_requirements(jd: str) -> Dict:
    """Parse JD into must-have vs nice-to-have skills and minimum years."""
    low=jd.lower()
    # Explicit sections win; otherwise first-mentioned = must, aws/graphql/docker = nice unless 'must'
    must_section=re.search(r"must[- ]have[:\-](.*?)(nice|$)",low,re.S)
    nice_section=re.search(r"nice[- ]to[- ]have[:\-](.*)",low,re.S)
    if must_section:
        must=[s for s in KNOWN if s in must_section.group(1)]
        nice=[s for s in KNOWN if nice_section and s in nice_section.group(1)]
    else:
        found=[s for s in KNOWN if s in low]
        nice=[s for s in found if s in ("aws","graphql","docker") and f"must require {s}" not in low and f"must have {s}" not in low]
        must=[s for s in found if s not in nice]
    m=re.search(r"(\d+)\+?\s*years",low)
    return {"must_have":must,"nice_to_have":nice,"min_years":int(m.group(1)) if m else 0}

@tool
def compare_candidates(candidate_ids: List[str], shortlist: List[Dict]) -> str:
    """Head-to-head comparison table for given candidate IDs."""
    rows=[c for c in shortlist if c["id"] in candidate_ids]
    out="| Candidate | Score | Years | Strengths | Gaps | Recommendation |\n|---|---|---|---|---|---|\n"
    for c in rows:
        out+=f"| {c['name']} ({c['id']}) | {c['score']} | {c['years']} | {', '.join(c['strengths']) or '-'} | {', '.join(c['gaps']) or '-'} | {c['recommendation']} |\n"
    return out

@tool
def generate_interview_questions(candidate_id: str, shortlist: List[Dict]) -> List[str]:
    """Create screening questions tailored to strengths and gaps."""
    c=next((x for x in shortlist if x["id"]==candidate_id),None)
    if not c: return [f"Candidate {candidate_id} not in shortlist."]
    qs=[f"[{c['name']}] Deep-dive: describe a production project using {s}, your role and impact." for s in c["strengths"][:3]]
    qs+=[f"[{c['name']}] Gap probe: you lack {g} - how would you ramp up in 30 days?" for g in c["gaps"][:2]]
    qs.append(f"[{c['name']}] Why are you a fit for this role vs other candidates?")
    return qs

ALL_TOOLS=[list_resume_files,read_resume_file,rag_search_resumes,extract_requirements,compare_candidates,generate_interview_questions]

# ================= Agent State (Part A) =================
class AgentState(TypedDict):
    messages: Annotated[List[Dict], operator.add]   # conversation history
    jd: str                                          # original / refined JD
    requirements: Dict                               # {must_have, nice_to_have, min_years}
    candidates: List[Dict]                           # Round 1: top 10 from 100
    shortlist: List[Dict]                            # Round 2/3: ranked + reasoning per candidate
    previous_ranking: List[str]                      # for explaining ranking changes
    reasoning: Annotated[List[str], operator.add]    # agent reasoning trace
    report: str
    human_feedback: Optional[str]
    screening_round: int                             # 1, 2, or 3
    needs_refinement: bool

# ================= Nodes: exact workflow from brief =================
def parse_jd(state: AgentState):
    return {"screening_round":0,"reasoning":[f"[Parse JD] {state['jd'][:120]}"]}

def extract_requirements_node(state: AgentState):
    req=extract_requirements.invoke({"jd":state["jd"]})
    return {"requirements":req,"reasoning":[f"[Extract Requirements] must={req['must_have']} nice={req['nice_to_have']} min_years={req['min_years']}"]}

def search_resumes(state: AgentState):
# Part C Round 1: initial screen top 10 from 100
    query=" ".join(state["requirements"]["must_have"]+state["requirements"]["nice_to_have"]) or state["jd"]
    top10=rag_search_resumes.invoke({"query":query,"k":10})
    return {"candidates":top10,"screening_round":1,
            "reasoning":[f"[Search Resumes] Round 1: screened {len(CORPUS)} resumes -> top {len(top10)} via RAG"]}

def rank_candidates(state: AgentState):
# Part C Round 2: deep analysis of top 10
    req=state["requirements"]; ranked=[]
    for c in state["candidates"]:
        text=c["text"].lower()
        strengths=[s for s in req["must_have"] if s in text]
        nice_hit=[s for s in req["nice_to_have"] if s in text]
        gaps=[s for s in req["must_have"] if s not in text]
        yrs=int(re.search(r"(\d+) years",text).group(1)) if re.search(r"(\d+) years",text) else 0
# Explainable scoring: must 20ea, nice 5ea, experience capped, gap -10, under-years -15
        score=len(strengths)*20+len(nice_hit)*5+min(yrs,6)*5-len(gaps)*10
        if yrs<req["min_years"]: score-=15; gaps=gaps+[f"{req['min_years']}+ years (has {yrs})"]
        ranked.append({**c,"years":yrs,"score":score,"strengths":strengths+nice_hit,"gaps":gaps,
            "recommendation":"HIRE" if score>=60 and not gaps else "BORDERLINE" if score>=35 else "NO-HIRE",
            "improvement_suggestion":(f"Close gaps in {', '.join(gaps[:2])} via project/certification, then re-screen." if gaps else "Proceed to final interview."),
            "match_reasoning":f"{len(strengths)}/{len(req['must_have'])} must-have, {len(nice_hit)} nice-to-have, {yrs}y exp -> {score}"})
    ranked.sort(key=lambda x:-x["score"])
    change=""
    if state.get("previous_ranking"):
        change=f" Ranking changed from {state['previous_ranking'][:3]} to {[c['name'] for c in ranked[:3]]} due to refined criteria."
    return {"shortlist":ranked,"screening_round":2,"previous_ranking":[c["name"] for c in ranked],
            "reasoning":[f"[Rank Candidates] Round 2 deep analysis: {[(c['name'],c['score']) for c in ranked]}.{change}"]}

def generate_report(state: AgentState):
# Part C Round 3 + Explainability
    lines=[f"# Final Match Report\nRequirements: {state['requirements']}\n"]
    for i,c in enumerate(state["shortlist"],1):
        lines.append(f"## {i}. {c['name']} ({c['id']}) - {c['score']} pts - {c['recommendation']}\n"
                     f"- Why: {c['match_reasoning']}\n- Strengths: {', '.join(c['strengths']) or '-'}\n"
                     f"- Gaps: {', '.join(c['gaps']) or 'None'}\n- Improvement: {c['improvement_suggestion']}\n")
    return {"report":"\n".join(lines),"screening_round":3,
            "reasoning":["[Generate Report] Round 3: hire/no-hire recommendation with strengths/gaps/improvements"]}

def human_feedback_loop(state: AgentState):
    fb=(state.get("human_feedback") or "").strip()
    refine=bool(fb) and any(k in fb.lower() for k in ["add","must","require","only","instead","remove","increase","decrease","years"])
    return {"needs_refinement":refine,
            "reasoning":[f"[Human Feedback Loop] feedback='{fb or 'none'}' -> {'RE-RANK with new criteria' if refine else 'END'}"]}

def route_after_feedback(state: AgentState):
    return "extract_requirements" if state["needs_refinement"] else END

def build_graph():
    g=StateGraph(AgentState)
    g.add_node("parse_jd",parse_jd)
    g.add_node("extract_requirements",extract_requirements_node)
    g.add_node("search_resumes",search_resumes)
    g.add_node("rank_candidates",rank_candidates)
    g.add_node("generate_report",generate_report)
    g.add_node("human_feedback_loop",human_feedback_loop)
    g.add_edge(START,"parse_jd")
    g.add_edge("parse_jd","extract_requirements")
    g.add_edge("extract_requirements","search_resumes")
    g.add_edge("search_resumes","rank_candidates")
    g.add_edge("rank_candidates","generate_report")
    g.add_edge("generate_report","human_feedback_loop")
    g.add_conditional_edges("human_feedback_loop",route_after_feedback,
                            {"extract_requirements":"extract_requirements",END:END})
    return g.compile(checkpointer=MemorySaver())  # thread_id = conversation memory

# ================= Part B: Conversational Interface =================
class MatchingAgent:
    def __init__(self, thread_id="demo-1"):
        self.graph=build_graph(); self.config={"configurable":{"thread_id":thread_id}}; self.state=None
    def _run(self,jd,feedback=None):
        prev=[c["name"] for c in self.state["shortlist"]] if self.state else []
        self.state=self.graph.invoke(
            {"messages":[{"role":"user","content":jd}],"jd":jd,"requirements":{},"candidates":[],
             "shortlist":[],"previous_ranking":prev,"reasoning":[],"report":"",
             "human_feedback":feedback,"screening_round":0,"needs_refinement":False},config=self.config)
        return self.state
    def chat(self,query:str)->str:
        q=query.lower()
        if self.state and "compare" in q:
            n=int(re.search(r"top (\d+)",q).group(1)) if re.search(r"top (\d+)",q) else 3
            ids=[c["id"] for c in self.state["shortlist"][:n]]
            return compare_candidates.invoke({"candidate_ids":ids,"shortlist":self.state["shortlist"]})
        if self.state and q.startswith("why"):
 # "Why did John rank higher than Jane?" - resolve named candidates, fallback top2
            named=[c for c in self.state["shortlist"] if c["name"].lower() in q]
            a,b=(named+[self.state["shortlist"][0],self.state["shortlist"][1]])[:2]
            if a["score"]<b["score"]: a,b=b,a
            return (f"{a['name']} ({a['score']}) ranked higher than {b['name']} ({b['score']}).\n"
                    f"- {a['name']}: {a['match_reasoning']}; gaps={a['gaps']}\n"
                    f"- {b['name']}: {b['match_reasoning']}; gaps={b['gaps']}")
        if self.state and "interview" in q:
            named=[c for c in self.state["shortlist"] if c["name"].lower() in q]
            cid=(named[0] if named else self.state["shortlist"][0])["id"]
            return "\n".join(generate_interview_questions.invoke({"candidate_id":cid,"shortlist":self.state["shortlist"]}))
        if self.state and any(k in q for k in ["add","must","only","instead","remove","increase"]):
# Iterative refinement: merge feedback into JD, loop re-ranks, reasoning explains change
            state=self._run(self.state["jd"]+" "+query,feedback=query)
            return state["report"]+"\n\n## Reasoning Trace\n- "+"\n- ".join(state["reasoning"])
        state=self._run(query)
        return state["report"]+"\n\n## Reasoning Trace\n- "+"\n- ".join(state["reasoning"])

if __name__=="__main__":
    agent=MatchingAgent(); print("Matching Agent CLI | exit to quit")
    print("Try: Find me candidates with React and 3+ years experience")
    while True:
        q=input("\nYou: ").strip()
        if q.lower() in ("exit","quit"): break
        if q: print("\n"+agent.chat(q))
