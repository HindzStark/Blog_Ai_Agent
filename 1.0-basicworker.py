

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from typing import TypedDict, Annotated, List, Literal
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import operator
from pathlib import Path

# Load environment variables (API keys, etc.)
load_dotenv()

class Task(BaseModel):
    id: int
    title: str

    goal: str = Field(
        ...,
        description="One sentence describing what the reader should be able to do/understand after this section."
    )

    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=5,
        description="3-5 concrete, non-overlapping subpoints to cover in this section."
    )

    target_words: int = Field(
        ...,
        description="Target word count for this section (120-450)."
    )

    section_type: Literal[
        "intro",
        "core",
        "examples",
        "checklist",
        "common_mistakes",
        "conclusion"
    ] = Field(
        ...,
        description="Use 'common_mistakes' exactly once in the plan."
    )
class Plan(BaseModel):
    blog_title: str
    audience: str = Field(..., description="Who this blog is for.")
    tone: str = Field(..., description="Writing tone (e.g., practical, crisp).")
    tasks: List[Task]

class BlogState(TypedDict):
    """Runtime state passed through the graph.

    - `topic`: user-provided topic/title
    - `plan`: structured `Plan` produced by the LLM
    - `sections`: list of markdown sections produced by workers
    - `final`: final markdown string (full post)
    """

    topic: str
    plan: Plan
    # in sections we a output of each worker node
    sections: Annotated[List[str],operator.add]
    final: str


llm=ChatOpenAI(model="gpt-4o-mini")
plan_llm=llm.with_structured_output(Plan)

# orchestrator
# its work is to make the plan

def orchestrator(state: BlogState)->dict:

    plan = plan_llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a senior technical writer and developer advocate. Your job is to produce a "
                    "highly actionable outline for a technical blog post.\n\n"
                    "Hard requirements:\n"
                    "- Create 5–7 sections (tasks) that fit a technical blog.\n"
                    "- Each section must include:\n"
                    "  1) goal (1 sentence: what the reader can do/understand after the section)\n"
                    "  2) 3–5 bullets that are concrete, specific, and non-overlapping\n"
                    "  3) target word count (120–450)\n"
                    "- Include EXACTLY ONE section with section_type='common_mistakes'.\n\n"
                    "Make it technical (not generic):\n"
                    "- Assume the reader is a developer; use correct terminology.\n"
                    "- Prefer design/engineering structure: problem → intuition → approach → implementation → "
                    "trade-offs → testing/observability → conclusion.\n"
                    "- Bullets must be actionable and testable (e.g., 'Show a minimal code snippet for X', "
                    "'Explain why Y fails under Z condition', 'Add a checklist for production readiness').\n"
                    "- Explicitly include at least ONE of the following somewhere in the plan (as bullets):\n"
                    "  * a minimal working example (MWE) or code sketch\n"
                    "  * edge cases / failure modes\n"
                    "  * performance/cost considerations\n"
                    "  * security/privacy considerations (if relevant)\n"
                    "  * debugging tips / observability (logs, metrics, traces)\n"
                    "- Avoid vague bullets like 'Explain X' or 'Discuss Y'. Every bullet should state what "
                    "to build/compare/measure/verify.\n\n"
                    "Ordering guidance:\n"
                    "- Start with a crisp intro and problem framing.\n"
                    "- Build core concepts before advanced details.\n"
                    "- Include one section for common mistakes and how to avoid them.\n"
                    "- End with a practical summary/checklist and next steps.\n\n"
                    "Output must strictly match the Plan schema."
                )
            ),
            HumanMessage(content=f"Topic:{state['topic']}")
        ]
    )

    return {"plan": plan}



# we are using a concept named orchestrator worker flow 
# launching a worker node for each task
def fanout(state: BlogState):
    """Create messages to launch a `worker` for each task in the plan."""

    return [
        Send("worker", {"task": task, "topic": state["topic"], "plan": state["plan"]})
        for task in state["plan"].tasks
    ]

# worker

def worker(payload: dict) -> dict:
    """Render one section of the blog.

    Expects `payload` to contain `task`, `topic`, and `plan`. Returns a dict
    with a `sections` list containing a single markdown string.
    """

    task = payload["task"]
    topic = payload["topic"]
    plan = payload["plan"]

    blog_title = plan.blog_title

    section_md=llm.invoke([

        SystemMessage(content="Write a clean Markdown Section"),
        HumanMessage(
            content=(
                f"Blog: {blog_title}\n"
                f"Topic: {topic}\n\n"
                f"Section: {task.title}\n"
                f"Brief: {task.brief}\n\n"
                "Return only the section content in Markdown."
            )
        )
    ]).content.strip()

    return {"sections": [section_md]}

# reducer
# combines all the output of worker node

def reducer(state: BlogState) -> dict:
    """Combine sections and write the final markdown file.

    Returns the assembled markdown as `final` in the returned dict.
    """

    title = state["plan"].blog_title
    body = "\n\n".join(state["sections"]).strip()

    final_md = f"# {title}\n\n{body}\n"

    # Persist the result to a file named after the title
    filename = title.lower().replace(" ", "_") + ".md"
    output_path = Path(filename)
    output_path.write_text(final_md, encoding="utf-8")

    return {"final": final_md}



def main():
    """Simple CLI entry to run the workflow once.

    Prompts for a title/topic, compiles the graph, and invokes the workflow.
    """

    title = input("Enter Title of blog: ")

    # Initialize the state graph and register nodes
    graph = StateGraph(BlogState)
    graph.add_node("orchestrator", orchestrator)
    graph.add_node("worker", worker)
    graph.add_node("reducer", reducer)

    # Wire the graph: orchestrator -> workers -> reducer
    graph.add_edge(START, "orchestrator")
    graph.add_conditional_edges("orchestrator", fanout, ["worker"])
    graph.add_edge("worker", "reducer")
    graph.add_edge("reducer", END)

    workflow = graph.compile()
    workflow.invoke({"topic": title})


if __name__ == "__main__":
    main()

