"""The same agent as pingfarm/agent.py, with the routing drawn as a LangGraph state graph.

`Agent.handle` walks the steps with a for-loop. `GraphAgent.handle` runs the SAME step methods (`step_intake`, `step_photo`,
`step_profile`, `step_route`, then one of `step_spray` / `step_outlook` / `step_price` / `step_advice`) as nodes of a graph, with
conditional edges that stop as soon as a step has produced a reply:

    START -> intake -> photo -> profile -> route -+-> spray   -> END
              |         |        |         |      +-> outlook -> END
              +---------+--------+---------+      +-> price   -> END
                 (any step that sets a reply)      +-> advice  -> END
                       goes straight to END

Because the steps are shared, the two agents must give identical replies; tests/test_graph_agent.py checks exactly that.
The graph also gives a picture for free: `GraphAgent.mermaid()`.
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .agent import Agent, Reply, Turn

BRANCH_NODE = {"spray_timing": "spray", "outlook": "outlook", "price": "price"}  # anything else is a knowledge-base question: "advice"


class GraphState(TypedDict):
    turn: Turn


def _finished(turn: Turn) -> bool:
    return turn.reply is not None


class GraphAgent(Agent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.graph = self._build_graph()

    def _build_graph(self):
        g = StateGraph(GraphState)

        def as_node(step):
            def run(state: GraphState) -> GraphState:
                step(state["turn"])
                return {"turn": state["turn"]}
            return run

        steps = {"intake": self.step_intake, "photo": self.step_photo, "profile": self.step_profile, "route": self.step_route,
                 "spray": self.step_spray, "outlook": self.step_outlook, "price": self.step_price, "advice": self.step_advice}
        for name, step in steps.items():
            g.add_node(name, as_node(step))

        g.add_edge(START, "intake")
        for here, nxt in (("intake", "photo"), ("photo", "profile"), ("profile", "route")):
            g.add_conditional_edges(here, lambda s, nxt=nxt: END if _finished(s["turn"]) else nxt, {END: END, nxt: nxt})
        g.add_conditional_edges(
            "route",
            lambda s: END if _finished(s["turn"]) else BRANCH_NODE.get(s["turn"].intent, "advice"),
            {END: END, "spray": "spray", "outlook": "outlook", "price": "price", "advice": "advice"})
        for final in ("spray", "outlook", "price", "advice"):
            g.add_edge(final, END)
        return g.compile()

    def handle(self, user_id: str, text: str | None = None, image: bytes | None = None,
               location: tuple[float, float] | None = None) -> Reply:
        result = self.graph.invoke({"turn": Turn(user_id=user_id, text=text, image=image, location=location)})
        return result["turn"].reply

    def mermaid(self) -> str:
        """The graph as a Mermaid diagram (paste into any Markdown viewer that supports Mermaid)."""
        return self.graph.get_graph().draw_mermaid()
