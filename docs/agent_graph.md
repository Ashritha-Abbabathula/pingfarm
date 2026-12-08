# The conversation graphs

## Village computer-centre mode (default): `pingfarm/kiosk/flow.py`

```mermaid
graph TD;
    start([start]) --> who;
    who -. picking a name, Start, End .-> speak;
    who -.-> read;
    read -.-> soil; read -.-> water; read -.-> sell; read -.-> care; read -.-> photo; read -.-> chat;
    read -. buttons that only need a prompt, warnings .-> speak;
    soil --> speak; water --> speak; sell --> speak; care --> speak; photo --> speak; chat --> speak;
    speak --> stop([end]);
```

`care` calls the question-and-answer agent below, so the same search, topic gate and safety checks apply.

## Classic mode as a graph: `pingfarm/graph_agent.py`

`pingfarm/graph_agent.py` runs the same step methods as `pingfarm/agent.py`, wired as a graph. Any step that sets a reply sends the message straight to the end.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	photo(photo)
	profile(profile)
	route(route)
	spray(spray)
	outlook(outlook)
	price(price)
	advice(advice)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	intake -.-> __end__;
	intake -.-> photo;
	photo -.-> __end__;
	photo -.-> profile;
	profile -.-> __end__;
	profile -.-> route;
	route -.-> __end__;
	route -.-> advice;
	route -.-> outlook;
	route -.-> price;
	route -.-> spray;
	advice --> __end__;
	outlook --> __end__;
	price --> __end__;
	spray --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

tests/test_graph_agent.py plays 10 scripted conversations and 4 photo cases through both agents and checks the replies are identical.
