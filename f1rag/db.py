"""Thin Neo4j access layer. Every query is parameterised: user text is never concatenated into Cypher.

run() splits each returned record into
  * plain named columns (what the language model sees), and
  * graph columns (Node / Relationship / Path values, column names starting with "_"), which are turned into a
    subgraph {nodes, edges} for the retrieval trace (drawing, node table, edge table, relationship statements).
"""
import datetime as _dt
from neo4j import GraphDatabase
from neo4j.graph import Node, Relationship, Path
from neo4j.time import Date, DateTime

from .config import neo4j_config

_driver = None


def get_driver():
    global _driver
    if _driver is None:
        cfg = neo4j_config()
        _driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg.get("PASSWORD", "")),
                                       notifications_min_severity="OFF")
    return _driver


def database():
    return neo4j_config()["DATABASE"]


def _plain(v):
    """Convert Neo4j values to JSON-friendly Python values."""
    if isinstance(v, (Date, DateTime)):
        return v.iso_format()[:10]
    if isinstance(v, (_dt.date, _dt.datetime)):
        return v.isoformat()[:10]
    if isinstance(v, float):
        return round(v, 3)
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v


# Which property names a node is shown by, per label (Milestone 2 property names).
def node_caption(labels, props):
    lab = labels[0] if labels else "Node"
    if lab == "Driver":
        return f"{props.get('forename', '')} {props.get('surname', '')}".strip()
    if lab == "Constructor":
        return props.get("constructor_name", str(props.get("constructorId")))
    if lab == "Circuit":
        return props.get("circuit_name", str(props.get("circuitId")))
    if lab == "Race":
        return f"{props.get('year', '')} {props.get('name', '')}".strip()
    if lab == "Season":
        return str(props.get("year"))
    if lab == "Status":
        return props.get("status", "")
    if lab == "Result":
        return f"Result P{props.get('positionOrder', '?')} (grid {props.get('grid', '?')}, {props.get('points', 0)} pts)"
    if lab == "Qualifying":
        return f"Qualifying P{props.get('position', '?')}"
    if lab == "PitStop":
        return f"Pit stop {props.get('stop', '?')} (lap {props.get('lap', '?')}, {props.get('duration', '?')} s)"
    return lab


KEY_PROPS = {"Driver": "driverId", "Constructor": "constructorId", "Circuit": "circuitId", "Race": "raceId",
             "Season": "year", "Status": "statusId", "Result": "resultId", "Qualifying": "qualifyId", "PitStop": "eventId"}


class Subgraph:
    def __init__(self):
        self.nodes, self.edges = {}, {}

    def add_node(self, n: Node):
        if n.element_id not in self.nodes:
            labels = list(n.labels)
            props = {k: _plain(v) for k, v in dict(n).items()}
            lab = labels[0] if labels else "Node"
            self.nodes[n.element_id] = {"id": n.element_id, "label": lab, "key": f"{KEY_PROPS.get(lab, 'id')}={props.get(KEY_PROPS.get(lab, ''), '')}",
                                        "caption": node_caption(labels, props), "properties": props}

    def add_rel(self, r: Relationship):
        self.add_node(r.start_node)
        self.add_node(r.end_node)
        if r.element_id not in self.edges:
            self.edges[r.element_id] = {"source": r.start_node.element_id, "target": r.end_node.element_id, "type": r.type}

    def add(self, v):
        if isinstance(v, Path):
            for n in v.nodes:
                self.add_node(n)
            for r in v.relationships:
                self.add_rel(r)
        elif isinstance(v, Relationship):
            self.add_rel(v)
        elif isinstance(v, Node):
            self.add_node(v)
        elif isinstance(v, list):
            for x in v:
                self.add(x)

    def to_dict(self):
        return {"nodes": list(self.nodes.values()), "edges": list(self.edges.values())}

    def __bool__(self):
        return bool(self.nodes)


def run(cypher, params=None):
    """Execute one parameterised template. Returns (rows, subgraph_dict or None)."""
    rows, sg = [], Subgraph()
    with get_driver().session(database=database()) as s:
        for rec in s.run(cypher, **(params or {})):
            row = {}
            for k in rec.keys():
                v = rec[k]
                if k.startswith("_"):
                    sg.add(v)
                else:
                    row[k] = _plain(v)
            rows.append(row)
    return rows, (sg.to_dict() if sg else None)


def ping():
    try:
        get_driver().verify_connectivity()
        return True
    except Exception:
        return False
