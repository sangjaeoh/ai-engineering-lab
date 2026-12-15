import os
import re
from pathlib import Path

import yaml
from dotenv import find_dotenv, load_dotenv
from neo4j import Driver, GraphDatabase, RoutingControl

# 환경설정 로드
load_dotenv(find_dotenv())

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "ai_password")

BASE_DIR = Path(__file__).resolve().parent
ONTOLOGY_PATH = BASE_DIR / "ontology.yaml"
SEED_PATH = BASE_DIR / "seed_data.yaml"
IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


# YAML 파일 로드
def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# Neo4j 드라이버 생성
def make_driver() -> Driver:
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
    driver.verify_connectivity()
    return driver


# 스키마 식별자와 관계 참조 검증
def validate_schema(classes: list[str], relations: dict) -> None:
    for label in classes:
        if not IDENT_RE.fullmatch(label):
            raise ValueError(f"잘못된 클래스 이름: {label}")
    for rel_type, spec in relations.items():
        if not IDENT_RE.fullmatch(rel_type):
            raise ValueError(f"잘못된 관계 이름: {rel_type}")
        if spec["source"] not in classes or spec["target"] not in classes:
            raise ValueError(f"선언되지 않은 클래스를 참조한 관계: {rel_type}")


# 노드와 라벨 매핑 수집
def collect_nodes(
    classes: list[str], *sources: dict
) -> tuple[list[tuple[str, dict]], dict[str, str]]:
    allowed = set(classes)
    nodes: list[tuple[str, dict]] = []
    node_labels: dict[str, str] = {}

    for source in sources:
        for label, items in source.get("nodes", {}).items():
            if label not in allowed:
                raise ValueError(f"허용되지 않은 클래스: {label}")
            for item in items:
                node_id = item["id"]
                if node_id in node_labels:
                    raise ValueError(f"중복된 노드 ID: {node_id}")
                node_labels[node_id] = label
                nodes.append((label, item))

    return nodes, node_labels


# 관계가 온톨로지 규칙에 맞는지 검증
def validate_edge(edge: dict, relations: dict, node_labels: dict[str, str]) -> None:
    rel_type = edge["type"]
    if rel_type not in relations:
        raise ValueError(f"허용되지 않은 관계: {rel_type}")

    for endpoint in ("source", "target"):
        if edge[endpoint] not in node_labels:
            raise ValueError(f"존재하지 않는 노드 ID: {edge[endpoint]}")

    src_label = node_labels[edge["source"]]
    dst_label = node_labels[edge["target"]]
    spec = relations[rel_type]
    if src_label != spec["source"] or dst_label != spec["target"]:
        raise ValueError(
            f"연결 규칙 위반: ({src_label})-[:{rel_type}]->({dst_label}), "
            f"허용: ({spec['source']})-[:{rel_type}]->({spec['target']})"
        )


# 온톨로지 위반 입력 차단 확인
def demo_schema_guard(relations: dict, node_labels: dict[str, str]) -> None:
    invalid_edges = [
        {"type": "SOLD_BY", "source": "MK-200", "target": "promo_winter_homecafe"},
        {"type": "LIKES", "source": "MK-200", "target": "FT-CB12"},
    ]
    print("[1. 온톨로지 위반 차단]")
    for edge in invalid_edges:
        try:
            validate_edge(edge, relations, node_labels)
        except ValueError as err:
            print(f"  차단됨: {err}")


# 클래스별 고유 식별자 제약 생성
def setup_constraints(driver: Driver, classes: list[str]) -> None:
    for label in classes:
        constraint_name = f"{label.lower()}_id_unique"
        driver.execute_query(
            f"CREATE CONSTRAINT {constraint_name} IF NOT EXISTS "
            f"FOR (n:`{label}`) REQUIRE n.id IS UNIQUE"
        )


# 검증된 노드와 관계를 Neo4j에 적재
def load_graph(
    driver: Driver,
    nodes: list[tuple[str, dict]],
    edges: list[dict],
    relations: dict,
    node_labels: dict[str, str],
) -> None:
    for edge in edges:
        validate_edge(edge, relations, node_labels)

    def write_all(tx) -> None:
        tx.run("MATCH (n) DETACH DELETE n")
        for label, props in nodes:
            tx.run(
                f"MERGE (n:`{label}` {{id: $id}}) SET n += $props",
                id=props["id"],
                props=props,
            )
        for edge in edges:
            src_label = node_labels[edge["source"]]
            dst_label = node_labels[edge["target"]]
            rel_type = edge["type"]
            tx.run(
                f"MATCH (a:`{src_label}` {{id: $source}}), (b:`{dst_label}` {{id: $target}}) "
                f"MERGE (a)-[r:`{rel_type}`]->(b) SET r += $props",
                source=edge["source"],
                target=edge["target"],
                props=edge.get("props", {}),
            )

    with driver.session() as session:
        session.execute_write(write_all)


# APOC 메타 스키마와 적재 현황 조회
def inspect_apoc_schema(driver: Driver) -> None:
    counts = driver.execute_query(
        "MATCH (n) WITH count(n) AS nodes RETURN nodes, COUNT { ()-->() } AS rels",
        routing_=RoutingControl.READ,
    ).records[0]
    rows = driver.execute_query(
        "CALL apoc.meta.data() YIELD label, other, elementType, type, property "
        "WHERE elementType = 'node' AND type = 'RELATIONSHIP' "
        "RETURN label, property AS rel_type, other AS targets "
        "ORDER BY label, rel_type",
        routing_=RoutingControl.READ,
    ).records

    print(f"\n[2. Neo4j 적재 완료] 노드 {counts['nodes']}개, 관계 {counts['rels']}개")
    print("\n[3. APOC 메타 스키마]")
    for row in rows:
        targets = "|".join(row["targets"])
        print(f"  (:{row['label']})-[:{row['rel_type']}]->(:{targets})")


def main() -> None:
    ontology = load_yaml(ONTOLOGY_PATH)
    seed_data = load_yaml(SEED_PATH)

    classes = ontology["classes"]
    relations = ontology["relations"]
    validate_schema(classes, relations)

    nodes, node_labels = collect_nodes(classes, ontology, seed_data)
    edges = ontology.get("edges", []) + seed_data.get("edges", [])

    demo_schema_guard(relations, node_labels)

    with make_driver() as driver:
        setup_constraints(driver, classes)
        load_graph(driver, nodes, edges, relations, node_labels)
        inspect_apoc_schema(driver)


if __name__ == "__main__":
    main()
