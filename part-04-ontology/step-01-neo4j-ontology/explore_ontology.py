from collections import defaultdict
import os

from dotenv import find_dotenv, load_dotenv
from neo4j import Driver, GraphDatabase, Result, RoutingControl, Transaction

# 환경설정 로드
load_dotenv(find_dotenv())

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "ai_password")

# 카테고리 상속과 기획전 우대를 합쳐 최종 적용 규칙을 추론하는 공통 쿼리
EFFECTIVE_RULES_CYPHER = """
MATCH (p:Product)
WHERE $product_id IS NULL OR p.id = $product_id
OPTIONAL MATCH (p)-[:IN_CATEGORY]->(:Category)-[:SUBCLASS_OF*0..]->(cat:Category)
               <-[:APPLIES_TO]-(r:PolicyRule)
WHERE $kind IS NULL OR r.kind = $kind
WITH p,
     collect(DISTINCT CASE WHEN r IS NOT NULL
         THEN {rule: r, origin: '카테고리: ' + cat.name} END) AS cat_entries
OPTIONAL MATCH (promo:Promotion)-[:GRANTS]->(pr:PolicyRule)-[:TARGETS]->(p)
WHERE $include_promo AND ($kind IS NULL OR pr.kind = $kind)
WITH p, cat_entries,
     collect(DISTINCT CASE WHEN pr IS NOT NULL
         THEN {rule: pr, origin: '기획전: ' + promo.name} END) AS promo_entries
WITH p, cat_entries + promo_entries AS entries
WITH p, entries, [e IN entries | e.rule] AS candidates
UNWIND entries AS entry
WITH p, entry.rule AS rule, entry.origin AS origin, candidates
WHERE NOT EXISTS {
    MATCH (other:PolicyRule)-[:OVERRIDES*1..]->(rule)
    WHERE other IN candidates
}
OPTIONAL MATCH (rule)-[:OVERRIDES*1..]->(base:PolicyRule)
WHERE base IN candidates
OPTIONAL MATCH (rule)-[:ROUTES_TO]->(team:SupportTeam)
RETURN p.id AS product_id,
       rule.kind AS kind,
       rule.name AS name,
       rule.summary AS summary,
       rule.cutoff_hour AS cutoff_hour,
       origin,
       collect(DISTINCT base.name) AS overridden,
       team.name AS team,
       team.required_info AS required_info
ORDER BY product_id, kind, name
"""


# Neo4j 드라이버 생성
def make_driver() -> Driver:
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
    driver.verify_connectivity()
    return driver


# 단일 상품 또는 전체 상품의 최종 적용 규칙 조회
def resolve_rules(
    runner: Driver | Transaction,
    product_id: str | None = None,
    kind: str | None = None,
    include_promo: bool = False,
) -> list[dict]:
    params = {
        "product_id": product_id,
        "kind": kind,
        "include_promo": include_promo,
    }
    if isinstance(runner, Driver):
        return runner.execute_query(
            EFFECTIVE_RULES_CYPHER,
            params,
            routing_=RoutingControl.READ,
            result_transformer_=Result.data,
        )
    return runner.run(EFFECTIVE_RULES_CYPHER, params).data()


# 추론 출처와 덮어쓴 규칙을 한 줄로 정리
def format_rule(rule: dict) -> str:
    note = rule["origin"]
    if rule["overridden"]:
        note += f" | 덮어씀: {', '.join(rule['overridden'])}"
    return f"    - [{note}] {rule['name']}: {rule['summary']}"


# 순수 카테고리 계층을 타고 상속되는 기본 규칙 추론
def demo_category_inheritance(driver: Driver) -> None:
    print("[1. 카테고리 계층 상속 추론 (기획전 제외 기본 정책)]")
    paths = driver.execute_query(
        "MATCH path = (p:Product)-[:IN_CATEGORY]->(:Category)-[:SUBCLASS_OF*0..]->(root:Category) "
        "WHERE NOT EXISTS { (root)-[:SUBCLASS_OF]->(:Category) } "
        "RETURN p.id AS id, p.name AS name, [n IN nodes(path)[1..] | n.name] AS chain "
        "ORDER BY p.id",
        routing_=RoutingControl.READ,
    ).records

    for item in paths:
        print(f"\n  {item['id']} ({item['name']})")
        print(f"  분류 계층: {' -> '.join(item['chain'])}")
        for rule in resolve_rules(driver, item["id"], include_promo=False):
            print(format_rule(rule))


# 정책을 직접 연결하지 않은 신상품의 규칙 자동 추론
def demo_new_product_inference(driver: Driver) -> None:
    print("\n[2. 정책 연결 없는 신상품 자동 추론]")
    with driver.session() as session:
        tx = session.begin_transaction()
        try:
            tx.run(
                "MATCH (parent:Category {id: 'cat_electronics'}), (seller:Seller {id: 'seller_hanbit'}) "
                "CREATE (sub:Category {id: 'cat_webcam', name: '웹캠'})-[:SUBCLASS_OF]->(parent) "
                "CREATE (p:Product {id: 'HT-WC4', name: '한빛 4K 웹캠', price: 89000}) "
                "CREATE (p)-[:IN_CATEGORY]->(sub) "
                "CREATE (p)-[:SOLD_BY]->(seller)"
            )
            profile = tx.run(
                "MATCH path = (p:Product {id: 'HT-WC4'})-[:IN_CATEGORY]->(:Category)"
                "      -[:SUBCLASS_OF*0..]->(root:Category) "
                "WHERE NOT EXISTS { (root)-[:SUBCLASS_OF]->(:Category) } "
                "MATCH (p)-[:SOLD_BY]->(s:Seller)-[:SHIPS_FROM]->(w:LogisticsCenter) "
                "RETURN [n IN nodes(path)[1..] | n.name] AS chain, "
                "       s.name AS seller, w.name AS warehouse, s.warranty_days AS warranty_days"
            ).single()
            rules = resolve_rules(tx, "HT-WC4", include_promo=False)
        finally:
            tx.rollback()

    remaining = driver.execute_query(
        "MATCH (p:Product) RETURN count(p) AS cnt",
        routing_=RoutingControl.READ,
    ).records[0]["cnt"]

    print(
        f"  임시 등록: HT-WC4 (한빛 4K 웹캠) "
        f"| 입점사: {profile['seller']} | 출고지: {profile['warehouse']} | 보증: {profile['warranty_days']}일"
    )
    print(f"  상속 계층: {' -> '.join(profile['chain'])}")
    for rule in rules:
        print(format_rule(rule))
    print(f"  트랜잭션 롤백 완료 (현재 DB 상품 수: {remaining}건)")


# 기획전 우대 적용 전후의 반품 규칙 덮어쓰기 대비
def demo_promo_override(driver: Driver) -> None:
    print("\n[3. 겨울 홈카페 기획전 반품 규칙 덮어쓰기 (적용 전 -> 후)]")
    products = driver.execute_query(
        "MATCH (:Promotion {id: 'promo_winter_homecafe'})-[:INCLUDES]->(p:Product) "
        "RETURN p.id AS id, p.name AS name ORDER BY p.id",
        routing_=RoutingControl.READ,
    ).records

    for item in products:
        before = resolve_rules(driver, item["id"], kind="return", include_promo=False)[0]
        after = resolve_rules(driver, item["id"], kind="return", include_promo=True)[0]
        if before["name"] != after["name"]:
            status = "기획전 우대로 덮어씀"
        elif after["overridden"]:
            status = "카테고리 예외 유지"
        else:
            status = "기본 정책 유지"
        print(f"  {item['id']} ({item['name']})")
        print(f"    기본 상속: {before['name']}")
        print(f"    기획전 후: {after['name']} ({status})")


# 연관 상품의 물류센터와 출고 마감 시간 다단계 추적
def demo_related_logistics(driver: Driver) -> None:
    print("\n[4. 연관 상품 다단계 물류 추적]")
    rows = driver.execute_query(
        "MATCH (:Product {id: $product_id})-[rel:PAIRS_WITH]-(partner:Product) "
        "MATCH (partner)-[:SOLD_BY]->(s:Seller)-[:SHIPS_FROM]->(w:LogisticsCenter) "
        "RETURN partner.id AS id, partner.name AS name, rel.note AS note, "
        "       s.name AS seller, w.name AS warehouse",
        {"product_id": "MK-200"},
        routing_=RoutingControl.READ,
    ).records

    for row in rows:
        shipping = resolve_rules(driver, row["id"], kind="shipping")[0]
        print(
            f"  MK-200 연관 -> {row['id']} ({row['name']}, {row['note']}) "
            f"-> {row['seller']} -> {row['warehouse']} "
            f"({shipping['name']}, 마감 {shipping['cutoff_hour']}시)"
        )


# 최종 적용 규칙을 따른 전담 상담팀 이관 조회
def demo_support_routing(driver: Driver) -> None:
    print("\n[5. 전담 상담팀 이관 경로]")
    sellers = {
        row["id"]: row
        for row in driver.execute_query(
            "MATCH (p:Product)-[:SOLD_BY]->(s:Seller) "
            "RETURN p.id AS id, s.name AS seller, "
            "       s.b2b_min_qty AS min_qty, s.warranty_days AS warranty_days",
            routing_=RoutingControl.READ,
            result_transformer_=Result.data,
        )
    }

    defect = resolve_rules(driver, "HT-QB3", kind="defect", include_promo=True)[0]
    info = sellers["HT-QB3"]
    warranty = f", {info['seller']} 보증 {info['warranty_days']}일" if info["warranty_days"] else ""
    print(f"  불량 문의 HT-QB3 -> {defect['team']} (필수: {defect['required_info']}{warranty})")

    for rule in resolve_rules(driver, kind="b2b", include_promo=True):
        info = sellers[rule["product_id"]]
        print(
            f"  단체 주문 {rule['product_id']} ({info['seller']} {info['min_qty']}개 이상) "
            f"-> {rule['team']} (필수: {rule['required_info']})"
        )


# 물류센터별, 최종 반품 정책별 상품 집계
def demo_aggregations(driver: Driver) -> None:
    print("\n[6. 물류센터별, 최종 반품 정책별 상품 집계]")
    warehouse_rows = driver.execute_query(
        "MATCH (p:Product)-[:SOLD_BY]->(:Seller)-[:SHIPS_FROM]->(w:LogisticsCenter) "
        "RETURN w.name AS warehouse, count(p) AS count, collect(p.id) AS products "
        "ORDER BY count DESC, warehouse",
        routing_=RoutingControl.READ,
    ).records
    print("  물류센터별 출고 상품:")
    for row in warehouse_rows:
        print(f"    - {row['warehouse']}: {row['count']}건 ({', '.join(sorted(row['products']))})")

    grouped: dict[str, list[str]] = defaultdict(list)
    for rule in resolve_rules(driver, kind="return", include_promo=True):
        grouped[rule["name"]].append(rule["product_id"])

    print("  기획전 반영 최종 반품 정책별 상품:")
    for policy, products in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])):
        print(f"    - {policy}: {len(products)}건 ({', '.join(sorted(products))})")


def main() -> None:
    with make_driver() as driver:
        demo_category_inheritance(driver)
        demo_new_product_inference(driver)
        demo_promo_override(driver)
        demo_related_logistics(driver)
        demo_support_routing(driver)
        demo_aggregations(driver)


if __name__ == "__main__":
    main()
