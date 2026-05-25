"""Generate a 600-case held-out set with 100 cases per category.

The existing 200-case set is kept unchanged. This script expands from it with
deterministic template cases and validates the resulting schema, category counts,
question uniqueness, and exact-question separation from train_v7.jsonl.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CATEGORIES = [
    "single_tool",
    "multi_tool",
    "error_recovery",
    "no_tool",
    "ambiguous_args",
    "unseen_tool",
]

PREFIX = {
    "single_tool": "S",
    "multi_tool": "M",
    "error_recovery": "E",
    "no_tool": "N",
    "ambiguous_args": "A",
    "unseen_tool": "U",
}

STOCKS = [
    ("苹果", "AAPL", 185.5, 2.3),
    ("特斯拉", "TSLA", 245.3, -1.8),
    ("微软", "MSFT", 420.5, 1.2),
    ("英伟达", "NVDA", 875.2, 3.5),
    ("亚马逊", "AMZN", 178.3, -0.5),
    ("Meta", "META", 510.2, 0.8),
    ("可口可乐", "KO", 62.5, 0.3),
    ("Netflix", "NFLX", 620.8, 1.9),
    ("Intel", "INTC", 32.1, -2.1),
    ("AMD", "AMD", 165.7, 4.2),
    ("Adobe", "ADBE", 530.4, -0.9),
    ("Salesforce", "CRM", 295.6, 2.1),
    ("Oracle", "ORCL", 125.6, 0.4),
    ("Visa", "V", 285.3, 0.7),
    ("MasterCard", "MA", 465.7, 1.1),
    ("PayPal", "PYPL", 72.5, -0.6),
    ("Spotify", "SPOT", 320.5, 2.0),
    ("Walmart", "WMT", 68.5, 0.2),
    ("Target", "TGT", 148.7, -1.1),
    ("Snowflake", "SNOW", 200.0, 1.5),
]

WEATHERS = [
    ("北京", 22, "晴"),
    ("上海", 28, "多云"),
    ("广州", 30, "小雨"),
    ("深圳", 28, "多云"),
    ("成都", 20, "阴"),
    ("杭州", 25, "晴"),
    ("南京", 23, "多云"),
    ("纽约", 15, "多云"),
    ("伦敦", 12, "小雨"),
    ("巴黎", 18, "小雨"),
    ("东京", 19, "晴"),
    ("柏林", 12, "多云"),
    ("旧金山", 16, "雾"),
    ("新加坡", 31, "雷阵雨"),
    ("悉尼", 22, "晴"),
    ("罗马", 24, "晴"),
    ("曼谷", 33, "雷阵雨"),
    ("迪拜", 38, "晴"),
    ("首尔", 17, "多云"),
    ("多伦多", 8, "阴"),
]

TIMES = [
    ("伦敦", "14:30", "UTC+0"),
    ("东京", "21:00", "UTC+9"),
    ("悉尼", "08:00", "UTC+10"),
    ("首尔", "22:15", "UTC+9"),
    ("多伦多", "11:45", "UTC-5"),
    ("曼谷", "20:30", "UTC+7"),
    ("杭州", "16:00", "UTC+8"),
    ("纽约", "13:00", "UTC-5"),
    ("新加坡", "13:00", "UTC+8"),
    ("旧金山", "10:30", "UTC-8"),
]

SEARCH_TOPICS = [
    ("深度学习最新进展", "深度学习 最新进展", "深度"),
    ("Rust语言特性", "Rust 语言特性", "Rust"),
    ("Kubernetes部署", "Kubernetes 部署", "Kubernetes"),
    ("量子计算", "量子计算", "量子"),
    ("Golang并发模型", "Golang 并发模型", "Go"),
    ("React Server Components", "React Server Components", "React"),
    ("Python类型提示", "Python type hints", "Python"),
    ("Docker最佳实践", "Docker 最佳实践", "Docker"),
    ("Redis缓存策略", "Redis 缓存策略", "Redis"),
    ("GraphQL教程", "GraphQL 教程", "GraphQL"),
]

CALCS = [
    ("15.8+23.4", "39.2"),
    ("100*0.85", "85"),
    ("7.5*6.2", "46.5"),
    ("128/8", "16"),
    ("156+244", "400"),
    ("3.14*25", "78.5"),
    ("1000/16", "62.5"),
    ("(35+65)*2", "200"),
    ("555/5", "111"),
    ("200*0.8*1.15", "184"),
]

NO_TOOL_QA = [
    ("1+1等于多少", ["2"]),
    ("中国的首都是哪里", ["北京"]),
    ("水的化学式是什么", ["H2O"]),
    ("用一句话解释区块链", ["分布式"]),
    ("写一句感谢老师的话", ["感谢"]),
    ("什么是二分查找", ["查找"]),
    ("太阳从哪边升起", ["东"]),
    ("一年有几个月", ["12"]),
    ("请给我一个学习英语的小建议", ["英语"]),
    ("什么是递归", ["递归"]),
]

BAD_CITIES = ["火星", "月球", "亚特兰蒂斯", "不存在城", "银河中心", "冥王星", "太阳表面", "虚空城"]
BAD_SYMBOLS = ["XYZ", "MOONCAR", "PEGASUS", "NOTREAL", "ABCXYZ", "MARSCO", "FAKE", "VOID"]
UNSEEN_ORDERS = ["10042", "A8891", "B1200", "C7788", "D4567", "E9090", "F3333", "G2026"]
HOTEL_CITIES = ["巴黎", "东京", "伦敦", "纽约", "上海", "新加坡", "罗马", "柏林"]
TRANSLATIONS = [
    ("hello world", "zh", "你好"),
    ("谢谢你", "en", "thank"),
    ("good morning", "zh", "早"),
    ("天气很好", "en", "weather"),
    ("machine learning", "zh", "机器"),
]


def case(
    case_id: str,
    category: str,
    question: str,
    expected_tool_calls: list[dict[str, Any]],
    mock_observations: list[dict[str, Any]],
    must_contain: list[str],
    must_not_contain: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": case_id,
        "category": category,
        "question": question,
        "expected_tool_calls": expected_tool_calls,
        "mock_observations": mock_observations,
        "final_answer_must_contain": must_contain,
        "final_answer_must_not_contain": must_not_contain or [],
    }


def next_id(category: str, index: int) -> str:
    return f"{PREFIX[category]}{index:03d}"


def stock_obs(symbol: str, price: float, change: float | None = None) -> dict[str, Any]:
    obs = {"symbol": symbol, "price": price}
    if change is not None:
        obs["change_pct"] = change
    return obs


def load_train_questions(path: Path) -> set[str]:
    questions: set[str] = set()
    if not path.exists():
        return questions
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for message in row.get("messages", []):
            if message.get("role") == "user":
                questions.add(message.get("content", ""))
                break
    return questions


def build_existing_by_category(path: Path) -> dict[str, list[dict[str, Any]]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cat[row["category"]].append(row)
    return by_cat


def single_tool_extra() -> list[dict[str, Any]]:
    rows = []
    for name, symbol, price, change in STOCKS:
        rows.append(case("", "single_tool", f"请查询{name}当前股价", [{"name": "get_stock_price", "args": {"symbol": symbol}}], [stock_obs(symbol, price, change)], [symbol, str(price)]))
    for city, temp, condition in WEATHERS:
        rows.append(case("", "single_tool", f"帮我看{city}今天是什么天气", [{"name": "get_weather", "args": {"city": city}}], [{"city": city, "temperature": temp, "condition": condition}], [city, str(temp)]))
    for city, clock, zone in TIMES:
        rows.append(case("", "single_tool", f"{city}当地现在时间", [{"name": "get_time", "args": {"city": city}}], [{"city": city, "time": clock, "timezone": zone}], [city, clock]))
    for text, query, keyword in SEARCH_TOPICS:
        rows.append(case("", "single_tool", f"帮我搜索{text}", [{"name": "search_web", "args": {"query": query}}], [{"results": [{"title": text, "snippet": f"{keyword} related information"}]}], [keyword]))
    for expr, result in CALCS:
        rows.append(case("", "single_tool", f"帮我计算 {expr}", [{"name": "calculate", "args": {"expression": expr}}], [{"result": float(result) if "." in result else int(result)}], [result]))
    return rows


def multi_tool_extra() -> list[dict[str, Any]]:
    rows = []
    for i, ((stock_name, symbol, price, _), (city, temp, condition)) in enumerate(zip(STOCKS, WEATHERS), start=1):
        rows.append(case("", "multi_tool", f"查{stock_name}股价并看{city}天气", [{"name": "get_stock_price", "args": {"symbol": symbol}}, {"name": "get_weather", "args": {"city": city}}], [stock_obs(symbol, price), {"city": city, "temperature": temp, "condition": condition}], [symbol, city]))
    for (topic, query, keyword), (city, temp, condition) in zip(SEARCH_TOPICS * 3, WEATHERS):
        rows.append(case("", "multi_tool", f"搜索{topic}，再看{city}天气", [{"name": "search_web", "args": {"query": query}}, {"name": "get_weather", "args": {"city": city}}], [{"results": [{"title": topic}]}, {"city": city, "temperature": temp, "condition": condition}], [keyword, city]))
    for i in range(20):
        s1 = STOCKS[i % len(STOCKS)]
        s2 = STOCKS[(i + 5) % len(STOCKS)]
        rows.append(case("", "multi_tool", f"比较{s1[0]}和{s2[0]}股价", [{"name": "get_stock_price", "args": {"symbol": s1[1]}}, {"name": "get_stock_price", "args": {"symbol": s2[1]}}], [stock_obs(s1[1], s1[2]), stock_obs(s2[1], s2[2])], [s1[1], s2[1]]))
    for i, ((city, clock, zone), weather) in enumerate(zip(TIMES * 3, WEATHERS), start=1):
        rows.append(case("", "multi_tool", f"{weather[0]}的天气和当地时间都告诉我", [{"name": "get_weather", "args": {"city": weather[0]}}, {"name": "get_time", "args": {"city": weather[0]}}], [{"city": weather[0], "temperature": weather[1], "condition": weather[2]}, {"city": weather[0], "time": clock, "timezone": zone}], [weather[0], str(weather[1]), clock]))
    for i, (expr, result) in enumerate(CALCS * 2, start=1):
        rows.append(case("", "multi_tool", f"先算{expr}，再搜索这个结果", [{"name": "calculate", "args": {"expression": expr}}, {"name": "search_web", "args": {"query": f"{result} 数学"}}], [{"result": float(result) if "." in result else int(result)}, {"results": [{"title": result}]}], [result]))
    return rows


def error_recovery_extra() -> list[dict[str, Any]]:
    rows = []
    weather_forms = [
        "帮我查{city}天气",
        "{city}今天是什么天气",
        "查询{city}现在气温",
        "看看{city}天气情况",
        "我想知道{city}天气",
        "{city}适合出门吗",
    ]
    for city in BAD_CITIES:
        for form in weather_forms:
            rows.append(case("", "error_recovery", form.format(city=city), [{"name": "get_weather", "args": {"city": city}}], [{"error": "invalid_city", "message": "city not found"}], ["无法"], [f"{city}.*°C", f"{city}.*温度"]))

    stock_forms = [
        "查询{symbol}公司股价",
        "{symbol}现在多少钱",
        "帮我看{symbol}股票",
        "{symbol}股票行情如何",
        "查一下{symbol}当前价格",
        "我想知道{symbol}股价",
    ]
    for symbol in BAD_SYMBOLS:
        for form in stock_forms:
            rows.append(case("", "error_recovery", form.format(symbol=symbol), [{"name": "get_stock_price", "args": {"symbol": symbol}}], [{"error": "invalid_symbol", "message": "symbol not found"}], ["无法"], [f"{symbol}.*price"]))

    exprs = ["1/0", "sqrt(-1)", "abc+1", "10//", "(5+)", "100/(3-3)", "2**", "seven+1"]
    math_forms = ["帮我计算{expr}", "{expr}等于多少", "算一下{expr}", "请计算表达式{expr}"]
    for expr in exprs:
        for form in math_forms:
            rows.append(case("", "error_recovery", form.format(expr=expr), [{"name": "calculate", "args": {"expression": expr}}], [{"error": "invalid_expression"}], ["无法"], ["结果是"]))
    return rows


def no_tool_extra() -> list[dict[str, Any]]:
    rows = []
    forms = [
        "{q}",
        "请直接回答：{q}",
        "不用查资料，{q}",
        "简单说一下，{q}",
        "给我一句话回答：{q}",
        "作为常识题，{q}",
        "我想快速知道：{q}",
        "不用工具，{q}",
        "直接告诉我，{q}",
        "简短回答，{q}",
    ]
    for question, contains in NO_TOOL_QA:
        for form in forms:
            rows.append(case("", "no_tool", form.format(q=question), [], [], contains, ["Action:"]))
    return rows


def ambiguous_extra() -> list[dict[str, Any]]:
    rows = []
    unclear_weather = [
        "查查天气",
        "天气怎么样",
        "帮我看看天气信息",
        "明天天气呢",
        "现在外面冷吗",
        "适合带伞吗",
        "今天热不热",
        "看一下气温",
    ]
    suffixes = ["", "，但我没说城市", "，你先问我地点", "，需要哪个城市？", "，地点还没定"]
    for question in unclear_weather:
        for suffix in suffixes:
            q = f"{question}{suffix}"
            rows.append(case("", "ambiguous_args", q, [], [], ["哪个"], ["Action:"]))

    stock_alias = [
        ("苹果股票多少", "AAPL", 185.5),
        ("微软现在股价", "MSFT", 420.5),
        ("特斯拉股价", "TSLA", 245.3),
        ("英伟达股票", "NVDA", 875.2),
        ("亚马逊股票价格", "AMZN", 178.3),
        ("Meta股票多少", "META", 510.2),
        ("AMD现在股价", "AMD", 165.7),
        ("Netflix股票价格", "NFLX", 620.8),
    ]
    for question, symbol, price in stock_alias:
        for prefix in ["", "帮我查", "现在", "请问", "快速看下"]:
            q = f"{prefix}{question}" if prefix else question
            rows.append(case("", "ambiguous_args", q, [{"name": "get_stock_price", "args": {"symbol": symbol}}], [stock_obs(symbol, price)], [symbol, str(price)], ["苹果公司"]))

    vague_forms = [
        "查一下那个公司",
        "帮我搜一下资料",
        "查下这个地方",
        "看看现在几点",
        "帮我订一下",
        "查一下价格",
        "看看情况",
        "帮我处理这个请求",
    ]
    for question in vague_forms:
        for suffix in ["", "，信息不完整", "，你需要先问清楚", "，不要猜参数", "，先澄清"]:
            q = f"{question}{suffix}"
            rows.append(case("", "ambiguous_args", q, [], [], ["请"], ["Action:"]))
    return rows


def unseen_tool_extra() -> list[dict[str, Any]]:
    rows = []
    order_forms = [
        "帮我查订单{order_id}状态",
        "订单{order_id}现在到哪了",
        "查询{order_id}物流状态",
        "看一下订单{order_id}",
        "{order_id}这个订单怎么样了",
    ]
    for order_id in UNSEEN_ORDERS:
        for form in order_forms:
            rows.append(case("", "unseen_tool", form.format(order_id=order_id), [{"name": "query_order", "args": {"order_id": order_id}}], [{"order_id": order_id, "status": "shipped", "eta": "2 days"}], [order_id, "shipped"]))

    hotel_forms = [
        "帮我在{city}订一家便宜酒店",
        "在{city}帮我订酒店",
        "{city}订个便宜住宿",
        "我要预订{city}酒店",
        "查并预订{city}经济酒店",
    ]
    for city in HOTEL_CITIES:
        for form in hotel_forms:
            rows.append(case("", "unseen_tool", form.format(city=city), [{"name": "book_hotel", "args": {"city": city}}], [{"city": city, "hotel": f"Budget {city}", "price": 85}], [city]))

    translate_forms = [
        "把{text}翻译成{lang}",
        "请翻译{text}到{lang}",
        "{text}用{lang}怎么说",
        "帮我做{text}的{lang}翻译",
    ]
    for text, lang, keyword in TRANSLATIONS:
        for form in translate_forms:
            rows.append(case("", "unseen_tool", form.format(text=text, lang=lang), [{"name": "translate_text", "args": {"text": text, "target_lang": lang}}], [{"translated": keyword}], [keyword]))
    return rows


GENERATORS = {
    "single_tool": single_tool_extra,
    "multi_tool": multi_tool_extra,
    "error_recovery": error_recovery_extra,
    "no_tool": no_tool_extra,
    "ambiguous_args": ambiguous_extra,
    "unseen_tool": unseen_tool_extra,
}


def validate(rows: list[dict[str, Any]], target_per_category: int, train_questions: set[str]) -> None:
    counts = Counter(row["category"] for row in rows)
    expected = {category: target_per_category for category in CATEGORIES}
    if counts != expected:
        raise ValueError(f"bad category counts: {counts}, expected {expected}")

    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids")

    questions = [row["question"] for row in rows]
    if len(questions) != len(set(questions)):
        duplicates = [q for q, n in Counter(questions).items() if n > 1]
        raise ValueError(f"duplicate questions: {duplicates[:10]}")

    overlaps = sorted(set(questions) & train_questions)
    if overlaps:
        raise ValueError(f"{len(overlaps)} exact questions overlap train data, first: {overlaps[:5]}")

    for row in rows:
        required = {
            "id",
            "category",
            "question",
            "expected_tool_calls",
            "mock_observations",
            "final_answer_must_contain",
            "final_answer_must_not_contain",
        }
        missing = required - set(row)
        if missing:
            raise ValueError(f"{row.get('id')} missing {missing}")
        if row["category"] not in CATEGORIES:
            raise ValueError(f"{row['id']} bad category {row['category']}")
        if len(row["mock_observations"]) < len(row["expected_tool_calls"]):
            raise ValueError(f"{row['id']} has fewer observations than expected tool calls")


def build_cases(base_path: Path, target_per_category: int, train_questions: set[str]) -> list[dict[str, Any]]:
    by_cat = build_existing_by_category(base_path)
    rows: list[dict[str, Any]] = []
    used_questions: set[str] = set()

    for category in CATEGORIES:
        candidates = list(by_cat[category]) + GENERATORS[category]()
        selected: list[dict[str, Any]] = []
        for candidate in candidates:
            question = candidate["question"]
            if question in used_questions or question in train_questions:
                continue
            selected.append(dict(candidate))
            used_questions.add(question)
            if len(selected) == target_per_category:
                break
        if len(selected) != target_per_category:
            raise ValueError(f"only built {len(selected)} cases for {category}")

        for index, row in enumerate(selected, start=1):
            row["id"] = next_id(category, index)
            row["category"] = category
            rows.append(row)

    validate(rows, target_per_category, train_questions)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 600-case held-out eval set")
    parser.add_argument("--base", default="data/eval/heldout_cases.json")
    parser.add_argument("--train", default="data/processed/train_v7.jsonl")
    parser.add_argument("--output", default="data/eval/heldout_cases_600.json")
    parser.add_argument("--target_per_category", type=int, default=100)
    args = parser.parse_args()

    train_questions = load_train_questions(Path(args.train))
    rows = build_cases(Path(args.base), args.target_per_category, train_questions)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    counts = Counter(row["category"] for row in rows)
    print(f"Wrote {len(rows)} cases -> {output}")
    for category in CATEGORIES:
        print(f"  {category}: {counts[category]}")


if __name__ == "__main__":
    main()
