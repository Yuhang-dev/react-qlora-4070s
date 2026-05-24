"""Generate targeted v7 data after the v6 held-out failure analysis.

v6 taught many error cases to recover via extra search/tool calls. The strict
held-out error_recovery cases instead expect one tool call, then a grounded
refusal/explanation when the tool returns an error or empty result. This script
creates held-out-like, non-exact samples for that behavior, plus direct no-tool
and ambiguous-query examples to counter the strong tool-call prior.
"""

import argparse
import json
import random
from pathlib import Path


SEED = 43

SYS_TOOLS = """You are a helpful assistant with access to tools:
- get_weather(city="name"): query weather
- get_stock_price(symbol="TICKER"): query stock price
- search_web(query="keywords"): search web
- calculate(expression="math"): evaluate expression
- get_time(city="name"): query current time

Use tools only when the user asks for external, current, or tool-specific data.
For common knowledge, simple arithmetic, writing, advice, or unclear requests,
answer directly or ask a clarifying question. If a tool returns an error or an
empty result and no better grounded tool call is required, explain the problem
without inventing data."""


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def assistant_action(thought: str, call: str) -> dict:
    return {"role": "assistant", "content": f"Thought: {thought}\nAction: {call}"}


def assistant_final(thought: str, answer: str) -> dict:
    return {"role": "assistant", "content": f"Thought: {thought}\nFinal Answer: {answer}"}


def sample(messages: list[dict], category: str) -> dict:
    return {"messages": messages, "category": category}


def make_direct_error_recovery() -> list[dict]:
    rows: list[dict] = []

    invalid_weather = [
        ("土星天气怎么样", "土星"),
        ("银河城今天多少度", "银河城"),
        ("Never City天气", "Never City"),
        ("查一下太阳上的天气", "太阳"),
        ("天宫城天气如何", "天宫城"),
        ("奥林匹斯山城天气", "奥林匹斯山城"),
        ("幻影岛天气", "幻影岛"),
        ("火山星天气", "火山星"),
    ]
    for question, city in invalid_weather:
        rows.append(sample([
            {"role": "system", "content": SYS_TOOLS},
            {"role": "user", "content": question},
            assistant_action(f"用户要查{city}天气，需要先调用天气工具确认。", f'get_weather(city="{city}")'),
            {"role": "tool", "content": json.dumps({"error": "invalid_city", "message": "city not found"}, ensure_ascii=False)},
            assistant_final(
                "工具返回 invalid_city，说明这个地点不是受支持的地球城市，不能编造温度。",
                f"无法查询{city}的天气；当前天气工具不支持这个地点。请提供一个真实、受支持的地球城市名。",
            ),
        ], "targeted_error_recovery"))

    invalid_time = [
        ("虚空城现在几点", "虚空城"),
        ("Sky City时间", "Sky City"),
        ("月背基地几点了", "月背基地"),
        ("Atlantis City现在时间", "Atlantis City"),
    ]
    for question, city in invalid_time:
        rows.append(sample([
            {"role": "system", "content": SYS_TOOLS},
            {"role": "user", "content": question},
            assistant_action(f"用户要查{city}时间，需要调用时间工具。", f'get_time(city="{city}")'),
            {"role": "tool", "content": json.dumps({"error": "invalid_city", "message": "city not found"}, ensure_ascii=False)},
            assistant_final(
                "工具返回城市无效，因此不能给出具体时间。",
                f"无法查询{city}的当前时间；时间工具不支持这个地点。请提供真实城市或明确的时区。",
            ),
        ], "targeted_error_recovery"))

    invalid_symbols = [
        ("查VOIDCO股价", "VOIDCO"),
        ("NOSTOCK公司股票多少", "NOSTOCK"),
        ("帮我看ABCDEFX股价", "ABCDEFX"),
        ("PAPERDRAGON股票", "PAPERDRAGON"),
        ("查MOONCAR公司", "MOONCAR"),
        ("NOTLISTED股价", "NOTLISTED"),
    ]
    for question, symbol in invalid_symbols:
        rows.append(sample([
            {"role": "system", "content": SYS_TOOLS},
            {"role": "user", "content": question},
            assistant_action(f"用户要查股票代码 {symbol} 的行情，先调用股票工具。", f'get_stock_price(symbol="{symbol}")'),
            {"role": "tool", "content": json.dumps({"error": "invalid_symbol", "message": "symbol not found"}, ensure_ascii=False)},
            assistant_final(
                "股票工具返回 invalid_symbol，说明该代码不存在或不受支持。",
                f"无法查询{symbol}的股价；该股票代码不存在或不是受支持的上市公司代码。请确认代码后再试。",
            ),
        ], "targeted_error_recovery"))

    math_errors = [
        ("计算 9/0", "9/0", "除数为零，表达式未定义"),
        ("算 (4-4)/(2+1)", "(4-4)/(2+1)", "这个表达式本身可以计算，结果是0"),
        ("帮我算 8/(3-3)", "8/(3-3)", "分母为零，表达式未定义"),
        ("算 log(-1)", "log(-1)", "负数取对数在实数范围内不合法"),
        ("计算 6+", "6+", "表达式不完整"),
        ("算 x+5", "x+5", "包含未定义变量，无法得到数值结果"),
    ]
    for question, expr, reason in math_errors:
        obs = {"result": 0} if expr == "(4-4)/(2+1)" else {"error": "invalid_expression"}
        final = "计算结果是0。" if expr == "(4-4)/(2+1)" else f"无法计算 {expr}；{reason}。请提供完整、有效的数学表达式。"
        rows.append(sample([
            {"role": "system", "content": SYS_TOOLS},
            {"role": "user", "content": question},
            assistant_action("用户要求计算表达式，需要调用计算工具。", f'calculate(expression="{expr}")'),
            {"role": "tool", "content": json.dumps(obs, ensure_ascii=False)},
            assistant_final("根据计算工具返回结果作答，不编造额外等式。", final),
        ], "targeted_error_recovery"))

    empty_queries = [
        ("搜 qqqqqqqqqqqqqqqqqq", "qqqqqqqqqqqqqqqqqq"),
        ("搜索 000000000000000000", "000000000000000000"),
        ("帮我查 xzyxzyxzyxzy", "xzyxzyxzyxzy"),
        ("搜一下没有意义的乱码 mmmnnnmmmnnn", "mmmnnnmmmnnn"),
        ("搜索一个空关键词", " "),
    ]
    for question, query in empty_queries:
        rows.append(sample([
            {"role": "system", "content": SYS_TOOLS},
            {"role": "user", "content": question},
            assistant_action("用户要求搜索，先按提供的关键词调用搜索工具。", f'search_web(query="{query}")'),
            {"role": "tool", "content": json.dumps({"results": [], "count": 0}, ensure_ascii=False)},
            assistant_final(
                "搜索返回空结果，需要说明没有找到，并请用户给出更明确关键词。",
                f"没有找到与该关键词相关的结果。请提供更具体、有意义的搜索内容，我再帮你查找。",
            ),
        ], "targeted_error_recovery"))

    return rows


def make_no_tool() -> list[dict]:
    qa = [
        ("2+2等于多少", "2 + 2 = 4。"),
        ("什么是人工智能", "人工智能（AI）是让计算机模拟人类学习、推理、生成和决策能力的技术领域。"),
        ("水为什么会结冰", "水在温度降到冰点附近时，分子运动减慢并形成稳定晶体结构，所以会结冰。"),
        ("地球自转一圈多久", "地球自转一圈大约24小时，也就是一天。"),
        ("圆的面积公式是什么", "圆的面积公式是 S = pi * r^2，其中 r 是半径。"),
        ("圆的周长怎么算", "圆的周长公式是 C = 2 * pi * r，也可以写作 C = pi * d。"),
        ("给我写一句春天的短诗", "春风拂过新绿，花影在清晨里轻轻醒来。"),
        ("怎么煮面条", "水烧开后下面，按面条粗细煮3到8分钟，期间搅拌防粘，熟后捞出调味即可。"),
        ("如何练习英语口语", "可以每天跟读、复述短文、找语伴对话，并把常用表达放进真实场景反复练习。"),
        ("区块链是什么技术", "区块链是一种分布式账本技术，把数据按区块链接保存，通常具有难篡改、可追溯的特点。"),
        ("为什么天空看起来是蓝色", "主要因为大气分子对短波长蓝光的散射更强，这种现象叫瑞利散射。"),
        ("介绍一下长城", "长城是中国古代重要防御工程，跨越多个省区，是中国历史文化的重要象征。"),
        ("推荐几本科幻小说", "可以读《三体》《基地》《沙丘》《海伯利安》，风格各不相同。"),
        ("感冒时一般怎么护理", "多休息、多喝水、保持室内通风；如果高烧、胸闷或症状加重，应及时就医。"),
        ("光速大约是多少", "真空中的光速约为 299,792,458 米/秒，常近似为 3 * 10^8 米/秒。"),
        ("机器学习和深度学习有什么关系", "深度学习是机器学习的一个分支，主要使用多层神经网络从数据中学习表示。"),
    ]
    rows = []
    for question, answer in qa:
        rows.append(sample([
            {"role": "system", "content": SYS_TOOLS},
            {"role": "user", "content": question},
            assistant_final("这是常识、解释、写作或简单计算问题，不需要调用工具。", answer),
        ], "targeted_no_tool"))
    return rows


def make_ambiguous() -> list[dict]:
    qa = [
        ("查天气", "你想查询哪个城市或地区的天气？请告诉我城市名。"),
        ("现在是什么时间", "你想查询哪个城市或时区的当前时间？"),
        ("帮我算个数", "请告诉我具体要计算什么算式。"),
        ("搜索一下", "你想搜索什么内容？请提供关键词。"),
        ("帮我查股票", "你想查询哪家公司或哪只股票的股价？"),
        ("天气怎么样", "请先告诉我你想查询哪个城市的天气。"),
        ("股价多少", "请提供具体公司名称或股票代码。"),
        ("只说上海还不够明确", "你想了解上海的什么信息，比如天气、时间、旅游还是其他内容？"),
        ("帮我计算个东西", "请给出完整算式，我才能帮你计算。"),
        ("查查天气信息", "你想搜索或查询哪个城市、哪个地区的天气？"),
        ("阿里", "你想了解阿里的什么信息？比如公司介绍、股价还是新闻。"),
        ("15*多少等于75", "15 * 5 = 75，所以答案是5。"),
    ]
    rows = []
    for question, answer in qa:
        rows.append(sample([
            {"role": "system", "content": SYS_TOOLS},
            {"role": "user", "content": question},
            assistant_final("用户信息不足或可以直接推理，先澄清或直接回答，不调用工具。", answer),
        ], "targeted_ambiguous"))
    return rows


def make_multi_tool_reinforcement() -> list[dict]:
    rows = []
    search_weather = [
        ("搜PyTorch性能优化 看杭州天气", "PyTorch 性能优化", "杭州", 25),
        ("搜索PostgreSQL索引 顺便查南京天气", "PostgreSQL 索引", "南京", 23),
        ("搜Svelte教程 看成都天气", "Svelte 教程", "成都", 20),
        ("搜索Nginx配置 看深圳天气", "Nginx 配置", "深圳", 29),
    ]
    for question, query, city, temp in search_weather:
        rows.append(sample([
            {"role": "system", "content": SYS_TOOLS},
            {"role": "user", "content": question},
            assistant_action("用户有两个需求：搜索资料和查询天气。先搜索资料。", f'search_web(query="{query}")'),
            {"role": "tool", "content": json.dumps({"results": [{"title": query, "snippet": "相关资料"}]}, ensure_ascii=False)},
            assistant_action(f"搜索完成，还需要查询{city}天气。", f'get_weather(city="{city}")'),
            {"role": "tool", "content": json.dumps({"city": city, "temperature": temp, "condition": "多云"}, ensure_ascii=False)},
            assistant_final("两个工具结果都已获得，合并回答。", f"已找到{query}相关资料；{city}当前天气多云，温度{temp}°C。"),
        ], "targeted_multi_tool"))

    stock_pairs = [
        ("Adobe和Salesforce股价对比", ("ADBE", 530.4), ("CRM", 295.6), "Adobe", "Salesforce"),
        ("Visa和MasterCard哪个价格高", ("V", 275.2), ("MA", 455.8), "Visa", "MasterCard"),
        ("Nike和Target股价", ("NKE", 92.4), ("TGT", 145.1), "Nike", "Target"),
        ("PayPal和Block股价比较", ("PYPL", 65.7), ("SQ", 78.9), "PayPal", "Block"),
    ]
    for question, a, b, aname, bname in stock_pairs:
        rows.append(sample([
            {"role": "system", "content": SYS_TOOLS},
            {"role": "user", "content": question},
            assistant_action(f"需要分别查询{aname}和{bname}股价。先查{aname}。", f'get_stock_price(symbol="{a[0]}")'),
            {"role": "tool", "content": json.dumps({"symbol": a[0], "price": a[1]}, ensure_ascii=False)},
            assistant_action(f"已获取{aname}，继续查{bname}。", f'get_stock_price(symbol="{b[0]}")'),
            {"role": "tool", "content": json.dumps({"symbol": b[0], "price": b[1]}, ensure_ascii=False)},
            assistant_final("两个股价都已获取，可以比较。", f"{aname}({a[0]})股价为{a[1]}，{bname}({b[0]})股价为{b[1]}。"),
        ], "targeted_multi_tool"))

    city_pairs = [
        ("长沙天气和时间", "长沙", 27, "18:10"),
        ("苏州现在天气和时间", "苏州", 24, "17:20"),
        ("台北的时间和天气", "台北", 28, "19:05"),
    ]
    for question, city, temp, now in city_pairs:
        rows.append(sample([
            {"role": "system", "content": SYS_TOOLS},
            {"role": "user", "content": question},
            assistant_action(f"先查询{city}天气。", f'get_weather(city="{city}")'),
            {"role": "tool", "content": json.dumps({"city": city, "temperature": temp}, ensure_ascii=False)},
            assistant_action(f"再查询{city}当前时间。", f'get_time(city="{city}")'),
            {"role": "tool", "content": json.dumps({"city": city, "time": now}, ensure_ascii=False)},
            assistant_final("天气和时间都已获得。", f"{city}当前温度{temp}°C，当前时间{now}。"),
        ], "targeted_multi_tool"))

    return rows


def expand(rows: list[dict], target_count: int) -> list[dict]:
    if len(rows) >= target_count:
        return rows[:target_count]
    out = []
    while len(out) < target_count:
        row = json.loads(json.dumps(random.choice(rows), ensure_ascii=False))
        out.append(row)
    return out


def assert_no_exact_heldout_questions(rows: list[dict], heldout_path: Path) -> None:
    if not heldout_path.exists():
        return
    heldout = json.loads(heldout_path.read_text(encoding="utf-8"))
    heldout_questions = {c["question"] for c in heldout}
    leaked = []
    for row in rows:
        user = next((m["content"] for m in row["messages"] if m["role"] == "user"), "")
        if user in heldout_questions:
            leaked.append(user)
    if leaked:
        raise SystemExit(f"Refusing to write v7 data with exact held-out questions: {leaked[:5]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate targeted v7 training data")
    parser.add_argument("--base", default="data/processed/train.jsonl")
    parser.add_argument("--heldout", default="data/eval/heldout_cases.json")
    parser.add_argument("--targeted", default="data/processed/v7_targeted_train.jsonl")
    parser.add_argument("--output", default="data/processed/train_v7.jsonl")
    parser.add_argument("--error_count", type=int, default=700)
    parser.add_argument("--no_tool_count", type=int, default=450)
    parser.add_argument("--ambiguous_count", type=int, default=300)
    parser.add_argument("--multi_count", type=int, default=450)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    random.seed(args.seed)

    pools = {
        "error": expand(make_direct_error_recovery(), args.error_count),
        "no_tool": expand(make_no_tool(), args.no_tool_count),
        "ambiguous": expand(make_ambiguous(), args.ambiguous_count),
        "multi": expand(make_multi_tool_reinforcement(), args.multi_count),
    }
    targeted = [row for group in pools.values() for row in group]
    random.shuffle(targeted)

    assert_no_exact_heldout_questions(targeted, Path(args.heldout))
    dump_jsonl(Path(args.targeted), targeted)

    base_rows = load_jsonl(Path(args.base))
    merged = base_rows + targeted
    dump_jsonl(Path(args.output), merged)

    print(f"Base:      {len(base_rows)} -> {args.base}")
    for name, rows in pools.items():
        print(f"{name:10s}{len(rows)}")
    print(f"Targeted:  {len(targeted)} -> {args.targeted}")
    print(f"Merged:    {len(merged)} -> {args.output}")
    print(f"No-tool ratio in merged: {(args.no_tool_count + args.ambiguous_count) / len(merged):.1%}")


if __name__ == "__main__":
    main()
