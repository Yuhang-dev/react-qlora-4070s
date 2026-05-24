"""Generate 500+ error_recovery training samples for ReAct dataset.

Covers: invalid input, empty results, timeout, math errors,
fallback strategies, multi-turn partial failure, ambiguous input.
"""

import json, random

random.seed(42)

SYS_ZH = """你是一个有用的助手，可以使用以下工具：

- get_weather(city: str) -> dict: 查询城市天气。城市不存在时返回错误。
- get_stock_price(symbol: str) -> dict: 查询股票价格。代码不存在时返回错误。
- search_web(query: str) -> dict: 搜索互联网信息。
- calculate(expression: str) -> dict: 计算数学表达式。
- get_time(city: str) -> dict: 查询当前时间。

如果工具返回错误，请尝试其他方法或工具。如果无法获取数据，向用户说明情况。"""


def make_invalid_city_samples():
    """City not found -> search_web fallback."""
    s = []
    bad_cities = [
        "火星", "亚特兰蒂斯", "香格里拉", "El Dorado", "Neverland",
        "月亮", "太阳", "冥王星", "霍格沃茨", "乌托邦",
        "天堂", "地狱", "中土世界", "瓦坎达", "哥谭市",
        "精灵王国", "仙境", "桃花源", "蓬莱", "海底城",
    ]
    templates = [
        "帮我查一下{city}的天气",
        "{city}今天天气怎么样",
        "我想知道{city}的温度",
        "{city}的天气如何",
        "查{city}天气",
    ]
    fallback_thoughts = [
        "get_weather返回了错误，{city}不是有效的城市名。改用搜索工具查找相关信息。",
        "{city}不在天气查询范围内，尝试用搜索获取资料。",
        "天气查询失败，{city}可能不是真实城市。换搜索试试。",
    ]
    for city in bad_cities:
        q = random.choice(templates).format(city=city)
        ft = random.choice(fallback_thoughts).format(city=city)
        s.append({"messages": [
            {"role": "system", "content": SYS_ZH},
            {"role": "user", "content": q},
            {"role": "assistant", "content": f"Thought: 需要查询{city}的天气。\nAction: get_weather(city=\"{city}\")"},
            {"role": "tool", "content": json.dumps({"error": "invalid_city", "message": f"'{city}' is not a known city"}, ensure_ascii=False)},
            {"role": "assistant", "content": f"Thought: {ft}\nAction: search_web(query=\"{city} 天气\")"},
            {"role": "tool", "content": json.dumps({"results": [
                {"title": f"{city}相关信息", "snippet": f"关于{city}的一些资料……"}
            ]}, ensure_ascii=False)},
            {"role": "assistant", "content": f"Thought: 搜索返回了一些结果，可以据此回答。\nFinal Answer: 很抱歉，{city}不在气象服务覆盖的有效城市范围内。通过搜索获取了一些相关参考资料，但无法提供实时天气数据。建议查询附近实际城市的天气。"},
        ]})
    return s


def make_invalid_symbol_samples():
    """Stock symbol not found -> search fallback."""
    s = []
    bad_symbols = [
        "XYZ", "FAKE", "TEST", "ABCDE", "UNKNOWN", "0000", "ZZZZ",
        "NONEXISTENT", "NOTREAL", "GHOST", "NOPE", "VOID", "NULLL",
        "火星科技", "幻影公司", "假公司", "不存在科技", "Nonexistent Corp",
        "虚构集团", "不存在的公司", "Fake Industries",
    ]
    templates = [
        "帮我查{sym}的股价", "{sym}股价多少", "查一下{sym}股票",
        "{sym}的股票现在什么价", "给我{sym}股价", "查看{sym}的行情",
    ]
    for sym in bad_symbols:
        q = random.choice(templates).format(sym=sym)
        s.append({"messages": [
            {"role": "system", "content": SYS_ZH},
            {"role": "user", "content": q},
            {"role": "assistant", "content": f"Thought: 查询{sym}的股价。\nAction: get_stock_price(symbol=\"{sym}\")"},
            {"role": "tool", "content": json.dumps({"error": "invalid_symbol", "message": f"Stock symbol '{sym}' not found"}, ensure_ascii=False)},
            {"role": "assistant", "content": f"Thought: 股票代码无效，尝试搜索确认。\nAction: search_web(query=\"{sym} 股票\")"},
            {"role": "tool", "content": json.dumps({"results": []}, ensure_ascii=False)},
            {"role": "assistant", "content": f"Thought: 搜索也找不到。告知用户。\nFinal Answer: 未找到'{sym}'对应的股票。该代码可能不是有效的上市公司股票代码。请确认后提供正确的代码或公司名称，我帮您重新查询。"},
        ]})
    return s


def make_math_error_samples():
    """Math errors: div by zero, invalid expressions."""
    s = []
    bad_exprs = [
        ("100/0", "100除以0"),
        ("1/0", "1除以0"),
        ("50/0", "50除以0"),
        ("9999/0", "9999除以0"),
        ("(10+5)/0", "(10+5)除以0"),
        ("sqrt(-1)", "sqrt(-1)"),
        ("log(0)", "log(0)"),
        ("log(-5)", "log(-5)"),
        ("0/0", "0除以0"),
        ("1/0 + 5", "1/0 再加5"),
        ("tan(90)", "tan(90)"),
        ("(-1)**0.5", "(-1)的0.5次方"),
        ("arcsin(2)", "arcsin(2)"),
        ("factorial(-1)", "-1的阶乘"),
    ]
    templates = [
        "帮我算{desc}", "计算{desc}", "{desc}等于多少",
        "求{desc}的结果", "算一下{desc}",
    ]
    for expr, desc in bad_exprs:
        q = random.choice(templates).format(desc=desc)
        s.append({"messages": [
            {"role": "system", "content": SYS_ZH},
            {"role": "user", "content": q},
            {"role": "assistant", "content": f"Thought: 计算{expr}。\nAction: calculate(expression=\"{expr}\")"},
            {"role": "tool", "content": json.dumps({"error": "math_error", "message": f"Cannot evaluate '{expr}'"}, ensure_ascii=False)},
            {"role": "assistant", "content": f"Thought: 计算工具报错，因为{desc}在数学上是未定义或不合法的操作。需要向用户解释原因。\nFinal Answer: 无法计算{desc}。在数学中，这个操作是不合法的（例如除数不能为零、负数不能开平方根和取对数、反正弦的定义域是[-1,1]等）。请提供有效的数学表达式。"},
        ]})
    return s


def make_empty_search_samples():
    """Empty search results -> retry or explain."""
    s = []
    junk_queries = [
        "zzzzzzzzzzzzzzzzzzzzzz", "qwertyuiopasdfghjkl", "@#$%^&*()",
        "jfkdlsajfkdlsajfkdls", "xxxxxxxxxxxxxxxxxxxx",
        "asdfghjklpoiuytrewq", "11111111111111111111",
        "垃圾内容123456", "无意义搜索哈哈哈哈",
        "!@#$%^&*()_+{}|:<>?",
        "aaaaaaaaaaaaaaaaaaaaaa",
        "bbbbbbbbbbbbbbbbbbbbbb",
        "随便乱打的", "键盘乱按asdfghjkl",
    ]
    templates = ["帮我搜索{q}", "搜一下{q}", "搜索{q}", "查查{q}", "百度{q}"]
    retry_strategies = [
        "搜索返回了空结果，这个关键词可能没有意义。建议用户提供更具体的关键词。",
        "第一次搜索没有找到任何结果，这个查询看起来不太对。",
        "搜索无结果，可能关键词没有实际含义。",
    ]
    for q in junk_queries:
        tmpl = random.choice(templates)
        retry = random.choice(retry_strategies)
        s.append({"messages": [
            {"role": "system", "content": SYS_ZH},
            {"role": "user", "content": tmpl.format(q=q)},
            {"role": "assistant", "content": f"Thought: 搜索'{q}'。\nAction: search_web(query=\"{q}\")"},
            {"role": "tool", "content": json.dumps({"results": [], "count": 0, "message": "No results"}, ensure_ascii=False)},
            {"role": "assistant", "content": f"Thought: {retry}\nFinal Answer: 对'{q}'的搜索没有返回任何结果。该搜索词可能没有实际含义或信息。请提供更具体、有意义的关键词重新搜索。"},
        ]})
    return s


def make_timeout_retry_samples():
    """Tool timeout -> retry succeeds."""
    s = []
    cases = [
        ("北京天气", "get_weather", {"city": "北京"}, {"temperature": 25, "condition": "晴", "humidity": 45}),
        ("上海天气", "get_weather", {"city": "上海"}, {"temperature": 28, "condition": "多云", "humidity": 60}),
        ("AAPL股价", "get_stock_price", {"symbol": "AAPL"}, {"symbol": "AAPL", "price": 185.5, "change_pct": 1.2}),
        ("TSLA股价", "get_stock_price", {"symbol": "TSLA"}, {"symbol": "TSLA", "price": 245.3, "change_pct": -0.8}),
        ("Python教程", "search_web", {"query": "Python 教程"}, {"results": [{"title": "Python教程", "snippet": "..."}]}),
        ("深度学习", "search_web", {"query": "深度学习"}, {"results": [{"title": "深度学习入门", "snippet": "..."}]}),
        ("东京时间", "get_time", {"city": "东京"}, {"city": "东京", "time": "2025-01-01 12:00:00", "timezone": "UTC+9"}),
        ("纽约时间", "get_time", {"city": "纽约"}, {"city": "纽约", "time": "2025-01-01 03:00:00", "timezone": "UTC-5"}),
        ("(15+8)*3", "calculate", {"expression": "(15+8)*3"}, {"result": 69}),
        ("2的10次方", "calculate", {"expression": "2**10"}, {"result": 1024}),
    ]
    for desc, tool, args, result in cases:
        s.append({"messages": [
            {"role": "system", "content": SYS_ZH},
            {"role": "user", "content": f"帮我查{desc}"},
            {"role": "assistant", "content": f"Thought: 查询{desc}。\nAction: {tool}({json.dumps(args, ensure_ascii=False)})"},
            {"role": "tool", "content": json.dumps({"error": "timeout", "message": "Request timed out"}, ensure_ascii=False)},
            {"role": "assistant", "content": f"Thought: 请求超时了。重试一次，有时网络波动会导致超时。\nAction: {tool}({json.dumps(args, ensure_ascii=False)})"},
            {"role": "tool", "content": json.dumps(result, ensure_ascii=False)},
            {"role": "assistant", "content": f"Thought: 重试成功了，已获取数据。\nFinal Answer: {desc}的查询结果：{json.dumps(result, ensure_ascii=False)}"},
        ]})
    return s


def make_partial_failure_samples():
    """Multi-tool: first succeeds, second fails, recover second."""
    s = []
    scenarios = [
        {
            "user": "查北京天气和火星天气",
            "actions": [
                ("get_weather", {"city": "北京"}, {"temperature": 22, "condition": "晴"}),
                ("get_weather", {"city": "火星"}, {"error": "invalid_city"}),
            ],
            "recovery": ("search_web", {"query": "火星 天气 温度"},
                         {"results": [{"title": "火星天气", "snippet": "火星平均温度-63°C"}]}),
            "final": "北京当前天气晴，温度22°C。关于火星：火星不在气象城市范围内，但根据搜索到的资料，火星表面平均温度约-63°C，大气非常稀薄。",
        },
        {
            "user": "查AAPL和XYZ的股价",
            "actions": [
                ("get_stock_price", {"symbol": "AAPL"}, {"symbol": "AAPL", "price": 185.5, "change_pct": 1.2}),
                ("get_stock_price", {"symbol": "XYZ"}, {"error": "invalid_symbol"}),
            ],
            "recovery": ("search_web", {"query": "XYZ company stock price"},
                         {"results": []}),
            "final": "AAPL当前股价$185.5，上涨1.2%。XYZ：未找到对应的股票信息，该代码可能不是有效的上市公司代码。",
        },
        {
            "user": "算(10+5)*3和100/0",
            "actions": [
                ("calculate", {"expression": "(10+5)*3"}, {"result": 45}),
                ("calculate", {"expression": "100/0"}, {"error": "division_by_zero"}),
            ],
            "recovery": None,
            "final": "(10+5)*3 = 45。100/0无法计算：数学中除数不能为零，这是未定义的操作。",
        },
        {
            "user": "查东京天气和时间，还有月球天气",
            "actions": [
                ("get_time", {"city": "东京"}, {"city": "东京", "time": "15:00", "timezone": "UTC+9"}),
                ("get_weather", {"city": "东京"}, {"temperature": 18, "condition": "阴天"}),
                ("get_weather", {"city": "月球"}, {"error": "invalid_city"}),
            ],
            "recovery": ("search_web", {"query": "月球 温度 环境"},
                         {"results": [{"title": "月球环境", "snippet": "月球表面温度-173°C到127°C"}]}),
            "final": "东京当前时间15:00，天气阴天，温度18°C。关于月球：月球不在天气查询范围内，但搜索资料显示月球表面温度极差很大，从-173°C到127°C。",
        },
        {
            "user": "搜索Python和abcdefghijklmnop",
            "actions": [
                ("search_web", {"query": "Python"}, {"results": [{"title": "Python", "snippet": "..."}]}),
                ("search_web", {"query": "abcdefghijklmnop"}, {"results": [], "count": 0}),
            ],
            "recovery": None,
            "final": "Python搜索到相关资料。关于'abcdefghijklmnop'的搜索返回了空结果，这个词可能没有实际含义。",
        },
        # More multi-error cases
        {
            "user": "查上海天气、深圳天气、和亚特兰蒂斯天气",
            "actions": [
                ("get_weather", {"city": "上海"}, {"temperature": 26, "condition": "多云"}),
                ("get_weather", {"city": "深圳"}, {"temperature": 30, "condition": "晴"}),
                ("get_weather", {"city": "亚特兰蒂斯"}, {"error": "invalid_city"}),
            ],
            "recovery": ("search_web", {"query": "亚特兰蒂斯 传说"},
                         {"results": [{"title": "亚特兰蒂斯", "snippet": "传说中的失落大陆"}]}),
            "final": "上海多云26°C，深圳晴天30°C。亚特兰蒂斯不是真实城市，无法查询天气。它是传说中的失落文明。",
        },
        {
            "user": "查Google和ZZZ公司的股价，还有苹果股价",
            "actions": [
                ("get_stock_price", {"symbol": "GOOGL"}, {"symbol": "GOOGL", "price": 140.2}),
                ("get_stock_price", {"symbol": "AAPL"}, {"symbol": "AAPL", "price": 185.5}),
                ("get_stock_price", {"symbol": "ZZZ"}, {"error": "invalid_symbol"}),
            ],
            "recovery": ("search_web", {"query": "ZZZ 公司 股票"},
                         {"results": []}),
            "final": "GOOGL $140.2，AAPL $185.5。ZZZ：未找到该股票代码，请确认是否为有效的上市公司。",
        },
    ]
    for sc in scenarios:
        msgs = [{"role": "system", "content": SYS_ZH}, {"role": "user", "content": sc["user"]}]
        for i, (tool, args, obs) in enumerate(sc["actions"]):
            msgs.append({"role": "assistant", "content": f"Thought: 处理查询{i+1}。\nAction: {tool}({json.dumps(args, ensure_ascii=False)})"})
            msgs.append({"role": "tool", "content": json.dumps(obs, ensure_ascii=False)})
            if "error" in obs and sc["recovery"]:
                rtool, rargs, robs = sc["recovery"]
                msgs.append({"role": "assistant", "content": f"Thought: 查询失败，尝试替代方法。\nAction: {rtool}({json.dumps(rargs, ensure_ascii=False)})"})
                msgs.append({"role": "tool", "content": json.dumps(robs, ensure_ascii=False)})
                sc["recovery"] = None  # only recover once
        msgs.append({"role": "assistant", "content": f"Thought: 所有查询处理完毕。\nFinal Answer: {sc['final']}"})
        s.append({"messages": msgs})
    return s


def make_server_error_samples():
    """Server/internal errors -> retry, then apologize."""
    s = []
    cases = [
        ("深圳天气", "get_weather", {"city": "深圳"}, {"temperature": 28, "condition": "多云"}),
        ("MSFT股价", "get_stock_price", {"symbol": "MSFT"}, {"price": 420.5}),
        ("机器学习", "search_web", {"query": "机器学习"}, {"results": [{"title": "ML"}]}),
        ("伦敦时间", "get_time", {"city": "伦敦"}, {"time": "12:00", "timezone": "UTC+1"}),
        ("25*4", "calculate", {"expression": "25*4"}, {"result": 100}),
    ]
    for desc, tool, args, result in cases:
        s.append({"messages": [
            {"role": "system", "content": SYS_ZH},
            {"role": "user", "content": f"帮我查{desc}"},
            {"role": "assistant", "content": f"Thought: 查{desc}。\nAction: {tool}({json.dumps(args, ensure_ascii=False)})"},
            {"role": "tool", "content": json.dumps({"error": "internal_error", "message": "Internal server error"}, ensure_ascii=False)},
            {"role": "assistant", "content": f"Thought: 服务端内部错误，重试一次。\nAction: {tool}({json.dumps(args, ensure_ascii=False)})"},
            {"role": "tool", "content": json.dumps(result, ensure_ascii=False)},
            {"role": "assistant", "content": f"Thought: 重试成功，获取到了{desc}的数据。\nFinal Answer: {desc}查询成功：{json.dumps(result, ensure_ascii=False)}"},
        ]})
    return s


def make_wrong_param_retry_samples():
    """Wrong parameter format -> retry with corrected params."""
    s = []
    # Weather: user says ambiguous city name, model guesses, fails, retries with clearer name
    s.append({"messages": [
        {"role": "system", "content": SYS_ZH},
        {"role": "user", "content": "查天气 长安"},
        {"role": "assistant", "content": "Thought: 用户说长安,这是西安的古称。先尝试以长安查询。\nAction: get_weather(city=\"长安\")"},
        {"role": "tool", "content": json.dumps({"error": "invalid_city", "message": "city not found"}, ensure_ascii=False)},
        {"role": "assistant", "content": "Thought: 长安查询失败，可能是城市名未被识别。尝试用西安。\nAction: get_weather(city=\"西安\")"},
        {"role": "tool", "content": json.dumps({"temperature": 24, "condition": "晴"}, ensure_ascii=False)},
        {"role": "assistant", "content": "Thought: 用西安查询成功。长安是西安的古称，现在一般指西安。\nFinal Answer: 西安（古称长安）当前天气晴，温度24°C。"},
    ]})
    # Stock: user says company name, model uses it directly, fails, searches for symbol first
    s.append({"messages": [
        {"role": "system", "content": SYS_ZH},
        {"role": "user", "content": "查一下阿里巴巴的股价"},
        {"role": "assistant", "content": "Thought: 阿里巴巴的股票代码是BABA。但先直接用阿里巴巴试试。\nAction: get_stock_price(symbol=\"阿里巴巴\")"},
        {"role": "tool", "content": json.dumps({"error": "invalid_symbol", "message": "symbol not found"}, ensure_ascii=False)},
        {"role": "assistant", "content": "Thought: 中文公司名不行，需要股票代码。阿里巴巴美股代码是BABA，港股是9988。查美股。\nAction: get_stock_price(symbol=\"BABA\")"},
        {"role": "tool", "content": json.dumps({"symbol": "BABA", "price": 88.5, "change_pct": 2.1}, ensure_ascii=False)},
        {"role": "assistant", "content": "Thought: 获取成功。\nFinal Answer: 阿里巴巴(BABA)当前股价$88.5，上涨2.1%。"}],
    })
    # Ambiguous: user says "加5" - model needs to clarify what to add
    s.append({"messages": [
        {"role": "system", "content": SYS_ZH},
        {"role": "user", "content": "帮我算 加5"},
        {"role": "assistant", "content": "Thought: 加5表达不清晰。可能是1+5或某数加5。询问用户更合适。\nAction: calculate(expression=\"5\")"},
        {"role": "tool", "content": json.dumps({"error": "parse_error", "message": "invalid expression"}, ensure_ascii=False)},
        {"role": "assistant", "content": "Thought: 计算工具也无法解析这个表达式。用户表达不够清晰。\nFinal Answer: 抱歉，加5这个表达不够完整。请告诉我完整的算式，例如3加5或10+5。"}],
    })
    return s


def main():
    generators = [
        make_invalid_city_samples,      # ~20
        make_invalid_symbol_samples,    # ~18
        make_math_error_samples,        # ~14
        make_empty_search_samples,      # ~13
        make_timeout_retry_samples,     # ~10
        make_partial_failure_samples,   # ~7
        make_server_error_samples,      # ~5
        make_wrong_param_retry_samples, # ~3
    ]

    all_samples = []
    for gen in generators:
        raw = gen()
        print(f"  {gen.__name__}: {len(raw)}")
        all_samples.extend(raw)

    # Generate more timeout and server_error by varying params
    extra = []
    for _ in range(30):
        for gen in [make_timeout_retry_samples, make_server_error_samples,
                     make_invalid_city_samples, make_empty_search_samples,
                     make_math_error_samples, make_invalid_symbol_samples]:
            extra.extend(gen())

    all_samples.extend(extra)

    random.shuffle(all_samples)
    all_samples = all_samples[:550]

    path = "data/processed/error_recovery_train.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    n_actions = sum(
        1 for s in all_samples
        for m in s["messages"]
        if m["role"] == "assistant" and "Action:" in m["content"]
    )
    print(f"\nSaved {len(all_samples)} error_recovery samples -> {path}")
    print(f"  Total Action calls: {n_actions}")


if __name__ == "__main__":
    main()
