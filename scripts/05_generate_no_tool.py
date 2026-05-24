"""Generate no_tool training samples — large-scale template generation.

Target: ~2000 samples (~20% of existing 8640 tool-using samples).
This teaches the model that many common questions don't need tools.
"""

import json, random

random.seed(42)

# ── System prompts (mix of EN/ZH to match existing data) ──────────
SYS_EN = [
    "You are a helpful assistant with access to tools: get_weather, get_stock_price, search_web, calculate, get_time. Some questions can be answered without tools.",
    "You are a helpful assistant. Use tools when needed, but answer common knowledge questions directly.",
    "You are a helpful assistant with access to tools.\nOnly use tools when the question truly requires external or real-time data.",
    "You are a helpful assistant. You have access to tools, but use your own knowledge when possible.",
]

SYS_ZH = [
    "你是一个有用的助手。拥有多种工具，但能用常识回答时直接回答，不需要调用工具。",
    "你是一个有用的助手，能使用get_weather、get_stock_price、search_web、calculate、get_time等工具。只有确实需要外部数据时才调用工具。",
    "你是一个有用的助手。对于常识性问题，优先用已有知识直接回答。",
]

# ── Template generators ───────────────────────────────────────────

def gen_math():
    """Arithmetic, algebra, geometry — no tools needed."""
    s = []
    for a in range(2, 100):
        for b in [2,3,4,5,6,7,8,10,11,12,15,20,25,50,100]:
            if a == b: continue
            if random.random() > 0.40: continue  # sample ~40% of combos
            # Addition
            q = f"{a} + {b} 等于多少"
            t = f"Thought: {a}+{b}={a+b}，简单口算即可。\nFinal Answer: {a} + {b} = {a+b}。"
            s.append((q, t))
            # Subtraction
            if a > b:
                q = f"{a} - {b} 等于多少"
                t = f"Thought: {a}-{b}={a-b}，基础减法。\nFinal Answer: {a} - {b} = {a-b}。"
                s.append((q, t))
            # Multiplication (small numbers)
            if a <= 20 and b <= 20:
                q = f"{a} × {b} 等于多少"
                t = f"Thought: {a}×{b}={a*b}，基础乘法。\nFinal Answer: {a} × {b} = {a*b}。"
                s.append((q, t))
    return s

def gen_geo():
    """Geography facts."""
    s = []
    country_capital = [
        ("中国","北京"), ("日本","东京"), ("韩国","首尔"), ("印度","新德里"),
        ("法国","巴黎"), ("英国","伦敦"), ("德国","柏林"), ("意大利","罗马"),
        ("西班牙","马德里"), ("俄罗斯","莫斯科"), ("巴西","巴西利亚"), ("阿根廷","布宜诺斯艾利斯"),
        ("加拿大","渥太华"), ("澳大利亚","堪培拉"), ("新西兰","惠灵顿"),
        ("埃及","开罗"), ("南非","比勒陀利亚"), ("泰国","曼谷"), ("越南","河内"),
        ("缅甸","内比都"), ("土耳其","安卡拉"), ("伊朗","德黑兰"), ("沙特阿拉伯","利雅得"),
        ("智利","圣地亚哥"), ("秘鲁","利马"), ("哥伦比亚","波哥大"), ("墨西哥","墨西哥城"),
        ("瑞典","斯德哥尔摩"), ("挪威","奥斯陆"), ("芬兰","赫尔辛基"), ("丹麦","哥本哈根"),
        ("波兰","华沙"), ("捷克","布拉格"), ("奥地利","维也纳"), ("瑞士","伯尔尼"),
        ("比利时","布鲁塞尔"), ("荷兰","阿姆斯特丹"), ("葡萄牙","里斯本"), ("希腊","雅典"),
        ("乌克兰","基辅"), ("匈牙利","布达佩斯"), ("罗马尼亚","布加勒斯特"),
    ]
    for country, capital in country_capital:
        templates = [
            f"{country}的省会是哪里",
            f"{country}的省会是哪个城市",
            f"What is the capital of {country}",
        ]
        q = random.choice(templates)
        lang = "zh" if "中文" in q or '一' <= (q[0] if q else 'a') <= '鿿' else "en"
        if lang == "zh":
            t = f"Thought: {country}的省会是{capital}，地理常识。\nFinal Answer: {country}的省会是{capital}。"
        else:
            t = f"Thought: The capital of {country} is {capital}, common geography knowledge.\nFinal Answer: The capital of {country} is {capital}."
        s.append((q, t))

    # Additional geography facts
    geo_facts = [
        ("世界最高的山峰", "珠穆朗玛峰，海拔8848.86米，位于中国和尼泊尔边界"),
        ("世界上最长的河流", "尼罗河，长约6650公里，流经非洲多个国家"),
        ("世界上最大的海洋", "太平洋，面积约1.65亿平方公里"),
        ("中国最大的沙漠", "塔克拉玛干沙漠，位于新疆，面积约33万平方公里"),
        ("世界人口最多的国家", "印度，2024年人口约14.4亿（中国约14.1亿，排第二）"),
        ("世界上面积最大的国家", "俄罗斯，面积约1710万平方公里"),
        ("中国最长的河流", "长江，全长约6300公里"),
        ("非洲最高的山峰", "乞力马扎罗山，海拔5895米，位于坦桑尼亚"),
        ("南美洲最大的国家", "巴西，面积约851万平方公里"),
        ("世界上最大的岛屿", "格陵兰岛，面积约216万平方公里"),
        ("地中海沿岸有哪些国家", "地中海沿岸国家包括西班牙、法国、意大利、希腊、土耳其、埃及、以色列等20多个国家"),
        ("世界有几大洲", "世界共有七大洲：亚洲、非洲、北美洲、南美洲、南极洲、欧洲、大洋洲"),
        ("五大洋分别是什么", "太平洋（最大最深）、大西洋、印度洋、南大洋、北冰洋"),
        ("世界上最大的淡水湖", "苏必利尔湖，位于美国和加拿大边界，面积约8.2万平方公里"),
        ("亚马逊雨林在哪里", "亚马逊雨林主要位于南美洲的巴西、秘鲁、哥伦比亚等国，是世界上最大的热带雨林"),
        ("死海为什么叫死海", "死海盐度高达34%（普通海水约3.5%），几乎没有生物能在此生存，所以被称为死海"),
        ("什么是极光", "极光是太阳风粒子与地球大气层相互作用产生的发光现象，常见于高纬度地区（北极光和南极光）"),
        ("什么是大陆漂移", "大陆漂移学说由魏格纳在1912年提出，认为地球上的大陆曾经是连在一起的超级大陆（盘古大陆），后逐渐分离漂移"),
        ("黄河流经哪些省份", "黄河发源于青海，流经四川、甘肃、宁夏、内蒙古、陕西、山西、河南、山东等9个省区，最终注入渤海"),
        ("什么是赤道", "赤道是地球表面的假想大圆，位于南北两极的等距离线（0°纬度），将地球分为南北两个半球。赤道是地球上最长的纬线"),
    ]
    for q, a in geo_facts:
        t = f"Thought: 地理常识，直接回答。\nFinal Answer: {a}。"
        s.append((q, t))

    return s

def gen_science():
    """Science facts."""
    s = []
    facts = [
        ("水的沸点", "在标准大气压下，水的沸点是100°C（212°F）"),
        ("光速是多少", "真空光速约为299,792,458 m/s（约每秒30万公里）"),
        ("什么是牛顿第二定律", "牛顿第二定律：F=ma，物体加速度与所受合力成正比，与质量成反比"),
        ("什么是化学元素", "化学元素是具有相同质子数的原子总称。目前已知118种元素"),
        ("人体有多少对染色体", "人体细胞有23对（46条）染色体，其中22对常染色体，1对性染色体"),
        ("什么是pH值", "pH值是衡量溶液酸碱性的指标，范围0-14，7为中性，<7为酸性，>7为碱性"),
        ("太阳的直径是多少", "太阳直径约139.2万公里，是地球直径的109倍"),
        ("什么是欧姆定律", "欧姆定律: V=IR，电压(V)等于电流(I)乘以电阻(R)"),
        ("声音的速度是多少", "空气中声速约为343 m/s（20°C时），水中约1482 m/s"),
        ("什么是细胞", "细胞是生物体结构和功能的基本单位。人类身体约有37万亿个细胞"),
        ("什么是熵", "熵是热力学中衡量系统无序程度的物理量。孤立系统中熵总是趋向最大"),
        ("什么是免疫系统", "免疫系统是身体抵抗病原体（细菌、病毒等）的防御机制，包括白细胞、抗体、淋巴系统等"),
        ("大脑有多少个神经元", "人类大脑约有860亿个神经元，通过突触相互连接"),
        ("什么是基因组", "基因组是一个生物体完整的DNA序列，人类基因组约包含30亿个碱基对"),
        ("二氧化碳的结构", "二氧化碳(CO₂)由一个碳原子和两个氧原子组成，是温室气体的主要成分"),
        ("什么是催化反应", "催化剂能加速化学反应但自身不被消耗，降低反应活化能"),
        ("地球的直径是多少", "地球赤道直径约12,742公里"),
        ("什么是量子", "量子是物理量不可再分的最小单位。量子力学描述微观粒子的运动规律"),
        ("什么是酸雨", "酸雨指pH值低于5.6的降水，主要由工业排放的二氧化硫和氮氧化物引起"),
        ("人体的血液有多少升", "成年人体内血液总量约5-6升，约占体重的7-8%"),
    ]
    for q, a in facts:
        t = f"Thought: 科学常识，不需要查询外部工具。\nFinal Answer: {a}。"
        s.append((q, t))
    return s

def gen_history():
    """History facts."""
    s = []
    facts = [
        ("二战结束时间", "二战于1945年8月结束，欧洲战场5月投降，太平洋战场9月2日日本签署投降书"),
        ("法国大革命时间", "法国大革命爆发于1789年，以7月14日攻占巴士底狱为标志"),
        ("第一次世界大战时间", "一战于1914年7月-1918年11月，导火索是萨拉热窝事件"),
        ("中华人民共和国成立时间", "1949年10月1日"),
        ("清朝何时灭亡", "1912年2月12日，宣统皇帝溥仪退位，清朝灭亡"),
        ("文艺复兴时期", "14-17世纪，发源于意大利佛罗伦萨，强调人文主义与科学理性"),
        ("工业革命", "始于18世纪60年代英国，以蒸汽机改良为标志。第二次工业革命在19世纪末以电力和内燃机为核心"),
        ("冷战", "1947-1991年以美国和苏联为首的两大阵营之间的对峙时期"),
        ("美国独立", "1776年7月4日，《独立宣言》通过，标志着美国独立"),
        ("苏联解体", "1991年12月25日，苏联正式解体，冷战结束"),
        ("孔子", "孔子（公元前551-前479）是中国古代伟大的思想家、教育家，儒家学派创始人"),
        ("丝绸之路", "丝绸之路是古代连接东西方的贸易路线网络，始于公元前2世纪张骞出使西域"),
        ("人类登月", "1969年7月20日，阿波罗11号登月，尼尔·阿姆斯特朗成为第一个踏上月球的人"),
        ("互联网的起源", "互联网的前身ARPANET于1969年投入使用，由美国国防部高级研究计划局(DARPA)资助研发"),
        ("罗马帝国", "罗马帝国存在于公元前27年-公元476年（西罗马），是古代西方最大的帝国之一"),
    ]
    for q, a in facts:
        t = f"Thought: 历史常识，不需要查询外部资料。\nFinal Answer: {a}。"
        s.append((q, t))
    return s

def gen_culture():
    """Culture, arts, literature."""
    s = []
    facts = [
        ("汉字数量", "《汉语大字典》收录约5.6万个汉字，常用字约3500个"),
        ("京剧", "京剧是中国国粹，融合唱念做打，使用脸谱区分角色。形成于18世纪末的北京"),
        ("莎士比亚", "莎士比亚（1564-1616）是英国文艺复兴时期最伟大的剧作家，四大悲剧为《哈姆雷特》《奥赛罗》《李尔王》《麦克白》"),
        ("莫奈", "克劳德·莫奈是法国印象派代表画家，代表作《睡莲》系列和《印象·日出》"),
        ("贝多芬", "路德维希·凡·贝多芬（1770-1827），德国作曲家，代表作包括《命运交响曲》、《月光奏鸣曲》"),
        ("什么是俳句", "俳句是日本传统短诗，通常以5-7-5音节的三行格式写成，常以自然为主题"),
        ("故宫", "故宫（紫禁城）位于北京，明清两代皇宫，始建于1406年。现为故宫博物院，世界文化遗产"),
        ("兵马俑", "兵马俑位于陕西西安，是秦始皇陵的陪葬坑，1974年被发现。被誉为世界第八大奇迹"),
        ("达芬奇", "列奥纳多·达·芬奇（1452-1519），意大利文艺复兴巨匠，代表作《蒙娜丽莎》《最后的晚餐》"),
        ("毕加索", "巴勃罗·毕加索（1881-1973），西班牙画家，立体主义创始人之一。代表作《格尔尼卡》"),
    ]
    for q, a in facts:
        t = f"Thought: 文化常识，直接回答。\nFinal Answer: {a}。"
        s.append((q, t))
    return s

def gen_language():
    """Language facts and translations."""
    s = []
    pairs = [
        ("你好","Hello"), ("谢谢","Thank you"), ("再见","Goodbye"),
        ("对不起","I am sorry"), ("早上好","Good morning"), ("晚安","Good night"),
        ("生日快乐","Happy birthday"), ("新年快乐","Happy New Year"),
        ("我爱你","I love you"), ("欢迎","Welcome"), ("请","Please"),
        ("美丽","Beautiful"), ("勇敢","Brave"), ("智慧","Wisdom"),
        ("和平","Peace"), ("希望","Hope"), ("自由","Freedom"),
    ]
    for zh, en in pairs:
        q = f"'{zh}'用英文怎么说"
        t = f"Thought: '{zh}'的英文是'{en}'，直接翻译。\nFinal Answer: '{zh}'的英文翻译是'{en}'。"
        s.append((q, t))
        q = f"How to say '{en}' in Chinese"
        t = f"Thought: The Chinese word for '{en}' is '{zh}'.\nFinal Answer: The Chinese translation of '{en}' is '{zh}'."
        s.append((q, t))
    return s

def gen_daily():
    """Daily life, health, food advice."""
    s = []
    facts = [
        ("每天该喝多少水", "一般成年人每天建议饮用1.5-2升水（约8杯）。具体量根据运动量、气候等因素调整"),
        ("煮鸡蛋需要多久", "冷水入锅，煮沸后转小火：溏心蛋6-7分钟，全熟蛋10-12分钟。煮好后过冷水更容易剥壳"),
        ("感冒怎么办", "普通感冒通常自限性：1)多休息；2)多喝水；3)补充VC；4)注意保暖。症状严重应及时就医"),
        ("如何选好西瓜", "选西瓜技巧：1)看纹路清晰对称；2)敲击声音清脆空心；3)瓜蒂弯曲干燥；4)肚脐(花的一端)小且凹陷"),
        ("怎么去除冰箱异味", "方法：1)放活性炭或小苏打吸附异味；2)白醋擦拭内壁；3)柠檬片或咖啡渣放置一晚；4)定期清理过期食物"),
        ("如何缓解眼疲劳", "建议：1)每20分钟看远处20秒（20-20-20法则）；2)热敷眼部3-5分钟；3)使用人工泪液；4)调节屏幕亮度与距离"),
        ("如何提高睡眠质量", "建议：1)固定作息时间；2)睡前1小时远离电子屏幕；3)卧室保持黑暗安静；4)避免咖啡因和酒精；5)适度运动但不在睡前"),
        ("怎样煮饭更好吃", "煮饭技巧：1)淘米不超过3次保留营养；2)米水比例1:1.2；3)浸泡30分钟再煮；4)煮好后焖5-10分钟再开盖"),
        ("切洋葱不流泪", "方法：1)冷藏后切；2)靠近油烟机切；3)使用锋利的刀减少细胞破坏；4)不切根部；5)戴泳镜"),
        ("怎么判断鸡蛋是否新鲜", "方法：1)放入水池：下沉横躺新鲜，竖起仍可食用，浮起已变质；2)摇晃听声音，新鲜鸡蛋无声；3)打碗里蛋黄饱满新鲜"),
        ("如何记单词", "记单词技巧：1)艾宾浩斯遗忘曲线间隔复习；2)联想记忆法；3)使用Anki或Quizlet；4)在语境中学习而非孤立背诵"),
        ("如何缓解焦虑", "缓解焦虑建议：1)深呼吸练习（吸气4秒-屏住4秒-呼气6秒）；2)运动释放内啡肽；3)正念冥想；4)规律作息；5)必要时寻求专业帮助"),
        ("怎么切洋葱不流泪", "方法：1)切之前把洋葱冷藏15分钟；2)靠近打开的抽油烟机切；3)不切穿根部保持洋葱完整；4)用锋利刀减少汁液飞溅"),
        ("什么是卡路里", "卡路里(Calorie)是能量单位。1大卡(kcal)=1000卡(cal)。人体通过食物摄取能量，通过代谢消耗能量"),
        ("地球公转周期", "地球绕太阳公转一周约365.25天（一年），速度约每秒29.8公里"),
        ("什么是维生素C", "维生素C（抗坏血酸）是水溶性维生素，存在于柑橘类水果、猕猴桃、番茄等。帮助胶原蛋白合成和铁的吸收"),
    ]
    for q, a in facts:
        t = f"Thought: 生活常识问题，不需要使用工具，直接回答。\nFinal Answer: {a}。"
        s.append((q, t))
    return s


# ── Main ──────────────────────────────────────────────────────────

# ── Main ──────────────────────────────────────────────────────────

def main():
    random.seed(42)
    all_samples = []
    generators = [gen_math, gen_geo, gen_science, gen_history, gen_culture,
                  gen_language, gen_daily]
    for gen in generators:
        raw = gen()
        print(f"  {gen.__name__}: {len(raw)}")
        all_samples.extend(raw)

    # If below target, pad with additional math samples
    if len(all_samples) < 2000:
        print(f"  Padding math to reach 2000...")
        extra = gen_math()
        random.shuffle(extra)
        all_samples.extend(extra[:2000 - len(all_samples)])

    # Shuffle and build JSONL
    random.shuffle(all_samples)
    all_samples = all_samples[:2000]

    output_data = []
    for question, answer in all_samples:
        # Choose system prompt based on language
        is_cn = any('一' <= c <= '鿿' for c in question)
        sys_pool = SYS_ZH if is_cn else SYS_EN
        sys = random.choice(sys_pool)

        output_data.append({
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
        })

    path = "data/processed/no_tool_train.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for s in output_data:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(output_data)} samples -> {path}")

    # Quick validation
    for s in output_data[:3]:
        for m in s['messages']:
            c = m['content'][:80].replace('\n', ' ')
            print(f"  [{m['role']}]: {c}...")
        print()

if __name__ == "__main__":
    main()
