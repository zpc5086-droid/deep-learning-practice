# -*- coding: utf-8 -*-
"""规则槽位抽取与模拟订单/商品查询。"""
from __future__ import annotations

import re
from typing import Any

ORDER_RE = re.compile(r"SX\d{6,}", re.I)
PHONE_RE = re.compile(r"1[3-9]\d{9}")
AMOUNT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*元")

CITIES = [
    "北京",
    "上海",
    "广州",
    "深圳",
    "成都",
    "杭州",
    "南京",
    "武汉",
    "西安",
    "重庆",
    "天津",
    "苏州",
    "长沙",
    "郑州",
    "青岛",
    "厦门",
    "昆明",
    "乌鲁木齐",
    "拉萨",
    "呼和浩特",
]

PRODUCTS = {
    "蓝牙耳机": {"price": 299, "stock": 126, "colors": ["曜石黑", "云雾白", "星河蓝"]},
    "保温杯": {"price": 129, "stock": 88, "colors": ["奶油白", "雾霾蓝", "薄荷绿"]},
    "运动鞋": {"price": 399, "stock": 64, "colors": ["黑白", "灰橙", "米白"]},
    "护手霜": {"price": 59, "stock": 210, "colors": ["三支装", "单支装"]},
    "台灯": {"price": 159, "stock": 42, "colors": ["白色", "木纹"]},
    "背包": {"price": 239, "stock": 0, "colors": ["黑色", "卡其"]},
}

ORDERS = {
    "SX20261117001": {
        "status": "已发货",
        "carrier": "顺丰",
        "tracking": "SF1234567890",
        "eta": "2026-11-19",
        "items": "蓝牙耳机 × 1",
        "address": "上海市浦东新区",
        "last_node": "2026-11-18 09:20 上海转运中心已发出",
    },
    "SX20261116002": {
        "status": "待发货",
        "carrier": "中通",
        "tracking": "",
        "eta": "预计 48 小时内发出",
        "items": "保温杯 × 2",
        "address": "北京市朝阳区",
        "last_node": "仓库已接单，等待出库",
    },
    "SX20261115003": {
        "status": "已签收",
        "carrier": "京东物流",
        "tracking": "JD9876543210",
        "eta": "2026-11-17",
        "items": "运动鞋 × 1",
        "address": "广州市天河区",
        "last_node": "2026-11-17 15:42 已由本人签收",
    },
    "SX20261114004": {
        "status": "已取消",
        "carrier": "圆通",
        "tracking": "",
        "eta": "-",
        "items": "护手霜 × 1",
        "address": "成都市武侯区",
        "last_node": "订单已取消，退款原路退回",
    },
    "SX20261113005": {
        "status": "已发货",
        "carrier": "中通",
        "tracking": "ZT5566778899",
        "eta": "2026-11-21",
        "items": "台灯 × 1",
        "address": "杭州市西湖区",
        "last_node": "2026-11-18 07:10 杭州分拨中心已到达",
    },
}

ORDER_INTENTS = {"order_tracking", "address_change", "order_cancel", "refund"}

# 领域关键词门控：用于拒绝“今天天气/写诗/股票”等明显域外问题。
# 只做“是否属于本店客服领域”的判断，不直接决定意图。
DOMAIN_KEYWORDS = [
    "订单", "物流", "快递", "包裹", "仓库", "发货", "到货", "收货", "签收", "拒收",
    "运费", "包邮", "配送", "地址", "改地址", "退", "退货", "退款", "换货", "退换",
    "售后", "补发", "差价", "质量", "破损", "少件", "错货", "坏", "漏电", "变质",
    "发票", "专票", "电子发票", "纸质发票", "抬头", "税号",
    "支付", "付款", "扣款", "分期", "花呗", "信用卡", "云闪付", "货到付款",
    "优惠券", "券", "满减", "积分", "会员", "活动", "赠品", "保价", "价保",
    "预售", "现货", "大促", "特价", "促销",
    "商品", "库存", "尺码", "颜色", "色差", "规格", "参数", "保质期", "生产日期", "定制",
    "保修", "维修", "修", "过保", "人为损坏",
    "人工", "客服", "投诉", "建议", "微信", "QQ",
    "偏远", "港澳台", "海外", "驿站", "农村", "乡镇", "同城",
    "七天", "7天", "无理由", "上门取件", "撤销",
    "几天", "多久", "送到", "能到", "急用", "周末", "晚上", "下单", "第二天",
    "什么时候", "改到", "改成", "收件人", "电话", "取消", "补货",
    "护手霜", "蓝牙耳机", "保温杯", "运动鞋", "台灯", "背包",
    "满", "折扣", "处理结果", "不满意", "负责人", "联系", "扣款", "支付失败",
]


def has_domain_keyword(text: str) -> bool:
    q = text.lower()
    return any(k.lower() in q for k in DOMAIN_KEYWORDS)


def rule_intent_override(text: str) -> str | None:
    """领域规则后处理：处理多意图/歧义问法。

    这些规则只在模型低置信度或问法包含明确组合词时使用，
    不替代模型，属于任务型问答常见的“规则兜底”。
    """
    q = text
    # 1) 售后组合：先处理“退货/发票/取消”等更强的业务词
    if "发票" in q and "退货" in q:
        return "invoice"
    if "发票" in q and ("运费" in q or "邮费" in q):
        return "shipping_fee"
    if "退货" in q and ("包裹" in q or "物流" in q):
        return "return"
    if "退货" in q and ("运费" in q or "邮费" in q):
        return "return"
    if "退货" in q and "退款" in q:
        return "return"
    if "定制" in q and "退" in q:
        return "return"
    if "定制" in q and "换" in q:
        return "exchange"
    if "取消" in q and "退款" in q:
        return "order_cancel"
    if "退款" in q and ("多久" in q or "到账" in q):
        return "refund"
    if "扣款" in q or "支付失败" in q:
        return "payment"
    # 2) 会员/积分/优惠券
    if "会员" in q and "包邮" in q:
        return "shipping_fee"
    if "积分" in q and "优惠券" in q:
        return "coupon"
    if "差价" in q:
        return "exchange"
    # 3) 人工/投诉
    if "投诉" in q and "客服" in q:
        return "human_service"
    if "售后电话" in q or "微信" in q or "QQ" in q or "qq" in q:
        return "human_service"
    # 4) 商品参数类（放在定制规则之后，避免“定制商品”误判）
    if "商品" in q and any(k in q for k in ["规格", "参数", "色差", "保质期", "生产日期"]):
        return "product_info"
    if "商品" in q and "定制" in q and not any(k in q for k in ["退", "换"]):
        return "product_info"
    # 5) 活动/配送/发货
    if "活动" in q and "退货" in q:
        return "promotion"
    if "预售" in q and "现货" in q:
        return "promotion"
    if "会员日" in q:
        return "promotion"
    if "地址" in q and any(k in q for k in ["下不了单", "无法下单", "不能下单", "不支持配送"]):
        return "delivery_area"
    if "农村" in q or "乡镇" in q or "指定快递" in q:
        return "delivery_area"
    if "同城配送" in q:
        return "delivery_area" if any(k in q for k in ["区域", "范围", "覆盖"]) else "shipping_time"
    if "加急" in q or "截单" in q or "补发" in q:
        return "dispatch_time"
    if "领券" in q or ("特价" in q and "券" in q):
        return "coupon"
    if "保修" in q and "运费" in q:
        return "warranty"
    # 6) 订单/物流
    if "快递员" in q or ("退货" not in q and "包裹" in q) or (
        "物流" in q and any(k in q for k in ["签收", "更新", "轨迹", "没收到"])
    ):
        return "order_tracking"
    if "拒收" in q and ("取消" in q or "不想要" in q):
        return "order_cancel"
    if "订单" in q and "取消" in q:
        return "order_cancel"
    if "订单" in q and "地址" in q:
        return "address_change"
    if "订单" in q and any(k in q for k in ["到哪", "物流", "状态", "进度"]):
        return "order_tracking"
    return None


def extract_slots(text: str) -> dict[str, Any]:
    slots: dict[str, Any] = {}
    m = ORDER_RE.search(text)
    if m:
        slots["order_id"] = m.group(0).upper()
    m = PHONE_RE.search(text)
    if m:
        slots["phone"] = m.group(0)
    m = AMOUNT_RE.search(text)
    if m:
        slots["amount"] = float(m.group(1))
    for p in PRODUCTS:
        if p in text:
            slots["product"] = p
            break
    for c in CITIES:
        if c in text:
            slots["city"] = c
            break
    for kw, val in [
        ("专票", "增值税专用发票"),
        ("增值税专用发票", "增值税专用发票"),
        ("电子发票", "电子发票"),
        ("纸质发票", "纸质发票"),
    ]:
        if kw in text:
            slots["invoice_type"] = val
            break
    for kw in ["顺丰", "中通", "京东物流", "圆通", "韵达", "邮政"]:
        if kw in text:
            slots["carrier"] = kw
            break
    for kw in ["新人券", "满减券", "无门槛", "优惠券", "满100减20", "满300减50"]:
        if kw in text:
            slots["coupon"] = kw
            break
    return slots


def query_order(order_id: str) -> dict[str, Any] | None:
    return ORDERS.get(order_id.upper())


def format_order_reply(order_id: str) -> str:
    o = query_order(order_id)
    if not o:
        return f"没有查到订单 {order_id} 的信息，请核对订单号（SX 开头），或转人工客服进一步核实。"
    if o["status"] == "已发货":
        return (
            f"订单 {order_id} 已由{o['carrier']}发出，运单号 {o['tracking']}，"
            f"最新轨迹：{o['last_node']}，预计 {o['eta']} 送达。"
        )
    if o["status"] == "待发货":
        return (
            f"订单 {order_id} 当前为待发货状态，商品为 {o['items']}，"
            f"{o['eta']}；发货后可在“我的订单”查看物流。"
        )
    if o["status"] == "已签收":
        return (
            f"订单 {order_id} 已于 {o['eta']} 签收，商品为 {o['items']}。"
            "如果未收到或商品有问题，请尽快申请售后。"
        )
    if o["status"] == "已取消":
        return f"订单 {order_id} 已取消，{o['last_node']}；如未到账请提供支付流水号。"
    return f"订单 {order_id} 当前状态：{o['status']}。"


def product_reply(product: str) -> str:
    p = PRODUCTS.get(product)
    if not p:
        return ""
    if p["stock"] <= 0:
        return f"{product}目前暂时缺货，可以点击“到货通知”，补货后短信提醒。"
    return (
        f"{product}当前售价 {p['price']} 元，库存 {p['stock']} 件，"
        f"可选颜色/规格：{'、'.join(p['colors'])}。"
    )


def asks_for_order_id(text: str) -> bool:
    """判断是否必须让用户补订单号，避免所有物流问题都被追问。"""
    q = text.strip()
    if ORDER_RE.search(q):
        return False
    patterns = [
        "我的订单",
        "订单到哪",
        "订单状态",
        "查订单",
        "查询订单",
        "订单号",
        "帮我查",
        "查一下",
        "订单进度",
    ]
    return any(p in q for p in patterns)


def is_followup(text: str) -> bool:
    q = text.strip()
    if len(q) <= 10 and any(q.startswith(p) for p in ["那", "这个", "它", "什么时候", "多久", "怎么"]):
        return True
    return any(p in q for p in ["那我的", "刚才那个", "这个订单", "它到哪", "什么时候到"])
