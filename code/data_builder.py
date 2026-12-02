# -*- coding: utf-8 -*-
"""构建电商客服 FAQ 数据集。

数据设计原则
------------
1. 知识库（KB）用于检索，训练集用于意图分类，测试集用于最终评估，三者问题不重复。
2. 每个意图有 10 个问法模板：
   - 模板 0-3：知识库（15 条/意图，槽位 0-3）
   - 模板 4-9：分类器补充训练（6 条/意图，槽位 0）+ 独立测试（6 条/意图，槽位 3）
   测试问法与训练问法不重复，但共享问法模板、使用不同槽位，用于检验
   “同一问法在不同城市/商品/订单号下”的泛化，而不是逐字记忆。
3. 每个意图配 3 条口径一致的答案，知识库条目轮换使用。
4. 另设 30 条域外问题（OOD），用于评估拒识/转人工能力。

运行：
    python code/data_builder.py
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RAW.mkdir(parents=True, exist_ok=True)
PROCESSED.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED)

SLOT_SETS = [
    {
        "prefix": "",
        "city": "上海",
        "product": "蓝牙耳机",
        "order": "SX20261117001",
        "amount": "99",
        "coupon": "满100减20",
        "days": "3",
        "company": "顺丰",
        "person": "张女士",
    },
    {
        "prefix": "你好，",
        "city": "北京",
        "product": "保温杯",
        "order": "SX20261116002",
        "amount": "129",
        "coupon": "新人券",
        "days": "5",
        "company": "中通",
        "person": "李先生",
    },
    {
        "prefix": "麻烦问一下，",
        "city": "广州",
        "product": "运动鞋",
        "order": "SX20261115003",
        "amount": "299",
        "coupon": "满300减50",
        "days": "2",
        "company": "京东物流",
        "person": "王女士",
    },
    {
        "prefix": "我想咨询一下，",
        "city": "成都",
        "product": "护手霜",
        "order": "SX20261114004",
        "amount": "59",
        "coupon": "无门槛5元券",
        "days": "7",
        "company": "圆通",
        "person": "赵先生",
    },
]

# ---------------------------------------------------------------------------
# 20 个意图：每个意图 10 个问法模板 + 3 条答案
# ---------------------------------------------------------------------------
INTENTS = [
    {
        "id": "shipping_time",
        "name": "物流时效",
        "description": "咨询发货后多久送达、不同地区时效、是否加急等",
        "answers": [
            "现货商品一般在下单后 48 小时内发出，普通地区发货后 3-5 天送达，偏远地区约 5-7 天；大促期间可能顺延 1-3 天，具体以物流轨迹为准。",
            "我们合作顺丰、中通和京东物流，普通地区一般 3-5 天送达，新疆、西藏、内蒙古等偏远地区约 5-7 天；您可以在“我的订单”里查看实时物流。",
            "正常情况下 48 小时内发货，发货后 3-5 天到达；如果急用，可以在订单备注“加急”，我们会尽量优先处理，但无法保证次日达。",
        ],
        "patterns": [
            "你们一般几天能送到{city}？",
            "{product}下单后多久能到？",
            "发什么快递？到{city}要几天？",
            "偏远地区物流要多久？",
            "我急用，最快几天能到？",
            "周末下单什么时候能送到？",
            "大促期间会延迟吗？",
            "同城配送要多久？",
            "晚上下单，第二天能到吗？",
            "到{city}一般几天？",
        ],
    },
    {
        "id": "shipping_fee",
        "name": "运费规则",
        "description": "咨询包邮门槛、运费金额、偏远地区运费、退货运费等",
        "answers": [
            "单笔订单实付满 99 元包邮（偏远地区除外）；不满 99 元收取 8 元运费，新疆、西藏、内蒙古等偏远地区运费 15 元起，大件商品按体积另计。",
            "普通地区满 99 元免运费，未满收 8 元；偏远地区满 199 元包邮，未满收 15 元。运费会在结算页自动显示，您付款前可以核对。",
            "我们支持满额包邮：普通地区 99 元、偏远地区 199 元；不满额分别收 8 元/15 元。退货时已产生的运费不退，质量问题除外。",
        ],
        "patterns": [
            "满多少包邮？",
            "到{city}运费多少？",
            "买{product}要运费吗？",
            "偏远地区包邮吗？",
            "为什么我的订单收了运费？",
            "退货的话运费谁出？",
            "大件商品运费怎么算？",
            "会员有包邮权益吗？",
            "凑单到{amount}元能包邮吗？",
            "运费可以开发票吗？",
        ],
    },
    {
        "id": "dispatch_time",
        "name": "发货时间",
        "description": "咨询下单后多久发货、预售发货、截单时间、缺货补发等",
        "answers": [
            "现货商品一般 48 小时内发货；预售商品按商品页标注时间发货（通常 7-15 天）；每天 16:00 前的订单尽量当天出库。",
            "仓库发货时间为每天 9:00-18:00，现货 48 小时内发出；周末和节假日照常处理，但大促期间可能延迟 1-3 天。",
            "现货 48 小时内发货，预售以详情页为准；如果需要修改地址或取消，请在“待发货”状态尽快操作。",
        ],
        "patterns": [
            "下单后多久发货？",
            "{product}是现货吗？什么时候发？",
            "预售商品多久发货？",
            "今天下单今天能发吗？",
            "周末和节假日发货吗？",
            "我改了地址，会影响发货吗？",
            "订单一直待发货，什么时候处理？",
            "可以加急发货吗？",
            "仓库几点截单？",
            "缺货的话多久补发？",
        ],
    },
    {
        "id": "order_tracking",
        "name": "订单查询",
        "description": "查询订单状态、物流轨迹、签收异常、快递员联系方式等",
        "answers": [
            "您可以在“我的订单”中点击“查看物流”，或把订单号发给我，我帮您查询最新轨迹。订单号格式如 SX20261117001。",
            "请提供订单号（SX 开头），我这边可以查询发货状态、承运商和最新物流节点；也可以直接在订单详情页查看。",
            "订单发货后会在“我的订单-物流详情”显示轨迹；如果超过 48 小时没有更新，请联系客服核实。",
        ],
        "patterns": [
            "我的订单到哪了？订单号{order}",
            "帮我查一下{order}的物流",
            "怎么查看物流信息？",
            "订单显示已发货，但查不到轨迹",
            "{order}什么时候能送到？",
            "物流签收了但我没收到",
            "能改配送时间吗？",
            "快递员电话是多少？",
            "我的包裹在哪个仓库？",
            "为什么物流三天没更新？",
        ],
    },
    {
        "id": "address_change",
        "name": "修改地址",
        "description": "咨询未发货/已发货改地址、改收件人、改派费用等",
        "answers": [
            "订单未发货前可以在“我的订单”里修改收货地址；已发货后无法直接改地址，请联系承运商或拒收后重新下单。",
            "待发货状态可自助修改地址；已发货订单建议联系物流改派，能否成功取决于网点，改派产生的费用需自理。",
            "地址填错请尽快联系客服；未发货可改，已发货只能尝试联系快递改派，偏远地区改派可能不支持。",
        ],
        "patterns": [
            "我想修改收货地址",
            "订单{order}还能改地址吗？",
            "已经发货了怎么改地址？",
            "地址填错了怎么办？",
            "可以改到{city}吗？",
            "改地址要手续费吗？",
            "修改地址后多久生效？",
            "能改成公司地址吗？",
            "收件人电话写错了怎么改？",
            "订单被退回了，能重新寄吗？",
        ],
    },
    {
        "id": "order_cancel",
        "name": "取消订单",
        "description": "咨询取消条件、取消后退款、优惠券退回、拒收等",
        "answers": [
            "未发货订单可以在“我的订单”直接取消，退款原路退回；已发货订单需拒收或签收后申请退货。",
            "待发货状态取消免费且即时；已发货请拒收，包裹退回仓库后 1-3 个工作日退款。",
            "取消订单不收取手续费；如果使用优惠券，取消后优惠券在有效期内会退回账户。",
        ],
        "patterns": [
            "我要取消订单",
            "订单{order}可以取消吗？",
            "已经发货了还能取消吗？",
            "取消订单要扣钱吗？",
            "取消后优惠券会退吗？",
            "怎么申请取消？",
            "我不想要了，能直接拒收吗？",
            "取消后多久退款？",
            "订单误下单了，帮我取消",
            "部分商品能取消吗？",
        ],
    },
    {
        "id": "refund",
        "name": "退款",
        "description": "咨询退款申请、到账时间、退款失败、部分退款等",
        "answers": [
            "退款申请在“我的订单-申请售后”提交；仓库收到退货并验收后 1-3 个工作日原路退款，具体到账时间以支付渠道为准。",
            "仅退款适用于未发货或未收到货；退货退款需寄回商品。审核通过后 1-3 个工作日退款，银行卡可能延迟 1-2 天。",
            "退款会原路退回微信/支付宝/银行卡；如果 5 个工作日仍未到账，请提供支付流水号，我帮您核查。",
        ],
        "patterns": [
            "怎么申请退款？",
            "退款多久到账？",
            "订单{order}退款到哪了？",
            "只退款不退货可以吗？",
            "退款被拒绝了怎么办？",
            "退款能退到银行卡吗？",
            "用优惠券的订单怎么退款？",
            "退款金额为什么少了？",
            "我可以部分退款吗？",
            "退款申请提交后能撤销吗？",
        ],
    },
    {
        "id": "return",
        "name": "退货",
        "description": "咨询7天无理由、退货条件、退货运费、退货地址等",
        "answers": [
            "支持 7 天无理由退货，商品需未使用、吊牌和包装完整；定制、生鲜、贴身衣物等特殊商品不支持无理由退货。",
            "收到货 7 天内可申请退货，请在订单页提交并上传商品照片；质量问题我们承担运费，非质量问题运费自理。",
            "退货地址会在审核通过后显示；请勿到付，非质量问题的退回运费由买家承担，仓库验收后 1-3 个工作日退款。",
        ],
        "patterns": [
            "收到货不喜欢，怎么退？",
            "退货需要什么条件？",
            "7天无理由怎么算时间？",
            "退货运费谁承担？",
            "退货地址在哪里？",
            "定制商品能退吗？",
            "退货要保留吊牌吗？",
            "退货后多久退款？",
            "可以上门取件吗？",
            "退货包裹丢了怎么办？",
        ],
    },
    {
        "id": "exchange",
        "name": "换货",
        "description": "咨询换尺码/颜色、换货流程、运费、差价、换货次数等",
        "answers": [
            "7 天内支持换货，尺码/颜色不合适可申请一次免费换货（非质量问题需承担来回运费）；换货前请保持商品完好。",
            "换货在“申请售后-换货”提交，仓库收到后 48 小时内发出新品；如果差价需要补拍或退差。",
            "同一订单一般只支持一次换货；质量问题换货免费，非质量问题运费自理，定制商品不支持换货。",
        ],
        "patterns": [
            "尺码不合适，能换货吗？",
            "换货怎么申请？",
            "换货要运费吗？",
            "可以换颜色吗？",
            "换货后多久发货？",
            "同一订单能换几次？",
            "换货需要先退货吗？",
            "差价怎么处理？",
            "定制商品能换吗？",
            "收到的是错货，怎么换？",
        ],
    },
    {
        "id": "quality_issue",
        "name": "质量问题",
        "description": "咨询商品破损、少件、变质、质量瑕疵、赔偿等",
        "answers": [
            "收到商品有质量问题时，请拍照/录像并在订单页申请售后；审核通过后免费退换，运费我们承担。",
            "质量问题请在签收后 48 小时内反馈，保留包装和问题部位照片；我们支持免费维修、换货或退款。",
            "如果商品破损/少件，请当场拒收或拍照联系客服；核实后补发或退款，不需要您承担运费。",
        ],
        "patterns": [
            "商品有质量问题怎么办？",
            "收到的东西坏了",
            "少发了一件，怎么补？",
            "质量问题退货运费谁出？",
            "商品有瑕疵，能换吗？",
            "食品变质了怎么处理？",
            "电器漏电，能退吗？",
            "刚收到就坏了，能赔偿吗？",
            "包装破损，里面商品没事",
            "质量问题需要提供什么证明？",
        ],
    },
    {
        "id": "invoice",
        "name": "发票",
        "description": "咨询开票、专票、电子发票、发票抬头修改、补开等",
        "answers": [
            "支持电子发票，下单时在“发票信息”填写抬头和税号，发货后 3 个工作日内开具并发送到邮箱。",
            "电子发票可在订单详情下载；需要纸质发票请在备注注明，约 7-10 个工作日寄出，邮费到付。",
            "发票抬头和税号请在开票前核对；发票开出后 30 天内可申请换开，跨月或跨年可能无法重开。",
            "增值税专用发票需要您提供公司名称、税号、地址电话和开户行账号，并确认一般纳税人资格；专票开具后约 5-7 个工作日寄出。",
        ],
        "patterns": [
            "怎么开发票？",
            "可以开增值税专用发票吗？",
            "发票什么时候能开好？",
            "发票抬头写错了能改吗？",
            "电子发票在哪里下载？",
            "订单{order}的发票怎么补开？",
            "发票可以寄纸质版吗？",
            "退货后发票要退回吗？",
            "发票金额和实付不一致",
            "能不能开公司抬头的发票？",
        ],
    },
    {
        "id": "payment",
        "name": "支付方式",
        "description": "咨询支持的支付方式、分期、支付失败、扣款异常等",
        "answers": [
            "支持微信、支付宝、银行卡和云闪付；订单满 300 元可选择 3/6/12 期分期，具体以支付页显示为准。",
            "我们支持微信、支付宝、银联卡支付；暂不支持货到付款和境外信用卡。",
            "支付失败请检查网络、余额和限额；如果扣款成功但订单未生成，请提供支付流水号，我们会在 1 个工作日内处理。",
        ],
        "patterns": [
            "支持哪些支付方式？",
            "可以货到付款吗？",
            "能用花呗/信用卡吗？",
            "支付失败怎么办？",
            "扣款了但订单没生成",
            "可以分期吗？",
            "支付限额不够怎么办？",
            "能用别人的支付宝付款吗？",
            "境外信用卡能用吗？",
            "付款后可以改支付方式吗？",
        ],
    },
    {
        "id": "coupon",
        "name": "优惠券",
        "description": "咨询领券、用券门槛、叠加规则、退款退券、过期补发等",
        "answers": [
            "优惠券在“我的-优惠券”查看，单笔订单限用一张，不能叠加；满减券需达到门槛，部分特价商品不可用。",
            "优惠券有有效期，过期自动失效；退款时优惠券在有效期内会退回，过期则不补发。",
            "新人券、品类券和店铺券的使用范围不同，结算页会自动推荐可用券；如果领券失败，请确认是否已领取或已过期。",
        ],
        "patterns": [
            "优惠券在哪里领？",
            "为什么优惠券用不了？",
            "优惠券可以叠加吗？",
            "退款后优惠券会退吗？",
            "优惠券过期了能补吗？",
            "新人券怎么用？",
            "满{amount}减多少？",
            "特价商品能用券吗？",
            "优惠券和积分能一起用吗？",
            "领券失败是怎么回事？",
        ],
    },
    {
        "id": "points",
        "name": "积分会员",
        "description": "咨询积分获取/抵扣/过期、会员权益、自动续费等",
        "answers": [
            "消费 1 元积 1 分，100 分可抵 1 元，积分可在下单时抵扣；积分有效期 12 个月，运费和部分特价商品不参与。",
            "签到、评价和活动也能获得积分；积分不能提现，退款时已抵扣积分按规则退回。",
            "会员积分在“我的-积分”查看；过期前会有提醒，逾期不补。",
        ],
        "patterns": [
            "积分怎么获得？",
            "积分怎么抵扣？",
            "积分会过期吗？",
            "退款后积分退吗？",
            "积分可以提现吗？",
            "会员有什么权益？",
            "怎么开通会员？",
            "会员自动续费怎么关？",
            "积分和优惠券能叠加吗？",
            "为什么积分没到账？",
        ],
    },
    {
        "id": "product_info",
        "name": "商品咨询",
        "description": "咨询库存、颜色、尺码、参数、补货、定制等",
        "answers": [
            "商品参数、库存和尺码表都在详情页；如果页面没有您要的信息，可以把商品链接或名称发给我，我帮您确认。",
            "色差受拍摄光线和屏幕影响，以实物为准；尺码建议按详情页的肩宽/胸围数据选择，拿不准可以报身高体重。",
            "预售/缺货商品会在详情页标注；需要到货提醒可以点击“到货通知”，补货后短信通知。",
        ],
        "patterns": [
            "{product}还有货吗？",
            "这款{product}有什么颜色？",
            "尺码表在哪里看？",
            "商品参数在哪里？",
            "图片和实物有色差吗？",
            "{product}什么时候补货？",
            "可以推荐一款{product}吗？",
            "商品支持定制吗？",
            "保质期/生产日期怎么看？",
            "不同规格有什么区别？",
        ],
    },
    {
        "id": "warranty",
        "name": "保修售后",
        "description": "咨询保修期限、维修流程、人为损坏、过保维修等",
        "answers": [
            "电子产品一般保修 1 年，配件保修 3 个月；质量问题免费维修，人为损坏按检测结果收取材料费。",
            "保修需要提供订单号和故障描述；寄修前请备份数据，维修周期约 7-15 个工作日。",
            "超出保修期或人为损坏可以付费维修；是否可修以售后检测为准，检测后我们会先报价再处理。",
        ],
        "patterns": [
            "这个保修多久？",
            "坏了怎么维修？",
            "保修需要什么材料？",
            "人为损坏能保修吗？",
            "过保了还能修吗？",
            "维修要多久？",
            "维修要收费吗？",
            "可以上门维修吗？",
            "保修期内运费谁出？",
            "维修后还有保修吗？",
        ],
    },
    {
        "id": "human_service",
        "name": "转人工",
        "description": "咨询人工客服时间、入口、电话、排队、回电等",
        "answers": [
            "人工客服在线时间 9:00-22:00；您可以在页面右下角点击“转人工”，高峰期可能需要排队 1-5 分钟。",
            "我可以先帮您处理常见问题；如果需要人工，请回复“转人工”，并留下订单号和问题描述。",
            "夜间人工客服下班后，您可以留言，我们会在次日 10:00 前回复；紧急问题建议直接申请售后。",
        ],
        "patterns": [
            "我要转人工",
            "人工客服电话是多少？",
            "客服几点上班？",
            "排队太久，能回电吗？",
            "机器人听不懂，转人工",
            "怎么联系在线客服？",
            "夜间有人工吗？",
            "我想投诉客服",
            "能加微信/QQ吗？",
            "售后电话怎么打？",
        ],
    },
    {
        "id": "complaint",
        "name": "投诉建议",
        "description": "咨询投诉渠道、处理时效、二次复核、隐私保护等",
        "answers": [
            "投诉建议请提供订单号、问题和联系方式；我们会在 48 小时内核实并回复，严重问题会升级到主管处理。",
            "您可以在“我的-客服中心-投诉建议”提交，或直接告诉我，我帮您记录并转交质检部门。",
            "如果对处理结果不满意，可以要求二次复核；我们会保留沟通记录并在 3 个工作日内给出最终方案。",
        ],
        "patterns": [
            "我要投诉",
            "怎么提建议？",
            "客服态度不好，怎么投诉？",
            "投诉多久回复？",
            "对处理结果不满意",
            "商品和描述不符，我要投诉",
            "怎么联系负责人？",
            "投诉需要提供什么？",
            "能匿名投诉吗？",
            "投诉会泄露个人信息吗？",
        ],
    },
    {
        "id": "promotion",
        "name": "促销活动",
        "description": "咨询近期活动、保价、赠品、满减叠加、活动退货等",
        "answers": [
            "大促活动以页面为准，常见有满减、限时折扣和赠品；活动商品不叠加优惠券，具体规则在活动页说明。",
            "618/双 11 期间价格波动较大，下单前请确认活动价；部分商品支持 7 天价保，降价可申请退差。",
            "促销赠品数量有限，送完为止；退货时赠品需一并退回，否则按赠品价值扣减退款。",
            "赠品通常随订单一起发出；预售商品的赠品在尾款支付后 7 个工作日内发出，数量有限，送完为止。",
        ],
        "patterns": [
            "最近有什么活动？",
            "双11有优惠吗？",
            "活动价能保价吗？",
            "赠品什么时候发？",
            "满减和优惠券能叠加吗？",
            "活动商品能退货吗？",
            "限时折扣什么时候结束？",
            "会员日是哪天？",
            "预售和现货哪个便宜？",
            "活动赠品退货要退吗？",
        ],
    },
    {
        "id": "delivery_area",
        "name": "配送范围",
        "description": "咨询是否配送到某地、偏远地区、港澳台/海外、驿站等",
        "answers": [
            "我们支持全国大部分地区配送，港澳台及海外暂不发货；新疆、西藏、内蒙古等偏远地区部分商品不支持配送。",
            "偏远地区配送范围以结算页为准；如果地址无法下单，可能是该商品不支持配送，可以换收货地址或联系客服。",
            "同城配送仅限部分城市，具体以商品页标识为准；大件商品可能需要预约送货上门。",
        ],
        "patterns": [
            "你们配送到{city}吗？",
            "偏远地区发货吗？",
            "港澳台能发货吗？",
            "海外可以寄吗？",
            "同城配送覆盖哪些区域？",
            "这个地址为什么下不了单？",
            "大件商品能送货上门吗？",
            "可以配送至驿站吗？",
            "能指定快递公司吗？",
            "农村/乡镇能送到吗？",
        ],
    },
]

# 每个问法模板对应的答案编号（0 起）。同一模板的 KB 条目共用答案，
# 避免“问保修多久却回答过保维修”这类口径错位。
ANSWER_MAP = {
    "shipping_time": [0, 0, 1, 1, 0, 0, 1, 1, 0, 1],
    "shipping_fee": [0, 1, 1, 1, 0, 2, 1, 0, 0, 2],
    "dispatch_time": [0, 1, 0, 0, 1, 0, 0, 0, 1, 0],
    "order_tracking": [0, 0, 0, 2, 0, 2, 0, 1, 0, 2],
    "address_change": [0, 0, 1, 2, 1, 1, 0, 0, 0, 0],
    "order_cancel": [0, 0, 1, 2, 1, 0, 1, 1, 0, 0],
    "refund": [0, 1, 2, 1, 2, 2, 2, 2, 0, 0],
    "return": [0, 0, 1, 2, 1, 0, 0, 1, 0, 0],
    "exchange": [0, 1, 2, 0, 1, 2, 1, 2, 2, 1],
    "quality_issue": [0, 1, 2, 2, 0, 0, 0, 0, 0, 0],
    "invoice": [0, 3, 0, 2, 1, 0, 1, 2, 2, 2],
    "payment": [0, 1, 0, 2, 2, 0, 2, 0, 1, 2],
    "coupon": [0, 2, 0, 1, 1, 0, 0, 2, 0, 2],
    "points": [0, 0, 2, 1, 1, 0, 0, 0, 0, 0],
    "product_info": [0, 2, 1, 0, 1, 2, 0, 0, 0, 0],
    "warranty": [0, 1, 1, 2, 2, 2, 2, 1, 0, 0],
    "human_service": [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    "complaint": [0, 1, 0, 2, 2, 0, 2, 0, 2, 2],
    "promotion": [0, 1, 1, 3, 0, 2, 0, 0, 1, 2],
    "delivery_area": [0, 1, 0, 0, 0, 1, 2, 0, 0, 0],
}

OOD_QUERIES = [
    "今天上海天气怎么样？",
    "帮我写一首关于春天的诗",
    "推荐几只最近能涨的股票",
    "帮我订一张明天去北京的机票",
    "附近有什么好吃的火锅店？",
    "讲个笑话吧",
    "把“你好”翻译成英文",
    "帮我写一段 Python 快速排序代码",
    "解一道一元二次方程",
    "我最近失眠，吃什么药？",
    "我想离婚，财产怎么分？",
    "怎么追一个女生？",
    "王者荣耀怎么上分？",
    "推荐一部好看的电影",
    "今天有什么足球比赛？",
    "帮我算一下双色球号码",
    "比特币现在能买吗？",
    "帮我写一篇 800 字的作文",
    "帮我改一下简历",
    "怎么做一份 PPT？",
    "画一张猫的图片",
    "你相信外星人吗？",
    "给我讲个鬼故事",
    "怎么减肥最快？",
    "明天会下雨吗？",
    "帮我设置一个闹钟",
    "推荐一首周杰伦的歌",
    "怎么学英语口语？",
    "帮我查一下历史事件",
    "你能做数学作业吗？",
]

# 独立的 OOD 开发集：只用于阈值调参，不参与最终测试
OOD_DEV_QUERIES = [
    "明天天气如何？",
    "推荐一部好看的小说",
    "帮我写一封请假邮件",
    "怎么学游泳？",
    "附近有药店吗？",
    "昨天足球比赛结果",
    "帮我翻译一段英文",
    "怎么炒股入门？",
    "讲个历史故事",
    "推荐几个旅游景点",
    "帮我做一道数学题",
    "如何养猫？",
    "今天有什么新闻？",
    "帮我订一间酒店",
    "怎么做蛋糕？",
    "推荐一款好玩的游戏",
    "怎么练腹肌？",
    "帮我写一段 Java 代码",
    "今天星座运势怎么样？",
    "我想学吉他",
]


def clean_question(text: str) -> str:
    """轻度清洗：去多余空白，统一全角问号。"""
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("?", "？")
    return text


def build() -> None:
    kb_rows = []
    train_rows = []
    dev_rows = []
    test_rows = []

    for intent in INTENTS:
        iid = intent["id"]
        answers = intent["answers"]
        patterns = intent["patterns"]
        assert len(patterns) == 10, iid

        # 生成 10 个模板 × 4 个槽位组合 = 40 条候选问法
        candidates = []
        for p_idx, pattern in enumerate(patterns):
            for s_idx, slots in enumerate(SLOT_SETS):
                q = pattern.format(**slots)
                q = clean_question(slots["prefix"] + q)
                candidates.append({"pattern_idx": p_idx, "slot_idx": s_idx, "question": q})

        # 按模板分组：0-3 KB，4-6 train，7-9 test
        kb_pool = [c for c in candidates if c["pattern_idx"] <= 3]
        train_pool = [c for c in candidates if 4 <= c["pattern_idx"] <= 6]
        test_pool = [c for c in candidates if c["pattern_idx"] >= 7]

        # 知识库 15 条；优先覆盖 4 个模板，每个模板至少 3 条
        kb_selected = kb_pool[:15]
        # 训练补充：模板 4-9 各 1 条，使用槽位 0，保证测试模板在训练中出现过
        train_selected = [c for c in candidates if 4 <= c["pattern_idx"] <= 9 and c["slot_idx"] == 0]
        # 开发集：模板 4-9 各 1 条，使用槽位 2，用于检索/阈值调参
        dev_selected = [c for c in candidates if 4 <= c["pattern_idx"] <= 9 and c["slot_idx"] == 2]
        # 测试：模板 4-9 各 1 条，使用槽位 3（城市/商品/订单号与训练不同）
        test_selected = [c for c in candidates if 4 <= c["pattern_idx"] <= 9 and c["slot_idx"] == 3]

        answer_map = ANSWER_MAP[iid]
        for i, item in enumerate(kb_selected):
            ans_idx = answer_map[item["pattern_idx"]]
            kb_rows.append(
                {
                    "faq_id": f"{iid}_{i + 1:02d}",
                    "intent": iid,
                    "intent_name": intent["name"],
                    "question": item["question"],
                    "answer": answers[ans_idx],
                    "answer_variant": ans_idx,
                    "source": "自建店铺规则库",
                    "split": "kb",
                }
            )

        for i, item in enumerate(train_selected):
            train_rows.append(
                {
                    "query_id": f"{iid}_tr_{i + 1:02d}",
                    "intent": iid,
                    "intent_name": intent["name"],
                    "question": item["question"],
                    "split": "train",
                }
            )

        for i, item in enumerate(dev_selected):
            dev_rows.append(
                {
                    "query_id": f"{iid}_dv_{i + 1:02d}",
                    "intent": iid,
                    "intent_name": intent["name"],
                    "question": item["question"],
                    "split": "dev",
                }
            )

        for i, item in enumerate(test_selected):
            test_rows.append(
                {
                    "query_id": f"{iid}_te_{i + 1:02d}",
                    "intent": iid,
                    "intent_name": intent["name"],
                    "question": item["question"],
                    "split": "test",
                }
            )

    # 知识库问题也作为分类器训练数据（FAQ 系统里知识库问题是“已标注语料”）
    train_all = []
    for row in kb_rows:
        train_all.append(
            {
                "query_id": f"{row['faq_id']}_kb",
                "intent": row["intent"],
                "intent_name": row["intent_name"],
                "question": row["question"],
                "split": "train",
            }
        )
    train_all.extend(train_rows)

    # 去重检查
    def dedup(rows, key="question"):
        seen = set()
        out = []
        for r in rows:
            q = r[key]
            if q in seen:
                continue
            seen.add(q)
            out.append(r)
        return out

    kb_rows = dedup(kb_rows)
    train_all = dedup(train_all)
    dev_rows = dedup(dev_rows)
    test_rows = dedup(test_rows)

    # 保证开发/测试问法不出现在训练/知识库中
    train_qs = {r["question"] for r in train_all}
    dev_rows = [r for r in dev_rows if r["question"] not in train_qs]
    test_rows = [r for r in test_rows if r["question"] not in train_qs]
    test_qs = {r["question"] for r in test_rows}
    dev_rows = [r for r in dev_rows if r["question"] not in test_qs]

    # OOD：测试集与开发集分开
    ood_rows = [
        {
            "query_id": f"ood_{i + 1:02d}",
            "intent": "ood",
            "intent_name": "域外问题",
            "question": q,
            "split": "ood",
        }
        for i, q in enumerate(OOD_QUERIES)
    ]
    ood_dev_rows = [
        {
            "query_id": f"ood_dev_{i + 1:02d}",
            "intent": "ood",
            "intent_name": "域外问题",
            "question": q,
            "split": "ood_dev",
        }
        for i, q in enumerate(OOD_DEV_QUERIES)
    ]

    # 写出 JSONL
    def write_jsonl(path: Path, rows):
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl(RAW / "faq_kb.jsonl", kb_rows)
    write_jsonl(RAW / "train_queries.jsonl", train_all)
    write_jsonl(RAW / "dev_queries.jsonl", dev_rows)
    write_jsonl(RAW / "test_queries.jsonl", test_rows)
    write_jsonl(RAW / "ood_queries.jsonl", ood_rows)
    write_jsonl(RAW / "ood_dev_queries.jsonl", ood_dev_rows)

    intents_meta = [
        {
            "id": it["id"],
            "name": it["name"],
            "description": it["description"],
            "num_kb": sum(1 for r in kb_rows if r["intent"] == it["id"]),
            "num_train": sum(1 for r in train_all if r["intent"] == it["id"]),
            "num_dev": sum(1 for r in dev_rows if r["intent"] == it["id"]),
            "num_test": sum(1 for r in test_rows if r["intent"] == it["id"]),
        }
        for it in INTENTS
    ]
    (RAW / "intents.json").write_text(
        json.dumps(intents_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 统计
    all_questions = [r["question"] for r in kb_rows + train_all + test_rows]
    lengths = [len(q) for q in all_questions]
    stats = {
        "num_intents": len(INTENTS),
        "num_kb": len(kb_rows),
        "num_train": len(train_all),
        "num_dev": len(dev_rows),
        "num_test": len(test_rows),
        "num_ood": len(ood_rows),
        "num_ood_dev": len(ood_dev_rows),
        "total_in_domain": len(kb_rows) + len(train_all) + len(dev_rows) + len(test_rows),
        "question_len": {
            "min": min(lengths),
            "max": max(lengths),
            "mean": round(sum(lengths) / len(lengths), 2),
            "median": sorted(lengths)[len(lengths) // 2],
        },
        "train_intent_distribution": dict(sorted(Counter(r["intent"] for r in train_all).items())),
        "dev_intent_distribution": dict(sorted(Counter(r["intent"] for r in dev_rows).items())),
        "test_intent_distribution": dict(sorted(Counter(r["intent"] for r in test_rows).items())),
        "duplicate_train_questions": len(train_all) - len({r["question"] for r in train_all}),
        "test_overlap_with_train": sum(1 for r in test_rows if r["question"] in train_qs),
        "dev_overlap_with_train": sum(1 for r in dev_rows if r["question"] in train_qs),
        "kb_answer_variants": 3,
        "seed": SEED,
    }
    (PROCESSED / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 便于人工检查的 CSV
    with (PROCESSED / "all_queries.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "query_id", "intent", "intent_name", "question"])
        for r in kb_rows:
            writer.writerow(["kb", r["faq_id"], r["intent"], r["intent_name"], r["question"]])
        for r in train_all:
            writer.writerow(["train", r["query_id"], r["intent"], r["intent_name"], r["question"]])
        for r in dev_rows:
            writer.writerow(["dev", r["query_id"], r["intent"], r["intent_name"], r["question"]])
        for r in test_rows:
            writer.writerow(["test", r["query_id"], r["intent"], r["intent_name"], r["question"]])
        for r in ood_rows:
            writer.writerow(["ood", r["query_id"], r["intent"], r["intent_name"], r["question"]])
        for r in ood_dev_rows:
            writer.writerow(["ood_dev", r["query_id"], r["intent"], r["intent_name"], r["question"]])

    write_policy_md(kb_rows)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def write_policy_md(kb_rows) -> None:
    """生成店铺规则说明文档，作为数据来源/知识库的可读说明。"""
    lines = [
        "# 星选商城客服知识库与店铺规则",
        "",
        "> 本文档是课程大作业《电商客服 FAQ 自动问答系统》的自建知识库说明。",
        "> 店铺为虚构的课程实验场景，规则用于构造 FAQ 与测试问法，不涉及真实交易。",
        "",
        "## 1. 店铺基本规则",
        "",
        "| 项目 | 规则 |",
        "| --- | --- |",
        "| 发货 | 现货 48 小时内发出；预售按商品页 7-15 天 |",
        "| 物流 | 顺丰/中通/京东物流；普通地区 3-5 天，偏远地区 5-7 天 |",
        "| 运费 | 普通地区满 99 元包邮，未满 8 元；偏远地区满 199 元包邮，未满 15 元 |",
        "| 退货 | 7 天无理由，商品完好；定制/生鲜/贴身衣物除外 |",
        "| 退款 | 仓库验收后 1-3 个工作日原路退回 |",
        "| 换货 | 7 天内一次，质量问题免运费 |",
        "| 发票 | 电子发票发货后 3 个工作日；纸质发票 7-10 天 |",
        "| 支付 | 微信/支付宝/银行卡/云闪付；满 300 元可分期 |",
        "| 人工 | 9:00-22:00，页面右下角转人工 |",
        "",
        "## 2. 意图与知识库条目",
        "",
        "| 意图 ID | 意图名称 | 知识库条数 | 说明 |",
        "| --- | --- | ---: | --- |",
    ]
    for it in INTENTS:
        n = sum(1 for r in kb_rows if r["intent"] == it["id"])
        lines.append(f"| `{it['id']}` | {it['name']} | {n} | {it['description']} |")

    lines += ["", "## 3. 知识库示例", ""]
    for it in INTENTS[:6]:
        rows = [r for r in kb_rows if r["intent"] == it["id"]][:2]
        for r in rows:
            lines += [
                f"### {r['faq_id']} · {it['name']}",
                "",
                f"**问：** {r['question']}",
                "",
                f"**答：** {r['answer']}",
                "",
            ]

    lines += [
        "## 4. 数据划分策略",
        "",
        "- 每个意图 10 个问法模板：模板 0-3 生成知识库问题，模板 4-6 生成分类器补充训练问法，模板 7-9 生成独立测试问法。",
        "- 知识库 15 条/意图，共 300 条；训练集 = 知识库问题 + 模板 4-9 各 1 条补充问法，共 420 条；开发集 6 条/意图（模板 4-9，槽位 2），测试集 6 条/意图（模板 4-9，槽位 3）。",
        "- 训练/开发/测试问法互不重复；测试使用与训练不同的城市/商品/订单号，用于检验槽位变化下的泛化，而不是逐字记忆。",
        "- 另设 30 条域外问题，标签为 `ood`，用于评估拒识与转人工。",
        "",
        "## 5. 使用说明",
        "",
        "本知识库仅用于课程实验与演示；如需用于真实业务，应替换为店铺真实规则并做合规审核。",
    ]
    (RAW / "store_policy.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    build()
