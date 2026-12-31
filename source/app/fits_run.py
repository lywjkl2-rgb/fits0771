"""끝까지 자동: 전투 밖에서 지도의 길, 이벤트, 상점, 의무실, 카드 강화와 제거, 보상을 AI가 고른다.

게임 화면을 읽고 단추를 누르는 일은 모드(RunPilot.cs)가 하고, 여기서는 무엇을 누를지만 정한다.
길은 이번 막의 끝까지 갈 수 있는 모든 길을 어림해 비교한다. 덱 점수 모델로 스테이지마다 이길 가능성과 잃을 체력을 어림하고,
상점과 의무실에서 할 일, 보상까지 더한다. 이벤트와 상점의 선택도 "고른 뒤의 상태에서 가장 좋은 길의 값"으로 비교한다.
값의 단위는 이길 가능성의 로그다. 생존이 먼저이고, 덱이 좋아지는 정도(점수)는 남은 전투 수를 곱해 같은 단위로 바꾼다.
"""
import json
import math
import urllib.parse

ACTS = {"Bikers": 0, "Prisoners": 1, "Ninjas": 2, "Gangsters": 3, "Final": 4}
FIGHTS_PER_ACT = 7
# 덱 점수 모델은 미리 두어 보지 않는 AI로 학습해 실제보다 비관적이다. 실제 전투 71판(승 68)에 맞춘 값은 1.5와 0.27인데, 생존이 먼저라 조금 비관적으로 둔다.
LOGIT_SHIFT, LOSS_SHARE = 1.0, 0.4
POINT = 0.005            # 점수 1점이 전투 한 판의 값에 주는 변화
MONEY = 0.025            # 돈이 없을 때 돈 1의 값 (점). 상점에서 강화 한 번(60 정도)이 2~3점
SPEND_PER_ACT = 350      # 막 하나에서 상점과 의무실에 쓸 만한 돈. 남은 막에서 쓸 돈보다 많이 가지고 있으면 돈의 값은 0에 가까워진다
SIDE_GOAL = 0.6          # 부가목표를 이룰 가능성
DEATH = -30.0
MIN_GAIN = 0.004         # 이보다 이득이 작으면 돈을 쓰지 않는다
MAX_REPEAT, MAX_SAME_SCREEN = 2, 40

# 모델이 모르는 강화(능력)의 점수. 모델이 아는 강화의 평균(힘 6, 반응력 11, 모멘텀 4~7)에 맞춰 사람이 정했다.
ENHANCEMENTS = {"steel_body": 4, "fast_heal": 7, "extra_healing": 2, "extra_reward": 2, "extra_currency": 1, "emergency_move": 1.5,
                "increase_max_combo": 0.5, "versatility": 3, "fast_learner": 1, "apprenticeship": 4, "first_turn_redraw": 0.5,
                "skip_for_currency": 1, "skip_for_health": 3, "reduce_removal_cost": 1.5, "cash_per_kill": 1.5, "bleeding": -5}
INJURIES = ("fractured_leg", "broken_rib", "fractured_arm", "bleeding")
RANDOM_ENHANCEMENT, RANDOM_INJURY, RANDOM_CARD, PICKED_CARD, BETTER_CARD, PICKED_ENHANCEMENT = 3.5, -7.0, -0.5, 1.5, 3.0, 8.0
ENERGY, COMBO, MAX_HP = 6.0, 0.1, 0.3      # 최대 모멘텀 1, 최대 콤보 1, 최대 체력 1의 점수
UNKNOWN_CARD = -1.0      # AI가 쓰지 못하는 카드
# 이벤트 전투를 이겼을 때의 보상 (점)과 돈
EVENT_FIGHTS = {"alleyway": (0, 120), "hotelroom": (3, 0), "bar": (1.5, 0), "casino": (0, 200), "barexterior": (1.5, 0), "subway": (3, 0),
                "subwayplatform": (3, 0), "cell2": (1.5, 0), "prison": (0.2, 0), "hotelroom2": (3, 0), "boxingring": (6, 0),
                "doppelganger": (3, 0), "horoscope": (1.5, 0), "liftambush": (1.5, 0)}
# 이벤트마다 (먼저 다른 일이 있어야 나오는지, 선택지[결과[가능성, [[종류, 값, 이름]]]]). 결과 종류는 effect()에 있다.
EVENTS = {
    "HoodedFigure": (0, [[[1,[[2,0,"Alleyway"]]]],[[1,[[1,50,""]]]]]),
    "InformantInfo": (0, [[[1,[[1,-50,""]]],[1,[[11,0,""]]]],[[1,[[1,25,""]]]]]),
    "USBStick": (0, [[[1,[[1,50,""]]]],[[6,[[8,0,""]]],[4,[[2,0,"HotelRoom"]]]],[[0,[]]]]),
    "FightClub": (0, [[[3,[[1,50,""]]],[1,[[12,0,""]]]],[[1,[[4,10,""]]]],[[1,[[2,0,"BoxingRing"]]]]]),
    "BoxingGym": (0, [[[1,[[8,0,""],[1,-50,""]]]],[[1,[[10,0,""],[1,-50,""]]]],[[0,[]]]]),
    "SafeHouse": (0, [[[2,[[11,0,""]]],[1,[[12,0,""]]]],[[0,[]]]]),
    "OldContact": (0, [[[1,[[1,-50,""],[7,0,"OLDCONTACT2"]]]],[[0,[]]]]),
    "OldContact2": (1, [[[1,[[11,0,""]]]]]),
    "BackstreetDoctor": (0, [[[1,[[4,-5,""],[10,0,""]]]],[[0,[]]]]),
    "BarFight": (0, [[[1,[[2,0,"Bar"],[7,0,"BAR2"]]]],[[0,[]]]]),
    "BarFight2": (1, [[[1,[[11,0,""]]]]]),
    "RooftopChase": (0, [[[1,[[17,0,""],[8,0,""]]]],[[1,[[4,-5,""],[16,0,""]]]],[[1,[[4,-10,""]]]]]),
    "LeftLuggage": (0, [[[1,[[4,-5,""],[6,0,"LeftLuggage2"]]]],[[0,[]]]]),
    "LeftLuggage2": (1, [[[1,[[4,-5,""],[6,0,"LeftLuggage3"]]]],[[0,[]]]]),
    "LeftLuggage3": (1, [[[1,[[4,-5,""],[11,0,""]]]],[[0,[]]]]),
    "AnnualReview": (0, [[[1,[[1,100,""]]]],[[0,[]]]]),
    "AgentDown": (0, [[[1,[[4,-10,""],[10,0,""]]]],[[0,[]]]]),
    "Dossier": (0, [[[1,[[1,-50,""]]],[1,[[1,100,""]]]],[[1,[[4,-10,""]]],[1,[[15,0,""]]]],[[0,[]]]]),
    "Casino": (1, [[[1,[[1,50,""]]],[1,[[1,-50,""]]]],[[1,[[1,-50,""]]],[1,[[1,50,""]]]],[[1,[[2,0,"Casino"]]]]]),
    "MatchBook": (0, [[],[[3,[[1,50,""]]],[1,[[2,0,"BarExterior"]]]]]),
    "Ninjas": (0, [[[1,[[2,0,"Subway"]]]],[[1,[[2,0,"SubwayPlatform"]]]]]),
    "Prison": (0, [[[1,[[1,-200,""]]]],[[1,[[2,0,"Cell2"]]]]]),
    "CloseProtection": (0, [[[2,[[1,100,""]]],[1,[[4,-5,""]]]],[[0,[]]]]),
    "LocalTraining": (0, [[[1,[[15,0,""]]]],[[1,[[10,0,""]]]]]),
    "NewTreatment": (0, [[[1,[[4,10,""],[5,4,""]]]],[[1,[[14,0,""]]]]]),
    "BombDefuse": (0, [[[66,[[1,100,""]]],[33,[[4,-10,""]]]],[[66,[[1,100,""]]],[33,[[4,-10,""]]]],[[66,[[1,100,""]]],[33,[[4,-10,""]]]],[[0,[]]]]),
    "MotorbikeChase": (0, [[[2,[[8,0,""]]],[1,[[4,-8,""]]]],[[0,[]]]]),
    "ParachuteEscape": (0, [[[1,[[12,0,""]]],[1,[[11,0,""]]]],[[0,[]]]]),
    "SharkIsland": (0, [[[4,[[4,-10,""]]],[1,[[11,0,""]]]],[[0,[]]]]),
    "MysticMeeting": (0, [[[1,[[1,-100,""],[7,0,"MYSTIC2"]]]],[[0,[]]]]),
    "MysticMeeting2": (1, [[[1,[[3,0,"dim_mak"]]]],[[0,[]]]]),
    "Sniper": (0, [[[2,[[1,50,""]]],[1,[[1,-50,""]]]],[[2,[[1,150,""]]],[1,[[1,-50,""]]]],[[0,[]]]]),
    "StakeOut": (0, [[[1,[[4,10,""],[1,-20,""]]]],[[1,[[4,-5,""],[1,50,""]]]]]),
    "LaserGrid": (0, [[[1,[[1,100,""]]],[1,[[4,-5,""]]]],[[1,[[1,100,""]]],[1,[[1,-50,""]]]],[[1,[[4,-5,""],[1,100,""]]]],[[0,[]]]]),
    "HotelAmbush": (0, [[[1,[[1,-50,""]]]],[[1,[[7,0,"HOTELAMBUSH2"]]]]]),
    "HotelAmbush2": (1, [[[1,[[2,0,"HotelRoom2"]]]]]),
    "BuildingCollapse": (0, [[[1,[[4,-10,""],[1,100,""]]]],[[1,[[4,10,""],[1,-30,""]]]],[[0,[]]]]),
    "SurpriseParty": (0, [[[1,[[4,5,""]]]],[[1,[[1,50,""]]]],[[0,[]]]]),
    "BlackmailEmail": (0, [[[1,[[1,-100,""]]]],[[0,[]]]]),
    "CarFight": (0, [[[1,[[4,-5,""]]],[1,[[8,0,""]]]],[[2,[[11,0,""]]],[1,[[12,0,""]]]],[[1,[[4,-5,""],[8,0,""]]]]]),
    "Kidnapped": (0, [[[1,[[1,-100,""],[13,0,""]]]],[[1,[[4,-10,""]]]],[[1,[[2,0,"Prison"]]]]]),
    "BonusShop": (0, [[[1,[[20,25,""]]]]]),
    "BonusMedical": (0, [[[1,[[21,25,""]]]]]),
    "Streamline": (0, [[[1,[[1,-10,""],[16,0,""]]]],[[0,[]]]]),
    "Doppelganger2": (1, [[[1,[[2,0,"Doppelganger"]]]],[[1,[[2,0,"Doppelganger"]]]]]),}


def sigmoid(x):
    return 1 / (1 + math.exp(-max(-30, min(30, x))))


class State:
    """값을 어림할 때의 상태. points는 지금 덱보다 좋아진 점수"""
    __slots__ = ("hp", "max_hp", "money", "points")

    def __init__(self, hp, max_hp, money, points=0.0):
        self.max_hp = max(1, max_hp)
        self.hp, self.money, self.points = min(hp, self.max_hp), max(0, money), points

    def plus(self, hp=0, max_hp=0, money=0, points=0.0):
        return State(self.hp + hp + max(0, max_hp), self.max_hp + max_hp, self.money + money, self.points + points)


class Plan:
    """지금 덱과 지도를 보고 값을 매긴다. 화면 하나에 한 번 만든다."""
    GRID = 16

    def __init__(self, scorer, now):
        self.s, self.now = scorer, now
        self.deck_names = list(now["deck"])
        self.deck = [n for n in map(scorer.card_number, self.deck_names) if n]
        self.owned = list(now.get("enhancements") or [])
        self.state = State(now["hp"], now["max_hp"], now["money"])
        self.nodes = now.get("nodes") or []
        missions = now.get("missions") or []
        k = now.get("mission", 0)
        self.act = ACTS.get(missions[k]["gang"], 0) if 0 <= k < len(missions) else 0
        done = sum(m["done"] and m["gang"] in ACTS for m in missions)
        self.acts_left = 0 if self.act == 4 else max(0, 3 - done)
        self.here = now.get("here", -1)
        self.starts = self._starts()
        ahead = self._reach(self.starts)
        self.stage = {n["i"]: self._stage(n) for n in self.nodes if n["type"] == "Scenario"}
        this_act = sorted({self.stage[i] for i in ahead if i in self.stage})
        self.next_act = [i for i, s in enumerate(scorer.stages) if s["act"] == self.act + 1] if self.act < 4 else []
        self.stages = this_act + self.next_act or [i for i, s in enumerate(scorer.stages) if s["act"] == self.act]
        columns = {self.nodes[i]["column"] for i in ahead if self.nodes[i]["type"] == "Scenario"}
        self.fights = max(1, len(columns) + self.acts_left * FIGHTS_PER_ACT + (4 if self.act < 4 else 0))
        self.k = POINT * self.fights
        self.table, self.cache = {}, {}
        self._fill(set(this_act) | set(self.next_act[:4]) | set(self._middle()))
        self.base = scorer.scores([self.deck], [scorer.enhancement_row(self.owned)], self.state.max_hp, self.stages)[0]
        self.hp_price = self._hp_price()
        self.shop = []
        self.event_value = 0.0

    # ---------------------------------------------------------------- 지도
    def _starts(self):
        states = self.now.get("states") or []
        if self.now["screen"] == "Map":
            return [i for i, s in enumerate(states) if s == 0]
        if 0 <= self.here < len(self.nodes):
            return list(self.nodes[self.here]["next"])
        return [i for i, s in enumerate(states) if s == 0]

    def _reach(self, starts):
        seen, todo = set(), list(starts)
        while todo:
            i = todo.pop()
            if i in seen or not 0 <= i < len(self.nodes):
                continue
            seen.add(i)
            todo += self.nodes[i]["next"]
        return seen

    def _stage(self, node):
        """지도 칸의 전투와 가장 비슷한, 모델이 아는 스테이지"""
        levels, enemies = set(node.get("levels") or []), set(node.get("enemies") or [])

        def fit(i):
            s = self.s.stages[i]
            both = len(enemies & set(s["enemies"])) / max(1, len(enemies | set(s["enemies"])))
            maps = len(levels & set(s["levels"])) / max(1, len(levels | set(s["levels"])))
            return (s["act"] == self.act) * 2 - abs(s["level"] - node.get("level", 0)) * 0.7 + both + maps
        return max(range(len(self.s.stages)), key=fit)

    def _middle(self):
        """이벤트로 생기는 전투를 어림할 스테이지"""
        return [i for i, s in enumerate(self.s.stages) if s["act"] == self.act and not s["boss"] and s["level"] in (4, 5, 6, 7, 1, 2, 3)][-3:]

    def _fill(self, stages):
        """스테이지마다 시작 체력에 따른 (이길 가능성의 로그, 잃을 체력 비율)"""
        torch, w, s = self.s.torch, self.s.w, self.s
        stages = sorted(stages)
        if not stages:
            return
        deck = self.deck[:48]
        total = s.vectors[deck].sum(0) if deck else s.vectors[0] * 0
        e = torch.cat([total / 8, total / max(1, len(deck)), torch.tensor([len(deck) / 20])])
        row = torch.tensor(s.enhancement_row([n for n in self.owned if n != "bleeding"]), dtype=torch.float32) / w["hs"]
        mhp, x = self.state.max_hp, []
        for i in stages:
            for g in range(1, self.GRID + 1):
                share = g / self.GRID
                x.append(torch.cat([e, w["stage.weight"][i], w["act.weight"][w["acts"][i]], torch.tensor([share * mhp / 40, mhp / 40, share]), row]))
        out = s._layers("body", torch.stack(x), (0, 2, 4)).tolist()
        for n, i in enumerate(stages):
            rows = []
            for g in range(1, self.GRID + 1):
                logit, left = out[n * self.GRID + g - 1][:2]
                share = g / self.GRID
                left = max(0.0, min(share, left / max(0.05, sigmoid(logit))))
                rows.append((math.log(max(0.02, sigmoid(logit + LOGIT_SHIFT))), LOSS_SHARE * (share - left)))
            for g in range(1, self.GRID):      # 체력이 많은데 더 나쁘게 나오는 잡음을 없앤다
                rows[g] = (max(rows[g][0], rows[g - 1][0]), rows[g][1])
            self.table[i] = rows

    def fight(self, stage, state):
        """(이길 가능성의 로그, 잃을 체력)"""
        rows = self.table[stage]
        full = self.state.max_hp      # 표는 지금의 최대 체력으로 만들었다. 최대 체력이 늘어도 잃는 체력은 그대로다
        x = max(1.0, min(self.GRID, self.GRID * state.hp / full))
        a = int(x) - 1
        b, t = min(a + 1, self.GRID - 1), x - int(x)
        p = rows[a][0] * (1 - t) + rows[b][0] * t
        return p, (rows[a][1] * (1 - t) + rows[b][1] * t) * full

    def _hp_price(self):
        """지금 체력 1의 값: 앞으로 만날 전투 셋의 이길 가능성에 주는 변화"""
        stages = [i for i in self.stages if i in self.table][:8]
        if not stages:
            return 0.01
        a, b = self.state.plus(hp=-4), self.state.plus(hp=4)
        gap = max(1, b.hp - max(1, a.hp))
        a.hp = max(1, a.hp)
        change = sum(self.fight(i, b)[0] - self.fight(i, a)[0] for i in stages) / len(stages)
        return max(0.002, 3 * change / gap)

    # ---------------------------------------------------------------- 덱과 강화의 점수
    def deck_points(self, decks):
        """카드 이름 목록마다 지금 덱보다 몇 점 좋은지"""
        if not decks:
            return []
        rows = [[n for n in map(self.s.card_number, d) if n] for d in decks]
        value = self.s.scores(rows, [self.s.enhancement_row(self.owned)] * len(rows), self.state.max_hp, self.stages)
        return [100 * (v - self.base) for v in value]

    def add_points(self, ids):
        known = [i for i in ids if self.s.card_number(i)]
        value = dict(zip(known, self.deck_points([self.deck_names + [i] for i in known])))
        return [value.get(i, UNKNOWN_CARD) for i in ids]

    def upgrade_points(self, pairs):
        """[(카드, 강화한 카드)] 마다의 점수"""
        decks, keep = [], []
        for n, (old, new) in enumerate(pairs):
            if old in self.deck_names and new in self.s.card:
                d = list(self.deck_names)
                d[d.index(old)] = new
                decks.append(d)
                keep.append(n)
        value = dict(zip(keep, self.deck_points(decks)))
        return [value.get(n, 0.0) for n in range(len(pairs))]

    def remove_points(self, ids):
        decks = []
        for i in ids:
            d = list(self.deck_names)
            if i in d:
                d.remove(i)
            decks.append(d)
        return self.deck_points(decks)

    def enhancement_points(self, ids):
        """강화마다 있을 때와 없을 때의 차이 (점)"""
        value, known = {}, []
        for i in ids:
            if i in ENHANCEMENTS:
                value[i] = ENHANCEMENTS[i]
            elif i in self.s.enhancement:
                known.append(i)
        if known:
            rest = [[n for n in self.owned if n != i] for i in known]
            rows = [self.s.enhancement_row(r) for r in rest] + [self.s.enhancement_row(r + [i]) for r, i in zip(rest, known)]
            v = self.s.scores([self.deck] * len(rows), rows, self.state.max_hp, self.stages)
            value.update({i: 100 * (v[len(known) + n] - v[n]) for n, i in enumerate(known)})
        return [value.get(i, 0.0) for i in ids]

    def gain_enhancement(self, ids, clashes):
        """새 강화를 얻었을 때의 이득. 부딪히는 강화는 사라지고, 자리가 없으면 가장 나쁜 것을 버린다."""
        new = self.enhancement_points(ids)
        own = dict(zip(self.owned, self.enhancement_points(self.owned)))
        gains = []
        for i, (value, clash) in enumerate(zip(new, clashes)):
            if clash in own:
                gains.append(value - own[clash])
            elif len(self.owned) >= self.now.get("max_enhancements", 99) and ids[i] != "versatility":
                gains.append(value - min([value] + [v for n, v in own.items() if n not in INJURIES]))
            else:
                gains.append(value)
        return gains

    # ---------------------------------------------------------------- 상점과 이벤트의 어림값
    def prepare_shop(self):
        """지금 덱으로 앞으로의 상점 셋에서 할 만한 일: 상점마다 [(점수, 값)]. 강화 세 번(두 배, 세 배 값)과 제거 두 번(60, 120)"""
        names = [n for n in dict.fromkeys(self.deck_names) if n + "_upgrade" in self.s.card]
        cost = dict(zip(self.deck_names, self.now.get("upgrade_costs") or []))
        ups = sorted(zip(self.upgrade_points([(n, n + "_upgrade") for n in names]), names), reverse=True)[:9]
        room = max(0, len(self.deck_names) - self.now.get("min_cards", 12))
        cuts = sorted(self.remove_points(list(dict.fromkeys(self.deck_names))), reverse=True)[:min(6, room)] if room else []
        self.shop = []
        for v in range(3):
            items = [(p, (cost.get(n) or 60) * (k + 1)) for k, (p, n) in enumerate(ups[3 * v:3 * v + 3])]
            items += [(p, 60 * (k + 1)) for k, p in enumerate(cuts[2 * v:2 * v + 2])]
            self.shop.append(sorted((i for i in items if i[0] > 0.3), key=lambda i: -i[0] / i[1]))
        self.event_value = self._events()

    def money_points(self, money):
        """이번 막이 끝난 뒤까지 남길 돈의 값 (점). 다음 막들에서 쓸 수 있는 만큼만 값이 있고, 마지막 막에는 상점이 없다."""
        most = SPEND_PER_ACT * self.acts_left
        return MONEY * most * (1 - math.exp(-money / most)) if most else 0.0

    def buy(self, state, visits, share=1.0):
        points, money = 0.0, state.money
        for p, cost in self.shop[visits] if visits < len(self.shop) else ():
            cost *= share
            if cost <= money and p > self.money_points(money) - self.money_points(money - cost):
                money -= cost
                points += p
        if money >= 90:      # 쓸 만한 카드가 있으면 한 장
            money, points = money - 70, points + 1.0
        return State(state.hp, state.max_hp, money, state.points + points)

    def heal(self, state, share=1.0):
        cost = 40
        while state.max_hp - state.hp >= 8 and state.money >= cost * share:
            state = state.plus(hp=15, money=-cost * share)
            cost += 40
        # 의무실에서 파는 능력은 지금까지 한 번도 나온 적이 없어 셈에 넣지 않는다
        cost = 65 * share
        while cost <= state.money and 4 * MAX_HP > self.money_points(state.money) - self.money_points(state.money - cost):
            state = state.plus(max_hp=4, money=-cost, points=4 * MAX_HP)
            cost += 65 * share
        return state

    def effect(self, kind, param, name):
        """이벤트 결과 하나: (체력, 최대 체력, 돈, 점수, 그 밖의 값)"""
        hp = max_hp = money = 0
        points = value = 0.0
        if kind == 1: money = param
        elif kind == 2: value, points, money = self.event_fight(name)
        elif kind == 3: points = self.add_points([name])[0]
        elif kind == 4: hp = param
        elif kind == 5: max_hp, points = param, MAX_HP * param
        elif kind == 6: value = self.event(name, State(self.state.hp, self.state.max_hp, self.state.money)) if name in EVENTS else 0.0
        elif kind == 7: points = 0.0 if name in ("DOPPELGANGER2", "HOTELAMBUSH2") else 1.5
        elif kind in (8, 26): points = RANDOM_CARD
        elif kind == 10: points = self.free("upgrade")
        elif kind == 11: points = RANDOM_ENHANCEMENT
        elif kind == 12: points = RANDOM_INJURY
        elif kind == 13: points = -sum(p for p in self.enhancement_points(self.good())) / max(1, len(self.good()))
        elif kind == 14: points = -RANDOM_INJURY * any(n in INJURIES for n in self.owned)
        elif kind == 15: points = PICKED_CARD
        elif kind == 16: points = self.free("remove")
        elif kind == 17: points = self.free("lose")
        elif kind == 18: points = COMBO * param
        elif kind == 19: points = ENERGY * param
        elif kind == 20:
            after = self.buy(self.state, 0, 1 - param / 100)
            points, money = after.points, after.money - self.state.money
        elif kind == 21:
            after = self.heal(self.state, 1 - param / 100)
            hp, points, money = after.hp - self.state.hp, after.points, after.money - self.state.money
        return hp, max_hp, money, points, value

    def good(self):
        return [n for n in self.owned if n not in INJURIES]

    def free(self, what):
        """공짜 강화, 제거의 가장 좋은 점수와 아무 카드나 잃을 때의 평균 점수. 한 번만 계산한다."""
        if what not in self.cache:
            if what == "upgrade":
                names = [n for n in dict.fromkeys(self.deck_names) if n + "_upgrade" in self.s.card]
                self.cache[what] = max(self.upgrade_points([(n, n + "_upgrade") for n in names]) or [0.0])
            else:
                values = self.remove_points(self.deck_names) or [0.0]
                self.cache["remove"], self.cache["lose"] = max(values), sum(values) / len(values)
        return self.cache[what]

    def event_fight(self, name):
        points, money = EVENT_FIGHTS.get(name.lower(), (1.0, 0))
        stages = [i for i in self._middle() if i in self.table]
        if not stages:
            return 0.0, points, money
        results = [self.fight(i, self.state) for i in stages]
        return sum(p - loss * self.hp_price for p, loss in results) / len(results), points, money

    def _apply(self, state, parts):
        """결과를 겪은 뒤의 (상태, 그 밖의 값). 돈은 0 밑으로 내려가지 않는다."""
        other = 0.0
        for kind, param, name in parts:
            hp, max_hp, money, points, value = self.effect(kind, param, name)
            state = state.plus(hp, max_hp, money, points)
            other += value
        return state, other

    def event(self, name, state):
        """이벤트 하나의 가장 좋은 선택의 어림값 (체력과 돈을 일정한 값으로 친다)"""
        best = -1e9
        for decision in EVENTS[name][1]:
            total = weight = 0.0
            for w, parts in decision:
                after, other = self._apply(state, parts)
                v = DEATH if after.hp <= 0 else (after.hp - state.hp) * self.hp_price + self.k * (after.points - state.points + self.money_points(after.money) - self.money_points(state.money)) + other
                total, weight = total + w * v, weight + w
            best = max(best, total / weight if weight else 0.0)
        return best

    def _events(self):
        values = [self.event(n, self.state) for n, (later, _) in EVENTS.items() if not later]
        return sum(values) / len(values)

    # ---------------------------------------------------------------- 길
    def after(self, state, stage=None):
        """이번 막이 끝난 뒤의 값: 다음 막 앞쪽 전투들과 남은 돈, 쌓은 점수"""
        value = self.k * (state.points + self.money_points(state.money))
        stages = [i for i in self.next_act[:4] if i in self.table]
        if stages:
            value += 3 * sum(self.fight(i, state)[0] for i in stages) / len(stages)
        return value

    def best(self, state, nodes=None, visits=0):
        """지금 상태에서 갈 수 있는 가장 좋은 길의 값"""
        if state.hp <= 0:
            return DEATH
        nodes = self.starts if nodes is None else nodes
        nodes = [i for i in nodes if 0 <= i < len(self.nodes)]
        if not nodes:
            return self.after(state)
        key = (tuple(nodes), round(state.hp), state.max_hp, round(state.money / 10), round(state.points, 1), visits)
        if key not in self.cache:
            self.cache[key] = max(self.through(i, state, visits) for i in nodes)
        return self.cache[key]

    def through(self, i, state, visits=0):
        node, value = self.nodes[i], 0.0
        kind = node["type"]
        if kind == "Scenario":
            p, loss = self.fight(self.stage[i], state)
            value += p
            state = state.plus(hp=-min(loss, state.hp - 1), money=node.get("money", 0))
            for goal in node.get("goals") or []:
                chance = 1.0 if goal["priority"] == "Primary" else SIDE_GOAL
                for reward, n in goal["rewards"]:
                    state = self.reward(state, reward, n, chance)
            state = state.plus(hp=6 * ("fast_heal" in self.owned) + state.max_hp * ("damage_every_turn" in self.owned))
        elif kind in ("Shop", "EndlessShop"):
            state, visits = self.buy(state, visits), visits + 1
        elif kind == "Medical":
            state = self.heal(state)
        elif kind == "Event":
            value += self.event_value
        return value + self.best(state, node["next"], visits)

    @staticmethod
    def reward(state, reward, n, chance):
        if reward == "Currency": return state.plus(money=n * chance)
        if reward == "Health": return state.plus(hp=n * chance)
        if reward == "MaxHealth": return state.plus(hp=n * chance, points=MAX_HP * n * chance)
        points = {"Card": PICKED_CARD, "EnhancedCard": BETTER_CARD, "Enhancement": PICKED_ENHANCEMENT, "MaxCombo": COMBO * n, "MaxEnergy": ENERGY * n}.get(reward, 0.0)
        return state.plus(points=points * chance)


NODE_NAMES = {"Scenario": "전투로", "Shop": "상점으로", "Event": "이벤트로", "Medical": "의무실로", "Cutscene": "다음 장면으로", "MissionSelect": "다음 막으로", "EndlessShop": "상점으로"}


def decide(scorer, now, bad=()):
    """(누를 것, 몇 번째, 설명). 고를 것이 없으면 None. bad는 눌러 봤지만 통하지 않은 (누를 것, 몇 번째)들"""
    screen = now["screen"]
    if screen == "MissionSelect":
        # 첫 막은 사용자가 고른다. 다음 막부터는 게임이 열어 준 막 중 아직 깨지 않은 것으로 간다.
        done = {m["gang"] for m in now.get("missions") or [] if m["done"]}
        if not done & set(ACTS):
            return None
        open_ = [o for o in now["options"] if not o["locked"] and o["gang"] in ACTS and o["gang"] not in done and ("pick", o["i"]) not in bad]
        return ("pick", open_[0]["i"], f"다음 막으로 갑니다 ({open_[0]['gang']})") if open_ else None
    if screen not in SCREENS:
        return None
    if screen == "ScenarioReward" and now.get("clash"):
        plan = Plan(scorer, now)
        new = next((o for o in now["options"] if o["id"] == now["clash_id"]), None)
        gain = plan.gain_enhancement([now["clash_id"]], [new["clash"] if new else ""])[0]
        return ("yes" if gain > 0 else "no", -1, f"겹치는 능력을 {'바꿉니다' if gain > 0 else '그대로 둡니다'}")
    if screen == "Event" and now.get("result"):
        return "leave", -1, "이벤트를 마칩니다"
    if screen == "CardUpgrade" and now.get("turning"):
        return None
    if screen == "CardUpgrade" and now.get("focus"):
        return ("back", -1, "강화를 그만둡니다") if ("confirm", -1) in bad else ("confirm", -1, "강화합니다")
    options = [o for o in SCREENS[screen](Plan(scorer, now), now) if (o[1], o[2]) not in bad and o[0] > -math.inf]
    if not options:
        return None
    _, what, index, text = max(options, key=lambda o: o[0])
    return what, index, text


def at_map(plan, now):
    plan.prepare_shop()
    options = []
    for i in plan.starts:
        node = plan.nodes[i]
        value = plan.through(i, plan.state)
        options.append((value, "node", i, f"{NODE_NAMES.get(node['type'], '다음 칸으로')} 갑니다"))
    if len(options) > 1:
        values = sorted((o[0] for o in options), reverse=True)
        options = [(v, w, i, f"{t} (갈림길 {len(values)}곳 중)") for v, w, i, t in options]
    return options


def at_event(plan, now):
    plan.prepare_shop()
    options = []
    for d in now["decisions"]:
        total = weight = 0.0
        for r in d["results"]:
            state, other = plan._apply(plan.state, r["r"])
            total += r["w"] * (DEATH if state.hp <= 0 else plan.best(state) + other)
            weight += r["w"]
        value = total / weight if weight else plan.best(plan.state)
        options.append((value, "choose", d["i"], f"이벤트 {now.get('id')}: {d['i'] + 1}번을 고릅니다"))
    if options:
        base = plan.best(plan.state)
        options = [(v, w, i, f"{t} (기대값 {v - base:+.3f})") for v, w, i, t in options]
    return options


def worth(plan, points, cost, hp=0, max_hp=0):
    """돈을 써서 얻는 이득. 그 돈을 앞으로 쓸 곳과 비교한 값이다."""
    if cost > plan.state.money:
        return -math.inf
    return plan.best(plan.state.plus(hp, max_hp, -cost, points)) - plan.best(plan.state)


def at_shop(plan, now):
    plan.prepare_shop()
    options = [(MIN_GAIN, "leave", -1, "상점을 나갑니다")]
    names = [n for n in dict.fromkeys(plan.deck_names) if n + "_upgrade" in plan.s.card]
    price = dict(zip(plan.deck_names, now["upgrade_costs"]))
    rate = (100 - now["discount"]) / 100      # 카드 값과 강화 값은 할인 전 값으로 읽힌다
    times = 0 if now["free_upgrade"] > 0 else now["upgrade_times"] * rate
    for points, n in sorted(zip(plan.upgrade_points([(n, n + "_upgrade") for n in names]), names), reverse=True)[:4]:
        if points > 0:
            options.append((worth(plan, points, price.get(n, 60) * times), "upgrade", -1, f"카드를 강화하러 갑니다 ({n}, {points:+.1f}점)"))
    if now["can_remove"]:
        unique = list(dict.fromkeys(plan.deck_names))
        points, n = max(zip(plan.remove_points(unique), unique))
        if points > 0:
            options.append((worth(plan, points, 0 if now["free_remove"] > 0 else now["remove_cost"]), "remove", -1, f"카드를 제거하러 갑니다 ({n}, {points:+.1f}점)"))
    better = "fast_learner" in plan.owned
    ids = [c["id"] + "_upgrade" if better and str(c["id"]) + "_upgrade" in plan.s.card else c["id"] or "" for c in now["cards"]]
    for c, points in zip(now["cards"], plan.add_points(ids)):
        if points > 0:
            cost = int(c["cost"] * rate)
            options.append((worth(plan, points, cost), "buy", c["i"], f"카드를 삽니다 ({c['id']}, {points:+.1f}점, {cost})"))
    return options


def at_medical(plan, now):
    plan.prepare_shop()
    s = plan.state
    options = [(MIN_GAIN, "leave", -1, "의무실을 나갑니다")]
    missing = s.max_hp - s.hp
    if now["can_heal"] and missing > 0 and now["heal_cost"] <= s.money:
        gain = worth(plan, 0, now["heal_cost"], hp=now["heal"])
        if s.hp < s.max_hp / 2:      # 생존이 먼저: 체력이 절반도 안 되면 다른 것보다 먼저 회복한다
            gain += 100
        options.append((gain, "heal", -1, f"체력을 회복합니다 ({s.hp}/{s.max_hp}, {now['heal_cost']})"))
    if now["max_cost"] <= s.money:
        options.append((worth(plan, MAX_HP * now["max"], now["max_cost"], max_hp=now["max"]), "max", -1, f"최대 체력을 올립니다 ({now['max_cost']})"))
    hurt = [n for n in plan.owned if n in INJURIES]
    if hurt and now["injury_cost"] <= s.money:
        options.append((worth(plan, -min(plan.enhancement_points(hurt)), now["injury_cost"]), "injury", -1, f"부상을 치료하러 갑니다 ({now['injury_cost']})"))
    offers = now["offers"]
    for o, points in zip(offers, plan.gain_enhancement([o["id"] for o in offers], [o["clash"] for o in offers])):
        if points > 0:
            cost = int(o["cost"] * (100 - now["discount"]) / 100)
            options.append((worth(plan, points, cost), "buy", o["i"], f"능력을 삽니다 ({o['id']}, {points:+.1f}점, {cost})"))
    return options


def at_upgrade(plan, now):
    plan.prepare_shop()
    free = now["free_upgrade"] > 0
    options = [(-1e6 if free else MIN_GAIN, "leave", -1, "강화를 마칩니다")]
    for c, points in zip(now["cards"], plan.upgrade_points([(c["id"], c["to"]) for c in now["cards"]])):
        cost = 0 if free else c["cost"] * now["upgrade_times"] * (100 - now["discount"]) / 100
        if free or points > 0:
            options.append((points if free else worth(plan, points, cost), "pick", c["i"], f"강화할 카드: {c['id']} ({points:+.1f}점, {'공짜' if free else round(cost)})"))
    return options


def at_remove(plan, now):
    plan.prepare_shop()
    free = now["free_remove"] > 0 or not now["back"]
    options = [(-1e6 if free else MIN_GAIN, "leave", -1, "제거를 그만둡니다")] if now["back"] else []
    for c, points in zip(now["cards"], plan.remove_points([c["id"] for c in now["cards"]])):
        if free or points > 0:
            options.append((points if free else worth(plan, points, now["cost"]), "pick", c["i"], f"제거할 카드: {c['id']} ({points:+.1f}점)"))
    return options


def at_enhancement_remove(plan, now):
    offers = [o for o in now["offers"] if o["id"] not in INJURIES]      # 부상은 여기서 버릴 수 없다 (게임 규칙)
    ids = [o["id"] for o in offers]
    return [(-p, "pick", o["i"], f"자리가 없어 버릴 능력: {o['id']} ({p:+.1f}점)") for o, p in zip(offers, plan.enhancement_points(ids))]


def at_injury_remove(plan, now):
    ids = [o["id"] for o in now["offers"]]
    return [(-1e6, "leave", -1, "치료를 그만둡니다")] + [(-p, "pick", o["i"], f"치료할 부상: {o['id']}") for o, p in zip(now["offers"], plan.enhancement_points(ids))]


def at_add_card(plan, now):
    ids = [c["id"] or "" for c in now["cards"]]
    return [(0.0, "leave", -1, "카드를 받지 않습니다")] + [(p, "pick", c["i"], f"카드를 받습니다 ({c['id']}, {p:+.1f}점)") for c, p in zip(now["cards"], plan.add_points(ids))]


def at_reward(plan, now):
    cards = [o for o in now["options"] if o["type"] == "Card"]
    others = [o for o in now["options"] if o["type"] == "Enhancement"]
    skip = ("skip_for_currency" in plan.owned) * (plan.money_points(plan.state.money + 20) - plan.money_points(plan.state.money)) + ("skip_for_health" in plan.owned) * min(5, plan.state.max_hp - plan.state.hp) * plan.hp_price / plan.k
    options = [(skip, "leave", -1, "보상을 고르지 않습니다 (모두 덱에 도움이 되지 않음)")] if now["skip"] else []
    better = "apprenticeship" in plan.owned
    ids = [o["id"] + "_upgrade" if better and o["id"] + "_upgrade" in plan.s.card else o["id"] for o in cards]
    options += [(p, "pick", o["i"], f"보상 카드를 고릅니다 ({o['id']}, {p:+.1f}점)") for o, p in zip(cards, plan.add_points(ids))]
    gains = plan.gain_enhancement([o["id"] for o in others], [o["clash"] for o in others])
    options += [(p, "pick", o["i"], f"능력을 고릅니다 ({o['id']}, {p:+.1f}점)") for o, p in zip(others, gains)]
    return options


SCREENS = {"Map": at_map, "Event": at_event, "Shop": at_shop, "Medical": at_medical, "CardUpgrade": at_upgrade, "CardRemove": at_remove,
           "EnhancementRemove": at_enhancement_remove, "InjuryRemove": at_injury_remove, "AddCard": at_add_card, "ScenarioReward": at_reward}

# 누르기 전에 게임 화면에 흰 테두리와 함께 보여 줄 말과 시간(밀리초). {}에는 게임 화면에 적힌 이름이 들어간다.
LONG, SHORT = 1600, 700      # LONG은 "최근 선택" 목록에도 남는다
SAY = {("Shop", "buy"): ("AI 구매: {}", LONG), ("Shop", "upgrade"): ("AI 선택: 카드 강화하러 가기", SHORT), ("Shop", "remove"): ("AI 선택: 카드 제거하러 가기", SHORT),
       ("CardUpgrade", "pick"): ("AI 강화: {}", LONG), ("CardUpgrade", "confirm"): ("AI 강화: {}", SHORT), ("CardRemove", "pick"): ("AI 제거: {}", LONG),
       ("EnhancementRemove", "pick"): ("AI가 버리는 능력: {}", LONG), ("InjuryRemove", "pick"): ("AI 치료: {}", LONG), ("AddCard", "pick"): ("AI 선택 카드: {}", LONG),
       ("Medical", "heal"): ("AI 선택: 체력 회복", LONG), ("Medical", "max"): ("AI 선택: 최대 체력 늘리기", LONG), ("Medical", "injury"): ("AI 선택: 부상 치료하러 가기", SHORT),
       ("Medical", "buy"): ("AI 구매 능력: {}", LONG), ("MissionSelect", "pick"): ("AI 선택: {}", LONG), ("ScenarioReward", "leave"): ("AI 선택: 보상 받지 않기", LONG),
       ("AddCard", "leave"): ("AI 선택: 카드 받지 않기", LONG), ("ScenarioReward", "yes"): ("AI 선택: 겹치는 능력 바꾸기", LONG), ("ScenarioReward", "no"): ("AI 선택: 능력 그대로 두기", LONG)}


def caption(now, what, index, text):
    """(화면에 보여 줄 말, 이름을 못 읽을 때 쓸 이름, 보여 줄 시간). 보여 줄 것이 없으면 시간이 0."""
    screen = now["screen"]
    if screen == "Map":
        return f"AI 선택: {text.split(' (')[0]}", "", SHORT
    if screen == "Event" and what == "choose":
        return f"AI 선택: {index + 1}번", "", LONG
    say, ms = SAY.get((screen, what), ("", 0))
    items = next((now[k] for k in ("cards", "offers", "options") if now.get(k)), [])
    item = next((o for o in items if o.get("i") == index), {})
    if screen == "ScenarioReward" and what == "pick":
        say, ms = "AI 선택 능력: {}" if item.get("type") == "Enhancement" else "AI 선택 카드: {}", LONG
    if screen == "Medical" and what == "buy":
        item = next((o for o in now["offers"] if o["i"] == index), {})
    points = text.rpartition("점")[0].rpartition("(")[2].rpartition(" ")[2] if "점" in text and ms == LONG else ""
    return say + (f" ({points}점)" if points else ""), str(item.get("id") or item.get("gang") or ""), ms


ENDS = {"SessionComplete": "마지막 보스까지 깼습니다!", "SessionFailed": "판이 끝났습니다.", "SessionStats": "판이 끝났습니다."}


class RunPilot:
    """게임의 "끝까지 자동" 버튼이 켜져 있을 때, 전투가 아닌 화면에서 follow()가 step()을 되풀이해 부른다."""

    def __init__(self, env, log, scorer):
        self.env, self.log, self.scorer = env, log, scorer
        self.tried, self.last, self.screen, self.count, self.told = {}, None, None, 0, None

    def stop(self, why):
        print(f"[자동 진행] 멈췄습니다. {why}", flush=True)
        self.env._get("/control?pilot=0&why=" + urllib.parse.quote(why))

    def step(self):
        got = self.env._get("/pilot")
        if not got.get("on") or not got.get("ready"):
            return
        now = got["now"]
        screen = now["screen"]
        if screen in ENDS:
            self.stop(ENDS[screen])
            return
        if screen != self.screen:
            # 강화와 제거는 상점에서 다녀오는 화면이라, 헛걸음을 되풀이하지 않게 상점에서 눌러 본 기록을 남겨 둔다
            if {screen, self.screen} - {"Shop", "CardUpgrade", "CardRemove", "DeckChanged"}:
                self.tried, self.count = {}, 0
            self.screen = screen
        key = json.dumps(now, sort_keys=True)
        bad = {what for (k, what), n in self.tried.items() if k == key and n >= MAX_REPEAT}
        if self.scorer is None:
            self.stop("덱 점수 모델을 읽지 못해 고를 수 없습니다.")
            return
        try:
            choice = decide(self.scorer, now, bad)
        except Exception as error:
            self.log.write(json.dumps({"pilot_error": f"{type(error).__name__}: {error}", "now": now}, ensure_ascii=False) + "\n")
            self.log.flush()
            self.stop(f"계산 중 오류가 났습니다 ({type(error).__name__}). 이 화면은 직접 골라 주세요.")
            return
        if choice is None:
            if bad and screen in SCREENS:
                self.stop("누른 단추가 통하지 않습니다. 이 화면은 직접 골라 주세요.")
            elif self.told != screen and screen == "MissionSelect":
                print("[자동 진행] 첫 맵을 골라 주세요. 그다음부터는 AI가 진행합니다.", flush=True)
            self.told = screen
            return
        self.told = None
        what, index, text = choice
        self.count += 1
        if self.count > MAX_SAME_SCREEN:
            self.stop("같은 화면에서 나아가지 못합니다. 이 화면은 직접 골라 주세요.")
            return
        try:
            say, name, ms = caption(now, what, index, text)
        except Exception:      # 보여 줄 말을 못 만들어도 고르는 일은 그대로 한다
            say, name, ms = "", "", 0
        answer = self.env._get(f"/pilot/act?rev={got['rev']}&do={what}&i={index}&ms={ms}&" + urllib.parse.urlencode({"text": say, "name": name}))
        if not answer.get("ok"):      # 그사이 화면이 바뀌었다. 다음에 다시 읽는다
            return
        self.tried[(key, (what, index))] = self.tried.get((key, (what, index)), 0) + 1
        self.log.write(json.dumps({"pilot": {"do": what, "i": index, "text": text, "last": got.get("last")}, "now": now if screen == "Map" else {k: v for k, v in now.items() if k not in ("nodes", "states")}}, ensure_ascii=False) + "\n")
        self.log.flush()
        print(f"[자동] {text}", flush=True)
