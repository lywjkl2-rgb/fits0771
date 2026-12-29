"""전투 뒤에 나오는 보상(카드, 강화) 중 무엇을 고를지 추천한다. 고르는 것은 사용자가 한다.

덱 점수 모델(fits_deck_value.pt)은 덱과 스테이지를 보고, AI가 그 덱으로 이길 가능성을 어림한다.
시뮬레이터에서 AI가 약 55만 판을 싸운 결과로 학습하고, 규칙을 고친 뒤 34만 판으로 다시 맞췄다. 보상을 하나씩 넣어 본 덱과, 아무것도 고르지 않은 덱을 비교한다.
카드 이름과 스테이지 정보가 모델 파일에 함께 들어 있어, 시뮬레이터의 표가 바뀌어도 그대로 쓸 수 있다.
"""
import json
import urllib.parse

MODEL_PATH = "fits_deck_value.pt"
MAX_CARDS = 48          # 덱에서 계산에 넣는 카드 수
HP_SHARE = 0.7          # 다음 전투들을 시작할 때의 체력을 최대 체력의 70%로 가정한다
HP_WEIGHT = 0.3         # 이길 가능성에 더하는 남은 체력의 비중
HEALS = "damage_every_turn"      # 치명적인 거래: 전투가 끝나면 체력을 모두 회복하므로 가득 찬 체력으로 계산한다
CLOSE = 0.3             # 이보다 차이가 작으면 비슷하다고 알려 준다 (점)


class DeckScorer:
    def __init__(self, path=MODEL_PATH):
        import torch
        self.torch = torch
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.w = saved["net"]
        self.card = {name: i + 1 for i, name in enumerate(saved["cards"])}      # 0은 빈칸
        self.enhancement = saved["enhancements"]                               # 이름 -> [칸, 값]
        self.stages = saved["stages"]                                          # {act, level, boss, levels, enemies}
        w = self.w
        self.vectors = w["own.weight"] + self._layers("mix", w["feat"], (0, 2))

    def _layers(self, name, x, numbers):
        for n, k in enumerate(numbers):
            x = x @ self.w[f"{name}.{k}.weight"].T + self.w[f"{name}.{k}.bias"]
            if n < len(numbers) - 1:
                x = x.relu()
        return x

    def card_number(self, name):
        return self.card.get(name) or self.card.get(name.removesuffix("_upgrade"))

    def enhancement_row(self, names):
        row = [0.0] * len(self.w["hs"])
        for name in names:
            if name in self.enhancement:
                slot, value = self.enhancement[name]
                row[slot] += value
        return row

    def scores(self, decks, enhancements, max_hp, stages):
        """덱마다 앞으로의 스테이지들에서 (이길 가능성 + 남은 체력 비중)의 평균"""
        torch, w = self.torch, self.w
        size, count = len(stages), len(decks)
        e = torch.zeros(count, 2 * self.vectors.shape[1] + 1)
        for i, deck in enumerate(decks):
            deck = deck[:MAX_CARDS]
            total = self.vectors[deck].sum(0) if deck else self.vectors[0] * 0
            e[i] = torch.cat([total / 8, total / max(1, len(deck)), torch.tensor([len(deck) / 20])])
        heals = self.enhancement[HEALS][0]
        share = [1.0 if row[heals] else HP_SHARE for row in enhancements]
        rows = torch.tensor(enhancements, dtype=torch.float32) / w["hs"]
        rows = torch.cat([torch.tensor([[s * max_hp / 40, max_hp / 40, s] for s in share]), rows], 1)
        s = torch.tensor(stages)
        where = torch.cat([w["stage.weight"][s], w["act.weight"][w["acts"][s]]], 1)
        x = torch.cat([e.repeat_interleave(size, 0), where.repeat(count, 1), rows.repeat_interleave(size, 0)], 1)
        out = self._layers("body", x, (0, 2, 4))
        return (out[:, 0].sigmoid() + HP_WEIGHT * out[:, 1]).reshape(count, size).mean(1).tolist()

    def stages_ahead(self, level_id, enemies=(), boss=None, mission=0):
        """방금 끝난 전투 다음에 남은 스테이지들: 이번 막의 나머지와 다음 막"""
        here = [s for s in self.stages if level_id in s["levels"] and (boss is None or bool(s["boss"]) == boss)]
        fits = [s for s in here if enemies and set(enemies) <= set(s["enemies"])]
        here = fits or here
        if here:
            acts = [s["act"] for s in here]
            act = min(set(acts), key=lambda a: (-acts.count(a), abs(a - mission)))
            levels = sorted(s["level"] for s in here if s["act"] == act)
            level = levels[len(levels) // 2]
        else:
            act, level = min(max(mission, 0), 4), -1
        ahead = [i for i, s in enumerate(self.stages) if s["act"] == act and s["level"] > level or s["act"] == act + 1]
        return ahead or [i for i, s in enumerate(self.stages) if s["act"] == 4]

    def rank(self, reward, stages):
        """[(점수 차이, 순서 또는 None)]을 좋은 것부터. 순서 None은 아무것도 고르지 않는 것이고 그 점수가 기준(0점)이다.
        둘째 값은 모델이 모르는 보상의 순서들"""
        deck = [n for n in map(self.card_number, reward["deck"]) if n]
        owned = reward.get("enhancements") or []
        decks, rows, order, unknown = [deck], [self.enhancement_row(owned)], [None], []
        for i, option in enumerate(reward["options"]):
            number = self.card_number(option["id"]) if option["type"] == "Card" else None
            if number:
                decks.append(deck + [number])
                rows.append(self.enhancement_row(owned))
            elif option["type"] == "Enhancement" and option["id"] in self.enhancement:
                decks.append(deck)
                rows.append(self.enhancement_row(owned + [option["id"]]))
            else:
                unknown.append(i)
                continue
            order.append(i)
        value = self.scores(decks, rows, max(1, reward["max_hp"]), stages)
        return sorted(((100 * (v - value[0]), i) for v, i in zip(value, order)), key=lambda r: -r[0]), unknown


def place(i, count):
    """왼쪽부터 i번째 보상을 부르는 말"""
    names = {1: ["나온 보상"], 2: ["왼쪽", "오른쪽"], 3: ["왼쪽", "가운데", "오른쪽"]}
    return names[count][i] if count in names else f"왼쪽에서 {i + 1}번째"


def advice_text(ranking, unknown, count):
    def name(i):
        return "고르지 않기" if i is None else place(i, count)
    if len(ranking) < 2:
        return "AI 추천: 모르는 보상이라\n추천할 수 없습니다"
    lines = [f"AI 추천: {name(ranking[0][1])}"]
    if ranking[0][0] - ranking[1][0] < CLOSE:
        lines[0] += " (차이 작음)"
    lines += [f"{n}. {name(i)}  {score:+.1f}점" for n, (score, i) in enumerate(ranking, 1)]
    lines += [f"-  {name(i)}: AI가 모름" for i in unknown]
    return "\n".join(lines)


class RewardAdvisor:
    """보상 화면이 열리면 한 번 계산해서 게임 화면에 보여 준다. 문제가 생기면 추천만 멈추고 전투에는 영향을 주지 않는다."""

    def __init__(self, env, log, path=MODEL_PATH):
        self.env, self.log = env, log
        self.done, self.last, self.scorer = None, None, None
        self.fight, self.size, self.cards = None, 0, {}      # 전투에서 본 덱: 장수, {카드 번호: 이름}
        try:
            self.scorer = DeckScorer(path)
        except Exception as error:
            print(f"[알림] 카드 추천을 쓸 수 없습니다: {type(error).__name__}: {error}", flush=True)

    def note(self, st):
        """지금 싸우는 전투를 기억한다. 보상을 고를 때 앞으로 어느 스테이지가 남았는지 아는 데 쓴다"""
        self.last = {"level_id": st.get("level_id"),
                     "enemies": sorted({e["definition_id"] for e in st["entities"] if e.get("definition_id")}),
                     "boss": any(o["type"] == "KillEntity" for o in st.get("objectives", []))}
        hand = {c["entry_id"]: c["name"] for c in st["hand"] if c["entry_id"] < 100}      # 100번부터는 덱에 없는 임시 카드
        if st.get("fight_id") != self.fight:
            self.fight, self.size = st.get("fight_id"), len(hand) + st.get("draw_count", 0) + st.get("discard_count", 0)
            self.cards = {k: v for k, v in self.cards.items() if k < self.size}
        self.cards.update({k: v for k, v in hand.items() if k < self.size})

    def check(self):
        if self.scorer is None:
            return
        reward = self.env._get("/reward")      # 게임이 대답하지 않으면 부른 쪽에서 처리한다
        if "open" not in reward:               # 보상 화면을 읽지 못하는 예전 모드
            self.scorer = None
            return
        if not reward["open"] or reward["id"] == self.done:
            return
        self.done = reward["id"]
        try:
            if len(reward["deck"]) < self.size:      # 게임에서 덱을 다 읽지 못했으면 전투에서 본 카드로 계산한다
                print(f"  [알림] 덱 {self.size}장 중 {len(reward['deck'])}장만 읽혀, 전투에서 본 카드 {len(self.cards)}장으로 추천합니다", flush=True)
                reward = {**reward, "deck": list(self.cards.values())}
            last = self.last if self.last and self.last["level_id"] == reward.get("level_id") else {"level_id": reward.get("level_id")}
            stages = self.scorer.stages_ahead(mission=reward.get("mission", 0), **last)
            ranking, unknown = self.scorer.rank(reward, stages)
            text = advice_text(ranking, unknown, len(reward["options"]))
            self.log.write(json.dumps({"reward": reward, "ranking": [[round(s, 2), i] for s, i in ranking],
                                       "act": self.scorer.stages[stages[0]]["act"]}, ensure_ascii=False) + "\n")
            self.log.flush()
        except Exception as error:
            print(f"[알림] 카드 추천을 멈춥니다: {type(error).__name__}: {error}", flush=True)
            self.scorer = None
            return
        self.env._get(f"/reward/advice?id={reward['id']}&text={urllib.parse.quote(text)}")
        ids = [o["id"] for o in reward["options"]]
        print(f"[보상] {', '.join(ids)}\n{text}", flush=True)
