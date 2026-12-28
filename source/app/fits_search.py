"""행동을 고르기 전에 시뮬레이터에서 끝까지 두어 본다.

모델이 좋게 보는 행동 몇 개를 골라, 각각을 한 뒤의 전투를 여러 번 끝까지 진행하고 가장 많이 이기는 것을 고른다.
화면에서 볼 수 없는 것(뽑을 카드의 순서, 아직 나오지 않은 적)은 진행할 때마다 가능한 것 중에서 무작위로 정한다.
"""
import random
import time

import numpy as np

import fits_sim as F
from fits_bridge import CARD_ID, ENEMY_ID
from fits_data import ENEMIES, LEVELS, SCENARIOS

HEALS_AFTER_FIGHT = "damage_every_turn"       # 치명적인 거래: 매 턴 시작에 3 피해, 대신 이기면 HP를 모두 회복 (실제 기록)
HP_WEIGHT, OBJECTIVE_WEIGHT = 3.0, 0.1        # 이긴 판끼리 비교할 때 남은 HP와 부가 목표의 비중. 시뮬레이터에서 HP 10%로 시작한 전투는
                                              # 가득 찬 HP로 시작한 전투의 20~50%만 이긴다. 남은 HP는 다음 전투들을 이길 가능성이다
TURN_WEIGHT = 0.01                            # 이긴 판끼리 비교할 때, 한 턴 늦게 끝날 때마다 빼는 점수
SLOW_SECONDS = 3.0
LONGEST_TURN = 16                             # 한 턴에 두어 보는 행동 수의 한도
MELEE, GRUNTS = ENEMY_ID["enemy_melee"], (F.GRUNT_R, F.GRUNT_S)
LEVEL_NAMES = list(LEVELS)
LAST_FIGHT = next(i for i, s in enumerate(SCENARIOS) if s["act"] == 4 and not s.get("deal"))      # 마지막 구역의 마지막 전투


class Memory:
    """전투를 보면서 기억하는 것: 덱의 카드, 버린 카드, 나온 적"""

    def __init__(self):
        self.fight, self.deck, self.old_deck = None, {}, {}
        self.discard, self.hand, self.draw_count = set(), set(), 0
        self.enemies = {}      # 적 번호 -> 이름

    def update(self, st):
        if st.get("fight_id") != self.fight:
            self.fight = st.get("fight_id")
            self.old_deck = {**self.old_deck, **self.deck}
            self.deck, self.discard, self.hand, self.enemies = {}, set(), set(), {}
            self.draw_count = st["draw_count"]
        hand = {c["entry_id"]: c["name"] for c in st["hand"] if c["entry_id"] < 100}      # 100번부터는 덱에 없는 임시 카드
        self.deck.update(hand)
        self.discard |= self.hand - set(hand)
        if st["draw_count"] > self.draw_count or not st["discard_count"]:      # 버린 카드를 섞어 다시 뽑기 시작했다
            self.discard = set()
        self.discard -= set(hand)
        self.hand, self.draw_count = set(hand), st["draw_count"]
        for e in st["entities"]:
            if e.get("definition_id"):
                self.enemies[e["index"]] = e["definition_id"]

    def draw_pile(self, st):
        """뽑을 카드 더미에 있을 카드 번호들. 순서는 모르므로 섞고, 아직 본 적 없는 카드는 아무 보상 카드로 둔다"""
        size = len(st["hand"]) + st["draw_count"] + st["discard_count"]
        known = {**{k: v for k, v in self.old_deck.items() if k < size}, **self.deck}
        pile = [CARD_ID.get(n, CARD_ID.get(n.removesuffix("_upgrade"))) for k, n in known.items() if k not in self.hand and k not in self.discard]
        pile = [c for c in pile if c is not None]
        random.shuffle(pile)
        pile = pile[:st["draw_count"]]
        pile += [int(random.choice(F.REWARDS)) for _ in range(st["draw_count"] - len(pile))]
        random.shuffle(pile)
        gone = [CARD_ID.get(known.get(k)) for k in self.discard]
        gone = [c for c in gone if c is not None][:st["discard_count"]]
        gone += [int(random.choice(F.REWARDS)) for _ in range(st["discard_count"] - len(gone))]
        return pile, gone

    def scenarios(self, st):
        """지금 맵과 지금까지 나온 적에 맞는 스테이지들"""
        seen = [self.enemies[k] for k in sorted(self.enemies)]
        limit = next((o.get("param") for o in st.get("objectives", []) if o["type"] == "CompleteByTurn"), None)
        deal = next((int(o.get("param", 0)) for o in st.get("objectives", []) if o["type"] == "DealDamageToEntity"), 0)
        here = [i for i, s in enumerate(SCENARIOS) if st.get("level_id") in s["levels"] and s.get("deal", 0) == deal]
        if here and all(i == LAST_FIGHT for i in here): return here      # 나오는 순서가 표와 달라 guess에서 따로 정한다

        def fits(s):
            fixed = [r[0] for r in s["fixed"]]
            pool = {r[0] for r in s["rand"]}
            for i, name in enumerate(seen):
                if i < len(fixed):
                    if name != fixed[i] and not fixed[i].startswith("MINIBOSS"): return False
                elif i < len(fixed) + s["nrand"] and name not in pool: return False
            return limit is None or s["obj"].get("turn") in (None, limit)
        return [i for i in here if fits(SCENARIOS[i])] or here


class Search:
    def __init__(self, net, actions=6, plays=48, margin=1.0, least=0.002, lines=6, tries=480):
        import torch
        self.torch, self.net = torch, net
        self.actions, self.plays, self.margin, self.least = actions, plays, margin, least
        self.lines, self.tries = lines, tries      # 한 턴을 끝까지 둔 수순을 tries번 만들어 보고 좋은 lines개를 후보에 넣는다
        self.memory, self.sims = Memory(), {}

    def warm_up(self):
        """시뮬레이터를 미리 컴파일한다. 처음 한 번만 오래 걸리고 결과는 저장된다"""
        sim = F.VecSim(2, 0)
        for todo in (-1, F.END_TURN):         # 새 판을 만들고 한 턴을 넘긴다
            F.step_all(sim.S, np.full(2, todo, np.int64), sim.weights, True, sim.obs, sim.mask, sim.rew, sim.done, sim.info)
        arrays, dist = [a[0].copy() for a in (sim.S.pl, sim.S.en, sim.S.grid, sim.S.hand, sim.S.nh, sim.S.draw, sim.S.nd, sim.S.disc, sim.S.nc, sim.S.rules)], np.zeros((F.GS, F.GS), np.int32)
        F.bfs(*arrays[:3], arrays[0][F.P_X], arrays[0][F.P_Y], dist, False)
        F.play_card(*arrays, 0, F.CENTER, dist, np.zeros((12, 2), np.int32))
        self.logits(sim.obs, sim.mask)

    def logits(self, obs, mask):
        with self.torch.no_grad():
            return self.net(self.torch.as_tensor(obs), self.torch.as_tensor(mask))[0].numpy()

    def guess(self, st, S, b):
        """S의 b번째 판에, 화면에서 볼 수 없는 것을 하나씩 정해 넣는다"""
        memory = self.memory
        pile, gone = memory.draw_pile(st)
        S.draw[b, :len(pile)], S.disc[b, :len(gone)] = pile, gone
        options = memory.scenarios(st)
        seen, markers = len(memory.enemies), int(S.marks[b, :, 0].sum())
        called = random.choice(GRUNTS) if F.AGENT in S.en[b, :, F.N_T] else MELEE      # 적이 불러낸 졸개
        S.queue[b], S.qn[b] = 0, 0
        n = 0
        if options == [LAST_FIGHT]:           # 요원, 졸개 하나, 서로 다른 작은 보스 둘의 순서로 나온다
            S.pl[b, F.P_SCEN] = LAST_FIGHT
            fixed, names = F.T_FX[LAST_FIGHT], set(memory.enemies.values())
            bosses = [int(t) for t in dict.fromkeys(F.MINIBOSS[4])]
            random.shuffle(bosses)
            bosses.sort(key=lambda t: ENEMIES[t][0] not in names)      # 이미 나온 보스를 앞에 둔다
            S.queue[b, 0], S.queue[b, 1] = fixed[0], F.T_RN[LAST_FIGHT, random.randrange(2)]
            S.queue[b, 2], S.queue[b, 3] = fixed[1], fixed[2]
            S.queue[b, 2:4, 0] = bosses[:2]
            n, seen = 4, 2 + sum(ENEMIES[t][0] in names for t in bosses)      # 요원이 부른 졸개는 세지 않는다
        elif options:
            sc = random.choice(options)
            row = F.T_SI[sc]
            total = min(int(row[1] + row[2]), len(S.queue[b]))
            for k in range(total):
                if k < row[1]:
                    S.queue[b, k] = F.T_FX[sc, k]
                else:
                    weight = F.T_RW[sc]
                    S.queue[b, k] = F.T_RN[sc, random.choices(range(len(weight)), weight)[0]]
                if S.queue[b, k, 0] < 0:
                    S.queue[b, k, 0] = random.choice(F.MINIBOSS[F.ACT[sc]])
            n = total
            S.pl[b, F.P_SCEN] = sc
        for m in range(markers):              # 표시된 자리에는 아직 안 나온 적이 차례로 나온다
            S.marks[b, m, 3:5] = (seen + m, 0) if seen + m < n else (called, 1)
        S.qn[b] = min(seen + markers, n), n

    def prepare(self, observer, st, count):
        """지금 상태를 count판 복사하고, 앞의 self.plays판마다 숨은 정보를 다르게 정한다. 후보끼리는 같은 가정으로 비교한다"""
        if count not in self.sims:
            self.sims[count] = F.VecSim(count, random.randrange(1 << 30), scenarios=[0])
        sim = self.sims[count]
        S, live = sim.S, observer.S
        for a, b in zip(S, live):
            a[:] = b[0]
        S.rules[:] = 0
        S.rules[:, :7] = 1, 1, 1, 2, 0, 0, 1
        level = st.get("level_id")
        S.rules[:, 7] = LEVELS[level][0] if level in LEVELS else 3
        if level in LEVELS:
            i = LEVEL_NAMES.index(level)
            if ((F.T_LV[i] == F.WALL) == (S.grid[0] == F.WALL)).all():
                S.nospawn[:] = (F.T_SP[i] == 1) | (F.T_SP[i] == 2)
        for b in range(self.plays):
            self.guess(st, S, b)
            for a in S:
                a[b::self.plays] = a[b]
        return sim

    def choose(self, observer, st, obs, mask, bold=False):
        """st는 모델에게 보여 준 상태. mask에서 이미 막은 행동은 고르지 않는다.
        bold: 같은 전투를 다시 할 때는 차이가 확실하지 않아도 더 이긴 쪽을 골라 전과 다르게 둔다"""
        logits = self.logits(obs[None], mask[None])[0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        best = [int(a) for a in np.argsort(-p)[:self.actions] if p[a] > self.least and mask[a]]
        start = time.time()
        plans = [[a] for a in best or [int(logits.argmax())]]
        if self.lines and mask.sum() > 1:
            plans += [q for q in self.turn_lines(observer, st, mask) if q not in plans]
        if len(plans) < 2:
            return plans[0][0]
        score = self.play_out(observer, st, mask, plans)
        if time.time() - start > SLOW_SECONDS and self.plays > 8:      # 느린 컴퓨터에서는 시행 횟수를 줄인다
            self.plays //= 2
            self.tries //= 2
        gain = score - score[0]               # 같은 가정끼리의 차이
        sure = gain.mean(1) - (0.0 if bold else self.margin) * np.sqrt(gain.var(1) / self.plays + 1e-6)
        sure[0] = 0
        return plans[int(sure.argmax())][0]

    def turn_lines(self, observer, st, mask):
        """이번 턴을 끝까지 둔 수순 중 좋아 보이는 것들. 모델이 혼자서는 떠올리지 않는 수순도 찾는다.
        절반은 모델의 확률을 따르고 절반은 아무 행동이나 고른다. 턴이 끝난 뒤의 판은 모델이 매긴 값으로 비교한다"""
        count = self.tries
        sim = self.prepare(observer, st, count)
        sim.mask[:] = mask
        S, mask_now, rows = sim.S, sim.mask, np.arange(count)
        value, left, taken, obs = np.zeros(count), np.zeros(count), [[] for _ in range(count)], None
        max_hp = max(1, int(S.pl[0, F.P_MHP]))
        free = np.arange(count) // self.plays % 2 == 1
        for _ in range(LONGEST_TURN):
            noise = np.random.gumbel(size=mask_now.shape)
            weight = np.where(mask_now, 0.0, -np.inf)
            weight[:, F.END_TURN] -= 1.0
            if obs is not None:
                weight = np.where(free[rows][:, None], weight, self.logits(obs, mask_now) / 1.5)
            todo = (weight + noise).argmax(1)
            turn = S.pl[:, F.P_TURN].copy()
            obs, rew, done, info = np.zeros((len(rows), F.OBS_DIM), np.float32), np.zeros(len(rows), np.float32), np.zeros(len(rows), bool), np.zeros((len(rows), 7), np.int32)
            F.step_all(S, todo, sim.weights, True, obs, mask_now, rew, done, info)
            for i, r in enumerate(rows):
                taken[r].append(int(todo[i]))
            value[rows] += rew
            over = done | (S.pl[:, F.P_TURN] != turn)
            left[rows] = np.where(done, np.where(info[:, 0] > 0, info[:, 4], 0), S.pl[:, F.P_HP]) / max_hp
            if (over & ~done).any():
                with self.torch.no_grad():
                    ended = np.flatnonzero(over & ~done)
                    value[rows[ended]] += self.net(self.torch.as_tensor(obs[ended]), self.torch.as_tensor(mask_now[ended]))[1].numpy()
            keep = ~over
            rows, obs, mask_now, S = rows[keep], obs[keep], mask_now[keep], F.State(*(a[keep] for a in S))
            if not len(rows):
                break
        value[rows] = -np.inf                 # 끝나지 않은 수순은 쓰지 않는다
        found = {}
        for r in range(count):
            found.setdefault(tuple(taken[r]), []).append(r)
        found = {q: (float(np.mean(value[r])), float(np.mean(left[r]))) for q, r in found.items()}
        lines, seen = [], set()
        for care, limit in ((0.0, self.lines // 2), (1.0, self.lines)):      # 절반은 모델의 값으로, 나머지는 남은 HP를 더 아끼는 쪽으로 고른다
            for line, (v, h) in sorted(found.items(), key=lambda x: -x[1][0] - care * x[1][1]):
                if len(lines) >= limit:
                    break
                if round(v, 3) in seen or v == -np.inf:      # 순서만 다르고 결과가 같은 수순은 하나만 남긴다
                    continue
                seen.add(round(v, 3))
                lines.append(list(line))
        return lines

    def play_out(self, observer, st, mask, plans):
        """[수순, 진행 번호] -> 점수. 수순대로 둔 다음부터는 모델이 고른다. 지면 0, 이기면 1에 남은 HP와 부가 목표만큼 더하고 걸린 턴만큼 조금 뺀다"""
        count = len(plans) * self.plays
        sim = self.prepare(observer, st, count)
        sim.mask[:] = mask
        max_hp = max(1, int(sim.S.pl[0, F.P_MHP]))
        hp_weight = 0.0 if HEALS_AFTER_FIGHT in (st.get("enhancements") or []) else HP_WEIGHT      # 이기면 모두 회복하므로 남은 HP는 상관없다
        score, rows = np.zeros(count), np.arange(count)      # rows: 아직 진행 중인 판
        S, mask_now, todo = sim.S, sim.mask, np.repeat(np.asarray([q[0] for q in plans], np.int64), self.plays)
        step = 0
        while len(rows):
            obs, rew, done, info = np.zeros((len(rows), F.OBS_DIM), np.float32), np.zeros(len(rows), np.float32), np.zeros(len(rows), bool), np.zeros((len(rows), 7), np.int32)
            F.step_all(S, todo, sim.weights, True, obs, mask_now, rew, done, info)
            for b in np.flatnonzero(done):
                won, _, reached, goals, hp, turns = info[b, :6]
                score[rows[b]] = won * (1 + hp_weight * max(0, hp) / max_hp + OBJECTIVE_WEIGHT * reached / max(1, goals) - TURN_WEIGHT * turns)
            over = (S.nd + S.nc + S.nh)[:, 0] - (F.PILE - 16)      # 카드가 끝없이 늘어나는 판은 버린 더미를 줄여 배열을 넘지 않게 한다
            if (over > 0).any():
                S.nc[:, 0] = np.maximum(0, S.nc[:, 0] - np.maximum(0, over))
            if done.any():                    # 끝난 판은 빼고 계속한다
                keep = ~done
                rows, obs, mask_now, S = rows[keep], obs[keep], mask_now[keep], F.State(*(a[keep] for a in S))
            if len(rows):
                todo = self.logits(obs, mask_now).argmax(1)
                step += 1
                for i, r in enumerate(rows):
                    plan = plans[r // self.plays]
                    if step < len(plan) and mask_now[i, plan[step]]:
                        todo[i] = plan[step]
        return score.reshape(len(plans), self.plays)
