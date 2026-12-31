"""실게임 상태(JSON) -> v3 관측/마스크, v3 행동 -> 게임 명령. JSON 형식은 SPEC.md 3장."""
import numpy as np
import fits_sim as F
from fits_sim import (GS, MAX_E, HAND, NT, OFFS, CENTER, END_TURN, OBS_DIM, N_ACT, NO, CARD_ID, ENEMY_ID, CARDS, ENEMIES, CT, ET, E_DMG, C_TGT)

FACING = {"North": 0, "East": 1, "South": 2, "West": 3}
OBJ_TYPE = {"CompleteByTurn": 0, "ReachCombo": 1, "Collect": 2, "ProtectHostage": 3, "PlayerDamageTakenLimit": 4, "EnemiesKilledByEnemies": 5, "EnemiesKilledByVoid": 6, "IsolateEntity": 7}
# 상태 효과 이름 -> 시뮬레이터 상태 번호. Dodge, Conditioning, 반격은 따로 읽는다
STATUS = {"RetainEnergy": F.S_KEEPEN, "RetainBlock": F.S_KEEPBLK, "RetainCombo": F.S_KEEPCOMBO, "PushImmunity": F.S_NOPUSH, "UncapCombo": F.S_UNCAP,
          "MultiplyDamage": F.S_MULT, "ZeroCostCardUse": F.S_FREE, "DuplicatePlayedCard": F.S_DUP, "ApplyEffectEachTurn": F.S_RISE,
          "ModifyPushDamage": F.S_COLL, "ModifyComboThresholds": F.S_NEED, "AddsBleedingTurns": F.S_BLEEDALL, "AddsBleedingUses": F.S_BLEEDONE,
          "RetainDamageModifier": F.S_KEEPDMG, "ApplyEffectOnDiscard": F.S_ONDISC, "EnergyForDamageRecieved": F.S_ENHIT}
OBJ_STATE = {"Active": 0, "Completed": 1, "Complete": 1, "Failed": 2}


def shots_left(enemy):
    """이번 턴에 남은 자동 공격 횟수. auto_attacks_left는 남았는지만(1 또는 0) 알려 주므로, 몇 번인지는 상태의 uses에서 읽는다 (소총수는 턴마다 3번)"""
    uses = [s["uses"] for s in enemy.get("statuses") or [] if s["type"] == "AutoAttack"]
    return max(uses) if uses and enemy.get("auto_attacks_left") else enemy.get("auto_attacks_left", 0)


AGENT_CARD = {"ai_renegade_attack": 0, "ai_push_all": 1, "ai_renegade_spawn": 2, "ppk_combo": 3}


class Observer:
    """encode(state) -> (obs, mask), decode(action) -> 게임 명령. 표에 없는 카드와 적은 unknown에 모은다."""

    def __init__(self):
        self.S = F.new_state(1)
        self.obs = np.zeros(OBS_DIM, np.float32); self.mask = np.zeros(N_ACT, np.bool_)
        self.thr = np.zeros((GS, GS), np.int32); self.buf = np.zeros((12, 2), np.int32)
        self.unknown = set(); self.counter = None; self.dodged = (None, set()); self.born = (None, 0, {}); self.slots = []; self.px = self.py = 0

    def card(self, name):
        for n in (name, name.removesuffix("_upgrade")):      # 표에 강화판이 없으면 원본 수치로 본다
            if n in CARD_ID:
                return CARD_ID[n]
        self.unknown.add("card:" + name)
        return None

    def encode(self, st):
        for a in self.S: a[:] = 0
        S = self.S
        pl, en, grid, hand, marks, obj, obst, goal = (a[0] for a in (S.pl, S.en, S.grid, S.hand, S.marks, S.obj, S.obst, S.goal))
        w, h = st["width"], st["height"]
        if w > GS - 2 or h > GS - 2:
            raise ValueError(f"보드가 너무 큽니다: {w}x{h}")
        grid[1:h + 1, 1:w + 1] = np.asarray(st["tiles"], np.int32).reshape(h, w)
        pl[F.P_TURN] = st["turn"]; pl[F.P_CNT] = st.get("counter_count", 0); pl[F.P_CDMG] = 10; pl[F.P_ENEXT] = st.get("energy_next", 0); pl[F.P_DMOD] = st.get("damage_mod", 0)
        pl[F.P_HURT] = st.get("damage_taken", 0); pl[F.P_FF] = st.get("infight_kills", 0); pl[F.P_VK] = st.get("void_kills", 0)
        for n in st.get("enhancements") or []:
            if n in F.ENH:
                pl[F.P_H + F.ENH[n][0]] += F.ENH[n][1]
                if F.ENH[n][0] == F.H_DMG: pl[F.P_DMOD] += F.ENH[n][1]      # damage_mod에는 들어 있지 않다 (v0.8.6 기록)
        if st.get("enhancement_values"): pl[F.P_H:F.P_H + F.NH] = st["enhancement_values"]      # 시뮬레이터가 만든 JSON
        self.key = (st.get("fight_id"), st["turn"])
        if self.dodged[0] != self.key: self.dodged = (self.key, set())
        if self.born[0] != self.key[0] or st["turn"] < self.born[1]: self.born = (self.key[0], st["turn"], {})
        self.born = (self.key[0], st["turn"], self.born[2])      # 적마다 처음 본 턴
        iso = next((o for o in st.get("objectives", []) if o["type"] == "IsolateEntity" and OBJ_STATE.get(o["state"], 0) == 0), None)
        pl[F.P_DEAL] = next((int(o.get("param", 0)) for o in st.get("objectives", []) if o["type"] == "DealDamageToEntity" and OBJ_STATE.get(o["state"], 0) == 0), 0)
        if pl[F.P_DEAL]: pl[F.P_BOSS] = 1
        foes = sorted(e["index"] for e in st["entities"] if "definition_id" in e)
        self.at = {}
        k = 0
        for e in st["entities"]:
            if e["index"] == st["player_entity_index"]:
                pl[[F.P_X, F.P_Y, F.P_HP, F.P_MHP, F.P_BLK, F.P_EN, F.P_MEN, F.P_COMBO, F.P_MCOMBO]] = [
                    e["x"] + 1, e["y"] + 1, e["hp"], e["max_hp"], e["block"], e["energy"], e["max_energy"], e["combo"], e["max_combo"]]
                pl[F.P_BLEED] = e.get("bleeding") or 0
            elif e["playable_type"] == "Partner":
                pl[F.P_HX], pl[F.P_HY], pl[F.P_HHP] = e["x"] + 1, e["y"] + 1, e["hp"]
            elif e["hp"] > 0 and e["x"] >= 0 and k < MAX_E:
                t = ENEMY_ID.get(e["definition_id"])
                if t is None:
                    self.unknown.add("enemy:" + str(e["definition_id"])); t = ENEMY_ID["enemy_melee"]
                r = en[k]; k += 1
                r[F.N_ON], r[F.N_T], r[F.N_X], r[F.N_Y], r[F.N_F] = 1, t, e["x"] + 1, e["y"] + 1, FACING.get(e["facing"], 0)
                r[F.N_HP], r[F.N_MHP], r[F.N_BLK], r[F.N_STUN] = e["hp"], e["max_hp"], e["block"], e["stun"]
                if t == F.AGENT:                      # 요원의 4턴 주기와 이번 턴의 반격
                    c = AGENT_CARD.get(e.get("selected_card"))
                    if c is not None: self.born[2][e["index"]] = st["turn"] - c      # N_AGE는 아래에서 이 값으로 정한다
                    r[F.N_CNTR] = 25 * any(x["type"] == "Counter" for x in e.get("statuses") or [])
                d = e.get("damage")                   # 여러 번 때리는 적은 한 대의 피해가 온다 (게임 코드)
                if d is not None and e.get("selected_card") == "ppk_combo": d = round(3 * d)
                r[F.N_DM] = 100
                if F.EX[t, F.X_CNT]: r[F.N_DM] = min((80, 100, 120, 125, 150, 200), key=lambda m: abs(e["max_hp"] - ET[t, F.E_HP] * m / 100))      # 반격 피해의 배율은 최대 체력으로 짐작한다
                m = round(100 * e["max_hp"] / ET[t, F.E_HP])      # 방어도 배율도 최대 체력으로 짐작한다. 1.25배인 적 가운데 방어도까지 커지는 것은 간수뿐이다 (실제 기록)
                r[F.N_BM] = m if m >= 145 or str(e["definition_id"]).startswith("prison") else 100
                r[F.N_BOOST] = d - F.enemy_damage(r) // F.EH[t] if d is not None else 0
                r[F.N_ARMED] = int(e["attack_active"]); r[F.N_AUTO] = shots_left(e)      # gangster_rifle은 턴마다 3번
                r[F.N_INTENT] = {"summon": 1, "done": 2, "support": 3}.get(e.get("intent"), 0)
                if d is None and F.EX[t, F.X_ALT] and r[F.N_INTENT] == 0: r[F.N_INTENT] = 3      # 공격 대신 다른 행동을 하는 턴에는 피해 값이 없다 (실제 기록)
                r[F.N_DOWN] = int(bool(e.get("downed"))); r[F.N_BLEED] = e.get("bleeding") or 0
                r[F.N_DOT] = e.get("damage_per_turn", 0); r[F.N_VULN] = e.get("vulnerable", 0)
                if ET[t, F.E_RANK] == 2 and t != F.AGENT: pl[F.P_BOSS] = 1
                if e.get("statuses") is not None: r[F.N_DODGE] = sum(max(1, int(x.get("uses") or 0)) for x in e["statuses"] if x["type"] == "Dodge")
                elif F.EX[t, F.X_DODGE] and e["index"] not in self.dodged[1]: r[F.N_DODGE] = 1      # 상태가 오지 않으면 이번 턴에 때렸는지로 짐작한다
                r[F.N_ORD] = e["index"]; r[F.N_AGE] = 1 + st["turn"] - self.born[2].setdefault(e["index"], st["turn"])      # 관측에는 없고, 이 상태에서 앞을 내다볼 때 쓴다
                if iso: r[F.N_ISO] = int(e["isolate_target"] if e.get("isolate_target") is not None else foes.index(e["index"]) == iso.get("param", 0))
                if not r[F.N_DOWN] or (e["x"], e["y"]) not in self.at: self.at[e["x"], e["y"]] = e["index"]
        for x in st.get("statuses") or []:
            v, u, n = int(x.get("value") or 0), int(x.get("uses") or 0), int(x.get("turns") or 0)
            if x["type"] == "Dodge": pl[F.P_DODGE] += max(1, u)
            elif x["type"] == "Conditioning": pl[F.P_COND] += max(1, u)
            elif x["type"] in STATUS:
                s = STATUS[x["type"]]
                pl[F.P_ST + s] = 100 + max(1, u) if s in (F.S_FREE, F.S_DUP, F.S_BLEEDONE) or s == F.S_MULT and n <= 0 else (n if 0 < n < 99 else 99)
                pl[F.P_SV + s] = v if s == F.S_MULT else pl[F.P_SV + s] + v
        # 반격의 종류는 상태에 없으므로 이번 턴에 이 클래스가 낸 반격 카드로 안다. counter_effect가 있으면 그 값을 쓴다
        cf = (F.P_CDMG, F.P_CC, F.P_CSTUN, F.P_CBLEED, F.P_CDMOD, F.P_CKIND)
        if pl[F.P_CNT]:
            pl[F.P_CKIND] = 1
            if self.counter and self.counter[0] == (st.get("fight_id"), st["turn"]):
                cc = [F.C_CNT, F.C_CC, F.C_CSTUN, F.C_CBLEED, F.C_CDMOD, F.C_CKIND]
                pl[list(cf)] = CT[self.counter[1], cc]
                if self.counter[2] >= 0: pl[F.P_C0:F.P_C0 + 6] = CT[self.counter[2], cc]
        if st.get("counter_effect"): pl[list(cf)] = st["counter_effect"]
        pl[F.P_BNEXT] = st.get("damage_mod_next", 0); pl[F.P_RETN] = st.get("retain_cards", 0)
        self.px, self.py = int(pl[F.P_X]) - 1, int(pl[F.P_Y]) - 1
        for i, (x, y) in enumerate(st.get("spawn_markers", [])[:MAX_E]):
            marks[i, :3] = 1, x + 1, y + 1
        obj[:] = -1
        for o in st.get("objectives", []):
            j = OBJ_TYPE.get(o["type"])
            if j is not None:
                obj[j] = o.get("param", 0); obst[j] = OBJ_STATE.get(o["state"], 0)
                if j == 2: goal[:] = o["x"] + 1, o["y"] + 1
        # 손패는 시뮬레이터처럼 카드 번호순으로 놓고, 실제 손패 위치를 기억한다
        cards = [(self.card(c["name"]), i, c) for i, c in enumerate(st["hand"])]
        cards = sorted((c for c in cards if c[0] is not None), key=lambda c: c[:2])[:HAND]
        self.slots = [c[2] for c in cards]
        S.nh[0][0] = len(cards); S.nd[0][0] = st["draw_count"]; S.nc[0][0] = st["discard_count"]
        m = self.mask; m[:] = False; m[END_TURN] = True
        off = {(int(dx), int(dy)): q for q, (dx, dy) in enumerate(OFFS)}
        for s, (t, _, c) in enumerate(cards):
            hand[s] = t
            if c.get("unplayable") or CT[t, C_TGT] < 0 or (s and cards[s - 1][0] == t):
                continue
            for x, y in c["targets_xy"]:              # 무엇이 합법인지는 게임이 정한다
                if CT[t, F.C_TGT] == 1 and not CT[t, F.C_RANGED] and not CT[t, F.C_TAUNT] and self.blocked(grid, x + 1, y + 1): continue
                if CT[t, F.C_WALL] == 2 and grid[2 * self.py + 1 - y, 2 * self.px + 1 - x] == F.FLOOR: continue      # wall_jump_punch: 등 뒤가 벽이 아니면 헛친다 (실제 기록)
                q = CENTER if CT[t, C_TGT] == 0 else off.get((x - self.px, y - self.py))
                if q is not None: m[s * NT + q] = True
        F.encode(pl, en, grid, hand, S.nh[0], S.nd[0], S.nc[0], marks, obj, obst, goal, m, self.obs, self.thr, self.buf)
        base = OBS_DIM - NT * F.F_TILE - HAND * F.F_CARD
        for s, c in enumerate(self.slots):            # 상태 효과가 반영된 실제 비용
            if c.get("energy_cost") is not None: self.obs[base + s * F.F_CARD] = c["energy_cost"] / 3.0
        return self.obs, m

    def blocked(self, grid, x, y):
        """근접 공격은 사이에 낮은 장애물이 있으면 게임이 허락해도 빗나간다 (실제 기록 8번 모두)"""
        dx, dy = x - self.px - 1, y - self.py - 1
        m = max(abs(dx), abs(dy))
        return any(grid[self.py + 1 + dy * k // m, self.px + 1 + dx * k // m] != F.FLOOR for k in range(1, m)) if dx == 0 or dy == 0 else False

    def played(self, t, x, y):
        """공격한 적은 이번 턴의 회피를 썼다고 적어 둔다"""
        if CT[t, F.C_HITS] and (x, y) in self.at: self.dodged[1].add(self.at[x, y])

    def count(self, key, t):
        """이번 턴에 낸 반격 카드와 그 앞의 반격 카드를 기억한다"""
        self.counter = (key, t, self.counter[1] if self.counter and self.counter[0] == key else -1)

    def decode(self, a):
        if a == END_TURN:
            return {"type": "end_turn"}
        c = self.slots[a // NT]
        dx, dy = (int(v) for v in OFFS[a % NT])
        cmd = {"type": "play", "entry_id": c.get("entry_id"), "hand_index": c.get("hand_index"), "x": self.px + dx, "y": self.py + dy}
        t = int(self.S.hand[0][a // NT])
        if CT[t, F.C_CKIND]: self.count(self.key, t)
        self.played(t, cmd["x"], cmd["y"])
        kind = 0 if CT[t, F.C_FORCE] == 1 else 1 if CT[t, F.C_PDIR] == 5 else 2 if CT[t, F.C_THROW] == 5 else -1
        if kind >= 0:                                 # 칸을 하나 더 고르는 카드: 시뮬레이터와 같은 기준으로 고른다
            pl, en, grid = self.S.pl[0], self.S.en[0], self.S.grid[0]
            i = F.enemy_at(en, pl[F.P_X] + dx, pl[F.P_Y] + dy)
            if i >= 0:
                f = F.pick_dir(pl, en, grid, i, F.face_towards(0, 0, dx, dy, 0), kind, self.buf)
                ox, oy = (self.px, self.py) if kind == 2 else (self.px + dx, self.py + dy)
                to = [int(ox + F.DX[f]), int(oy + F.DY[f])]
                ok = [q["to"] for q in c.get("targets2") or [] if list(q["target"]) == [cmd["x"], cmd["y"]]]
                if f >= 0 and (not ok or to in [list(v) for v in ok[0]]): cmd["x2"], cmd["y2"] = to
        return cmd


def sim_to_json(S, mask, n=0):
    """시뮬레이터 상태를 모드가 보낼 JSON과 같은 모양으로 만든다. 모드 없이 변환 코드를 시험할 때 쓴다."""
    pl, en = S.pl[n], S.en[n]
    I = int
    names = list(FACING)
    ents = [dict(index=0, playable_type="Player", x=I(pl[F.P_X]) - 1, y=I(pl[F.P_Y]) - 1, hp=I(pl[F.P_HP]), max_hp=I(pl[F.P_MHP]), block=I(pl[F.P_BLK]),
                 bleeding=I(pl[F.P_BLEED]), energy=I(pl[F.P_EN]), max_energy=I(pl[F.P_MEN]), combo=I(pl[F.P_COMBO]), max_combo=I(pl[F.P_MCOMBO]), stun=0, facing="North")]
    if pl[F.P_HHP] > 0:
        ents.append(dict(index=90, playable_type="Partner", x=I(pl[F.P_HX]) - 1, y=I(pl[F.P_HY]) - 1, hp=I(pl[F.P_HHP]), max_hp=28, block=0, stun=0, facing="North"))
    for i, e in enumerate(en):
        if e[F.N_ON]:
            ents.append(dict(index=i + 1, playable_type="None", definition_id=ENEMIES[e[F.N_T]][0], x=I(e[F.N_X]) - 1, y=I(e[F.N_Y]) - 1, hp=I(e[F.N_HP]),
                             max_hp=I(e[F.N_MHP]), block=I(e[F.N_BLK]), stun=I(e[F.N_STUN]), downed=bool(e[F.N_DOWN]), bleeding=I(e[F.N_BLEED]), damage_per_turn=I(e[F.N_DOT]), vulnerable=I(e[F.N_VULN]), facing=names[e[F.N_F]], damage=I(F.enemy_damage(e) // F.EH[e[F.N_T]]),
                             attack_active=bool(e[F.N_ARMED] == 1), auto_attacks_left=I(e[F.N_AUTO]), intent=("attack", "summon", "done", "support")[e[F.N_INTENT]],
                             isolate_target=bool(e[F.N_ISO]), statuses=[dict(type="Dodge", turns=1, uses=1, value=0)] * int(e[F.N_DODGE] > 0) + [dict(type="Counter", turns=1, uses=0, value=0)] * int(e[F.N_CNTR] > 0)))
            if e[F.N_T] == F.AGENT and e[F.N_AGE] > 0:      # 요원은 이번 턴의 카드로 4턴 주기를 안다
                ents[-1]["selected_card"] = card = ("ppk_combo", "ai_renegade_attack", "ai_push_all", "ai_renegade_spawn")[e[F.N_AGE] % 4]
                if card == "ppk_combo": ents[-1]["damage"] = I(F.enemy_damage(e)) / 3
    nh = I(S.nh[n, 0])
    hand = []
    for s in range(nh):
        c = I(S.hand[n, s])
        q = s                              # 같은 카드는 첫 장의 마스크를 공유한다
        while q > 0 and S.hand[n, q - 1] == c: q -= 1
        t = [[I(pl[F.P_X]) - 1 + I(dx), I(pl[F.P_Y]) - 1 + I(dy)] for k, (dx, dy) in enumerate(OFFS) if q < HAND and mask[q * NT + k]]
        hand.append(dict(name=CARDS[c][0], entry_id=100 + s, hand_index=s, energy_cost=I(F.card_cost(pl, S.hand[n], S.nh[n], c)),
                         unplayable=bool(CT[c, C_TGT] < 0), targets_xy=t))
    sts = [dict(type=a, turns=0, uses=I(v), value=0) for a, v in (("Dodge", pl[F.P_DODGE]), ("Conditioning", pl[F.P_COND])) if v]
    for a, s in STATUS.items():
        t = I(pl[F.P_ST + s])
        if t: sts.append(dict(type=a, turns=t if t < 99 else 0, uses=t - 100 if t > 99 else 0, value=I(pl[F.P_SV + s])))
    T, ST = list(OBJ_TYPE), ["Active", "Completed", "Failed"]
    objs = [dict(type=T[j], param=I(S.obj[n, j]), state=ST[S.obst[n, j]], **(dict(x=I(S.goal[n, 0]) - 1, y=I(S.goal[n, 1]) - 1) if j == 2 else {}))
            for j in range(NO) if S.obj[n, j] >= 0]
    if pl[F.P_DEAL]: objs.append(dict(type="DealDamageToEntity", param=I(pl[F.P_DEAL]), state="Active"))
    W = GS - 2
    return dict(status="in_combat", width=W, height=W, tiles=S.grid[n, 1:-1, 1:-1].ravel().tolist(), turn=I(pl[F.P_TURN]), player_entity_index=0,
                entities=ents, hand=hand, draw_count=I(S.nd[n, 0]), discard_count=I(S.nc[n, 0]), counter_count=I(pl[F.P_CNT]), enhancement_values=[I(v) for v in pl[F.P_H:F.P_H + F.NH]], energy_next=I(pl[F.P_ENEXT]), damage_mod=I(pl[F.P_DMOD]), statuses=sts, damage_mod_next=I(pl[F.P_BNEXT]), retain_cards=I(pl[F.P_RETN]),
                counter_effect=[I(pl[j]) for j in (F.P_CDMG, F.P_CC, F.P_CSTUN, F.P_CBLEED, F.P_CDMOD, F.P_CKIND)],
                damage_taken=I(pl[F.P_HURT]), infight_kills=I(pl[F.P_FF]), void_kills=I(pl[F.P_VK]), objectives=objs,
                spawn_markers=[[I(m[1]) - 1, I(m[2]) - 1] for m in S.marks[n] if m[0]])
