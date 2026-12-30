"""시뮬레이터 v3로 학습한 모델이 실제 게임을 플레이한다.

python play_v3.py            fits_v3_model.pt로 플레이
python play_v3.py --follow   게임 화면의 "AI 켜기" 버튼에 따라 움직인다 (모드가 창 없이 실행한다)
python play_v3.py --check    모델 없이, 쓸 수 있는 카드를 골고루 써 보며 모드가 제대로 동작하는지 확인

매 행동의 상태와 결과를 v3_log.jsonl에 남긴다. 이 파일로 게임과 시뮬레이터의 차이를 찾을 수 있다.
"""
import argparse
import json
import os
import random
import time

import numpy as np

import fits_sim
from fits_bridge import CARD_ID, Observer
from fits_deck import RewardAdvisor
from fits_run import RunPilot
from fits_env import FightsInTightSpacesEnv
from fits_sim import END_TURN, HAND, NT, OFFS

MODEL_PATH = "fits_v3_model.pt"
LOG_PATH = "v3_log.jsonl"
REQUIRED = ("tiles", "draw_count", "discard_count", "spawn_markers", "damage_mod", "statuses")
MAX_ACTIONS_PER_FIGHT = 300
TURN_ENDERS = ("false_surrender", "nifty")  # 쓰면 턴이 바로 끝나는 카드
LIVE_RULES = (1, 1, 1, 2, 0, 0, 1, 3)  # 실제 기록으로 맞춘 시뮬레이터 규칙 (replay_log.py와 같은 값)


def stand_in(card, block):
    """v3 표에 없는 Commit(move_lose_block)을 표에 있는 emergency_move로 보여 준다. 둘 다 기력 0, 2칸 이동이다.
    Commit은 방어도를 모두 없애므로, 방어도가 있을 때는 쓰지 않게 한다."""
    if card["name"] != "move_lose_block" or card["name"] in CARD_ID:
        return card
    return {**card, "name": "emergency_move", "targets_xy": [] if block > 0 else card["targets_xy"]}


def avoid_downed(card, downed):
    """이동 카드로 쓰러진 적 위에 올라서지 않게 한다. 그 위에서 턴을 끝내면 적이 일어나려다 매번 5 피해를 준다 (실제 기록 5번).
    공격 카드는 쓰러진 적을 노릴 수 있어야 하므로 그대로 둔다."""
    if card.get("card_type") not in ("Move", "Special"):
        return card
    return {**card, "targets_xy": [t for t in card["targets_xy"] if tuple(t) not in downed]}


def clean_state(st):
    """모델에게 보여 줄 상태. 위치를 읽지 못한 Collect 목표와, 바닥이 아닌 칸을 가리키는 가짜 증원 표시는 뺀다."""
    objectives = [o for o in st.get("objectives", []) if o["type"] != "Collect" or "x" in o]
    markers = [[x, y] for x, y in st["spawn_markers"] if st["tiles"][y * st["width"] + x] == 1]
    player = next(e for e in st["entities"] if e["index"] == st["player_entity_index"])
    downed = {(e["x"], e["y"]) for e in st["entities"] if e["hp"] > 0 and e.get("downed")}
    hand = [avoid_downed(stand_in(c, player["block"]), downed) for c in st["hand"]]
    return {**st, "objectives": objectives, "spawn_markers": markers, "hand": hand}


def had_effect(before, after, entry_id):
    """카드를 쓴 뒤 기력과 그 카드 말고 달라진 것이 있는가. 처음 쓰는 카드가 제대로 동작하는지 찾는 데 쓴다."""
    def board(st):
        entities = [{k: v for k, v in e.items() if k not in ("energy", "facing")} for e in st["entities"]]
        extra = [st.get(k) for k in ("turn", "statuses", "damage_mod", "damage_mod_next", "energy_next", "counter_count")]
        return entities, extra

    def cards(st):
        return sorted((c["entry_id"], c["name"], c["energy_cost"]) for c in st["hand"] if c["entry_id"] != entry_id)

    def energy(st):
        return next((e["energy"] for e in st["entities"] if e["index"] == st["player_entity_index"]), 0)
    if after.get("status") != "in_combat" or after.get("fight_id") != before.get("fight_id"):
        return True
    return board(before) != board(after) or cards(before) != cards(after) or energy(after) > energy(before)


class CheckPolicy:
    """아직 써 보지 않은 카드를 먼저 쓴다."""

    def __init__(self):
        self.used = {}

    def __call__(self, observer, obs, mask):
        actions = [int(a) for a in mask.nonzero()[0] if a != END_TURN]
        if not actions:
            return END_TURN
        name = {a: observer.slots[a // NT]["name"] for a in actions}
        least = min(self.used.get(n, 0) for n in name.values())
        choice = random.choice([a for a in actions if self.used.get(name[a], 0) == least])
        self.used[name[choice]] = self.used.get(name[choice], 0) + 1
        return choice


class ModelPolicy:
    """첫 시도는 가장 좋은 행동만 고른다. 같은 전투를 다시 할 때는 temperature만큼 모델의 확률을 고르게 펴서 뽑는다."""

    def __init__(self, path, search=True):
        import torch
        from fits_net import load_net
        from fits_search import Search
        self.torch = torch
        self.net, _ = load_net(path)
        self.temperature = 0.0
        self.search = Search(self.net) if search else None

    def look_ahead(self, observer, st, obs, mask):
        """시뮬레이터에서 끝까지 두어 보고 고른다. 문제가 생기면 모델이 바로 고른 행동으로 계속한다"""
        if self.search is None:
            return self(observer, obs, mask)
        try:
            return self.search.choose(observer, st, obs, mask, bold=self.temperature > 0)
        except Exception as error:
            print(f"  [알림] 미리 두어 보기를 끄고 계속합니다: {type(error).__name__}: {error}", flush=True)
            self.search = None
            return self(observer, obs, mask)

    def __call__(self, observer, obs, mask):
        torch = self.torch
        with torch.no_grad():
            logits, _ = self.net(torch.as_tensor(obs)[None], torch.as_tensor(mask)[None])
        if self.temperature <= 0:
            return int(logits[0].argmax())
        probs = torch.softmax(logits[0] / self.temperature, 0).tolist()
        return random.choices(range(len(probs)), probs)[0]


def retry_temperature(attempt):
    """1번째 0, 2번째 1.5, 3번째부터는 2.0 (더 올리면 시뮬레이터 승률이 떨어진다)"""
    return 0.0 if attempt <= 1 else min(1.0 + 0.5 * (attempt - 1), 2.0)


def past_attempts(path):
    """지난 실행까지 포함해, 전투(맵과 시드)마다 끝까지 해 본 횟수"""
    count = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if '"attempt"' in line and '"result": {"id"' in line:
                    row = json.loads(line)
                    key = (row["level_id"], row["seed"])
                    count[key] = max(count.get(key, 0), row["attempt"])
    return count


def live_copy(observer):
    """지금 상태의 복사본 (pl, en, grid, hand, nh, draw, nd, disc, nc, rules)과 플레이어에서의 거리"""
    S = observer.S
    arrays = [a[0].copy() for a in (S.pl, S.en, S.grid, S.hand, S.nh, S.draw, S.nd, S.disc, S.nc, S.rules)]
    pl, en, grid = arrays[:3]
    arrays[5][:] = 0      # 뽑을 카드의 순서는 알 수 없다
    arrays[9][:len(LIVE_RULES)] = LIVE_RULES
    dist = np.zeros((fits_sim.GS, fits_sim.GS), np.int32)
    fits_sim.bfs(pl, en, grid, pl[fits_sim.P_X], pl[fits_sim.P_Y], dist, False)
    return arrays, dist


def dies_by_card(observer, action):
    """이 카드를 쓰면 바로 죽는가 (적의 반격, 반격에 밀려 추락하거나 부딪히는 경우 등). 시뮬레이터로 복사본에서 한 번 써 본다."""
    arrays, dist = live_copy(observer)
    fits_sim.play_card(*arrays, action // NT, action % NT, dist, np.zeros((12, 2), np.int32))
    return arrays[0][fits_sim.P_HP] <= 0


def informant_position(st):
    """정보원(부가 목표 IsolateEntity의 대상)을 아직 살려 둬야 하면 그 위치, 아니면 None.
    다른 적을 모두 쓰러뜨리면 게임이 목표를 Complete로 바꾸고, 그 뒤에는 쓰러뜨려도 된다."""
    if not any(o["type"] == "IsolateEntity" and o["state"] == "Active" for o in st.get("objectives", [])):
        return None
    enemies = [e for e in st["entities"] if e["faction"] == "Enemies" and e["hp"] > 0]
    target = next((e for e in enemies if e.get("isolate_target")), None)
    if target is None or len(enemies) == 1 and not st["spawn_markers"]:
        return None
    return target["x"], target["y"]


def hurts_informant(observer, action, position):
    """이 카드가 정보원을 해치는가. HP가 절반을 넘으면 피해를 주는 것도, 30%를 넘으면 쓰러뜨리는 것도 피한다.
    그보다 위험하면 이기는 것이 먼저이므로 막지 않는다 (시뮬레이터에서 승률을 2~5%p만 잃는 기준)."""
    F = fits_sim
    arrays, dist = live_copy(observer)
    pl, en = arrays[:2]
    share = pl[F.P_HP] / max(1, pl[F.P_MHP])
    row = F.enemy_at(en, position[0] + 1, position[1] + 1)
    if row < 0 or share <= 0.3:
        return False
    hp = en[row, F.N_HP]
    F.play_card(*arrays, action // NT, action % NT, dist, np.zeros((12, 2), np.int32))
    left = en[row, F.N_HP] if en[row, F.N_ON] else 0
    dies = left <= en[row, F.N_BLEED] + en[row, F.N_DOT]
    return bool(dies or share > 0.5 and (left < hp or counter_kills(arrays, row)))


def counter_kills(arrays, row):
    """방금 쓴 반격 카드가, 나를 겨눈 정보원이 때릴 때 정보원을 쓰러뜨리는가 (실제 기록: 소총수 정보원이 반격 두 번에 쓰러졌다)."""
    F = fits_sim
    pl, en, grid = arrays[:3]
    target = en[row]
    reach = {0: 0, 2: 2, 4: 20}.get(int(pl[F.P_CKIND]), 1)
    gap = abs(pl[F.P_X] - target[F.N_X]) + abs(pl[F.P_Y] - target[F.N_Y])
    if not pl[F.P_CNT] or target[F.N_ARMED] != 1 or gap > reach or pl[F.P_CKIND] == 4 and gap < 2:
        return False
    if not F.hits_friend(pl, en, grid, target[F.N_T], target[F.N_X], target[F.N_Y], target[F.N_F], np.zeros((12, 2), np.int32)):
        return False
    return pl[F.P_CDMG] + pl[F.P_CC] * pl[F.P_COMBO] + pl[F.P_DMOD] >= target[F.N_HP] + target[F.N_BLK]


class Player:
    def __init__(self, env, policy, log, attempts, vary=True):
        self.env, self.policy, self.log = env, policy, log
        self.attempts, self.vary = attempts, vary
        self.observer = Observer()
        self.reported = set()
        self.moves = [0, 0]  # 성공, 시도
        self.no_effect = {}  # 카드 이름 -> 써도 달라진 것이 없던 횟수
        self.keep_going = lambda: True  # 거짓이 되면 하던 행동까지만 하고 멈춘다

    def choose(self, st, banned):
        seen = clean_state(st)
        obs, mask = self.observer.encode(seen)
        search = getattr(self.policy, "search", None)
        if search:
            search.memory.update(st)
        mask = mask.copy()
        for slot, card in enumerate(self.observer.slots[:HAND]):
            for q in range(NT):
                a = slot * NT + q
                if mask[a]:      # decode는 고른 행동에만 부른다. 부를 때마다 이번 턴에 낸 반격 카드로 기억하기 때문이다
                    x, y = self.observer.px + int(OFFS[q][0]), self.observer.py + int(OFFS[q][1])
                    mask[a] = (card["entry_id"], x, y) not in banned
        for name in sorted(self.observer.unknown - self.reported):
            print(f"  [알림] v3가 모르는 이름입니다: {name}", flush=True)
            self.reported.add(name)
        pick = getattr(self.policy, "look_ahead", None) or (lambda observer, _, obs, mask: self.policy(observer, obs, mask))
        action = pick(self.observer, seen, obs, mask)
        informant = informant_position(st)
        while action != END_TURN:
            name = self.observer.slots[action // NT]["name"]
            if dies_by_card(self.observer, action):
                print(f"  [안전장치] '{name}'을(를) 쓰면 반격이나 추락으로 바로 죽으므로 다른 행동을 고릅니다.", flush=True)
            elif informant and hurts_informant(self.observer, action, informant):
                print(f"  [정보원] '{name}'이(가) 정보원을 다치게 하므로 다른 행동을 고릅니다.", flush=True)
            else:
                break
            mask[action] = False
            action = pick(self.observer, seen, obs, mask)
        return self.observer.decode(action)

    def send_card(self, cmd, timeout=3.0):
        second = f"&x2={cmd['x2']}&y2={cmd['y2']}" if "x2" in cmd else ""      # 던지거나 밀어낼 칸
        self.env._get(f"/action/play?entry={cmd['entry_id']}&x={cmd['x']}&y={cmd['y']}{second}")
        t0 = time.time()
        while time.time() - t0 < timeout:
            time.sleep(0.1)
            res = self.env._get("/last_result")
            if res.get("message") != "queued":
                return res
        return {"ok": False, "error": "no_answer"}

    def play_card(self, st, cmd):
        env = self.env
        card = next(c for c in st["hand"] if c["entry_id"] == cmd["entry_id"])
        before, enemies = env._extract_player_and_enemies(st)
        res = self.send_card(cmd)
        text = f"'{card['name']}' → ({cmd['x']},{cmd['y']})"
        if not res.get("ok"):
            return st, res, text + f" [게임이 거절: {res.get('reason') or res.get('error')}]"
        time.sleep(env.step_wait)
        if card["name"].removesuffix("_upgrade") in TURN_ENDERS:
            after_st = env._wait_for_turn_advance(st["turn"])
        else:
            after_st = env._wait_until_settled()
        after, after_enemies = env._extract_player_and_enemies(after_st)
        if not env._fight_result(after_st) and after:
            text += f" 기력 {before['energy']}→{after['energy']}, 콤보 {before['combo']}→{after['combo']}"
            hit = sum(e["hp"] for e in enemies) - sum(e["hp"] for e in after_enemies)
            if hit > 0:
                text += f", 피해 {hit}"
            if self.is_move(st, card, before):
                arrived = (after["x"], after["y"]) == (cmd["x"], cmd["y"])
                self.moves[0] += arrived
                self.moves[1] += 1
                text += f", 이동 ({before['x']},{before['y']})→({after['x']},{after['y']})"
                text += "" if arrived else " [이동 확인 필요]"
        return after_st, res, text

    @staticmethod
    def is_move(st, card, player):
        """합법 칸이 모두 빈 칸이면 이동 카드다."""
        taken = {(e["x"], e["y"]) for e in st["entities"] if e["hp"] > 0}
        return bool(card["targets_xy"]) and not any(tuple(t) in taken for t in card["targets_xy"])

    def end_turn(self, st):
        env, turn = self.env, st.get("turn", 0)
        time.sleep(0.5)
        env._get("/action/end_turn")
        time.sleep(env.step_wait)
        after = env._wait_for_turn_advance(turn)
        return after, {"ok": True}, "턴 종료"

    def fight(self):
        """한 판을 플레이하고 (결과, 마지막 상태)를 돌려준다."""
        env = self.env
        env.reset()
        st = env._last_state
        if st.get("status") == "in_combat" and st.get("busy"):      # 첫 턴에 적이 아직 자리를 옮기는 중이다 (실제 기록 4번)
            st = env._last_state = env._wait_until_settled()
        if st.get("status") != "in_combat":
            return {"outcome": "no_fight"}
        missing = [k for k in REQUIRED if st.get(k) is None]
        if missing:
            raise SystemExit(f"게임에 예전 버전의 모드가 설치되어 있습니다(없는 정보: {', '.join(missing)}). "
                             "게임을 완전히 끄고 이 폴더의 build_and_install.bat을 다시 실행해 주세요.")
        key = (st.get("level_id"), st.get("seed"))
        attempt = self.attempts.get(key, 0) + 1
        self.policy.temperature = retry_temperature(attempt) if self.vary else 0.0
        info = {"attempt": attempt, "temperature": self.policy.temperature}
        if attempt > 1:
            how = "전과 조금 다르게 움직입니다" if self.policy.temperature > 0 else "전과 같은 방식으로 움직입니다"
            print(f"  이 전투의 {attempt}번째 시도입니다. {how}.", flush=True)
        banned, turn, stuck, failures = set(), st["turn"], 0, 0
        for _ in range(MAX_ACTIONS_PER_FIGHT):
            if not self.keep_going():
                return {"outcome": "paused"}
            if st["turn"] != turn:
                banned, turn, failures = set(), st["turn"], 0
            player, enemies = env._extract_player_and_enemies(st)
            if not enemies or not player:
                cmd = {"type": "end_turn"}
            else:
                cmd = {"type": "end_turn"} if failures >= 3 else self.choose(st, banned)
            before = st
            if cmd["type"] == "play":
                st, res, text = self.play_card(st, cmd)
                effect = bool(res.get("ok")) and had_effect(before, st, cmd["entry_id"])
                stayed = any(c["entry_id"] == cmd["entry_id"] for c in st.get("hand", []))
                res = {**res, "effect": effect}
                if not res.get("ok") or (stayed and not effect):
                    banned.add((cmd["entry_id"], cmd["x"], cmd["y"]))
                    failures += 1
                if res.get("ok") and not effect:
                    text += " [카드가 그대로 남음]" if stayed else " [효과 확인 필요]"
                    name = next(c["name"] for c in before["hand"] if c["entry_id"] == cmd["entry_id"])
                    self.no_effect[name] = self.no_effect.get(name, 0) + 1
            else:
                st, res, text = self.end_turn(st)
            self.log.write(json.dumps({"state": before, "command": cmd, "result": res, **info}, ensure_ascii=False) + "\n")
            self.log.flush()

            result = env._fight_result(st)
            if not result and st.get("status") != "in_combat":
                st = env._poll(lambda s: s.get("status") == "in_combat", 3.0)
                result = env._fight_result(st)
            hp = result["player_hp"] if result else (env._extract_player_and_enemies(st)[0] or {}).get("hp", 0)
            left = result["enemies"] if result else len(env._extract_player_and_enemies(st)[1])
            print(f"[T{turn}] {text} | 내HP {hp} | 적 {left}명", flush=True)
            if result:
                self.attempts[key] = attempt
                self.log.write(json.dumps({"result": result, "level_id": key[0], "seed": key[1], **info}, ensure_ascii=False) + "\n")
                return result
            if st.get("status") != "in_combat":
                return {"outcome": "unknown"}
            stuck = stuck + 1 if cmd["type"] == "end_turn" and st["turn"] == turn else 0
            if stuck >= 3 or st["turn"] > env.max_turns:
                break
        return {"outcome": "timeout"}


def follow(player, attempts_per_fight=5, limit=None):
    """게임 화면의 버튼이 켜져 있는 동안, 전투가 시작되면 플레이하고 이기면 다음 전투를 기다린다. 게임이 꺼지면 끝난다."""
    env = player.env
    advisor = RewardAdvisor(env, player.log)
    pilot = RunPilot(env, player.log, advisor.scorer)
    count = {"win": 0, "loss": 0}
    finished, retry, tries, waiting, on, lost = 0, False, 0, False, False, 0

    def control(query=""):
        return env._get("/control" + query, timeout=3)
    player.keep_going = lambda: control()["on"]
    while limit is None or sum(count.values()) < limit:
        try:
            state = control("?ready=1")
            lost = 0
            advisor.check()
            if not state["on"]:
                if on:
                    env._get("/speed?scale=1")
                on = waiting = retry = False
                time.sleep(0.3)
                continue
            on = True
            st = env._get("/state")
            fight = st.get("fight_id") or 0
            seen, enemies = env._extract_player_and_enemies(st)
            fighting = (st.get("status") == "in_combat" and state["age_ms"] < 2000 and fight > finished
                        and st.get("is_player_turn") and seen and seen["hp"] > 0 and enemies)
            if not fighting and not retry:
                if state.get("pilot"):      # "끝까지 자동": 지도, 이벤트, 상점, 보상도 AI가 고른다
                    pilot.step()
                    time.sleep(0.3)
                    continue
                if not waiting:
                    print("전투를 기다립니다. 전투가 시작되면 AI가 움직입니다.", flush=True)
                waiting = True
                time.sleep(0.5)
                continue
            waiting = False
            advisor.note(st)
            env._first_reset = not retry      # 참이면 지금 전투를 이어서 하고, 거짓이면 전투를 처음부터 다시 한다
            tries = tries + 1 if retry else 1
            print("--- 전투를 다시 시작합니다 ---" if retry else "--- 전투 시작 ---", flush=True)
            retry = False
            outcome = player.fight()["outcome"]
            if outcome == "paused" or outcome == "no_fight":
                continue
            finished = max(finished, env._fight_id or 0) if outcome in count else finished
            if outcome in count:
                count[outcome] += 1
            name = {"win": "승리", "loss": "패배"}.get(outcome, "결과 확인 못함")
            print(f"=> {name} | {count['win']}승 {count['loss']}패", flush=True)
            if outcome in ("loss", "timeout"):
                retry = tries < attempts_per_fight
                if not retry:
                    print(f"이 전투를 {tries}번 했지만 이기지 못해 AI를 끕니다. 더 하려면 게임에서 전투를 다시 시작한 뒤 AI를 켜 주세요.", flush=True)
                    control("?on=0")
        except OSError:      # 게임이 꺼졌거나 잠깐 대답이 없는 경우
            lost += 1
            if lost >= 5:
                return
            time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="모델 없이 모드 동작만 확인")
    ap.add_argument("--games", type=int, default=0, help="플레이할 판 수 (기본: 모델 5판, 확인 2판)")
    ap.add_argument("--speed", type=float, default=5.0, help="게임 배속")
    ap.add_argument("--heal", action="store_true", help="매 판을 최대 HP로 시작 (기본: 게임의 현재 HP 그대로)")
    ap.add_argument("--stop-on-win", action="store_true", help="이기면 멈추고 승리 화면을 그대로 둔다 (게임을 이어서 진행할 때)")
    ap.add_argument("--no-search", action="store_true", help="미리 두어 보지 않고 모델이 바로 고른 행동을 쓴다")
    ap.add_argument("--no-vary", action="store_true", help="같은 전투를 다시 할 때도 가장 좋은 행동만 고른다")
    ap.add_argument("--follow", action="store_true", help="게임 화면의 AI 버튼에 따라 움직인다")
    args = ap.parse_args()
    if not args.check and not os.path.exists(MODEL_PATH):
        raise SystemExit(f"{MODEL_PATH}가 없습니다. Colab에서 받은 모델을 이 폴더에 넣거나 run_v3_check.bat으로 모드만 확인해 주세요.")

    if fits_sim.NO_NUMBA and not args.check and not args.no_search:
        print(f"[알림] numba를 쓸 수 없어 미리 두어 보지 않고 플레이합니다. 승률이 조금 낮습니다. FITS_update.bat을 열면 설치합니다. ({fits_sim.NO_NUMBA})", flush=True)
        args.no_search = True
    policy = CheckPolicy() if args.check else ModelPolicy(MODEL_PATH, search=not args.no_search)
    if getattr(policy, "search", None):
        print("미리 두어 볼 준비를 합니다. 처음 한 번은 1~2분 걸릴 수 있습니다.", flush=True)
        policy.search.warm_up()
    env = FightsInTightSpacesEnv(time_scale=args.speed, verbose=False, auto_heal=args.heal)
    count = {"win": 0, "loss": 0}
    other = 0
    attempts = past_attempts(LOG_PATH)
    with open(LOG_PATH, "a", encoding="utf-8") as log:
        player = Player(env, policy, log, attempts,
                        vary=not args.check and not args.no_vary)
        try:
            if args.follow:
                print("준비가 끝났습니다.", flush=True)
                follow(player, limit=args.games or None)
                return
            try:
                busy = env._get("/control").get("on")
            except OSError:
                busy = False
            if busy:
                raise SystemExit("게임 화면의 버튼으로 AI가 이미 켜져 있습니다. 게임에서 끄고 다시 실행해 주세요.")
            for game in range(1, (args.games or (2 if args.check else 5)) + 1):
                print(f"\n--- {game}번째 판 ---", flush=True)
                result = player.fight()
                outcome = result["outcome"]
                if outcome == "no_fight":
                    print("전투 화면이 아닙니다. 게임에서 전투에 들어간 뒤 다시 실행해 주세요.")
                    break
                if outcome in count:
                    count[outcome] += 1
                else:
                    other += 1
                name = {"win": "승리", "loss": "패배"}.get(outcome, "결과 확인 못함")
                print(f"=> {name} (판정: {result.get('source', outcome)}) | {count['win']}승 {count['loss']}패 {other}무 "
                      f"| 이동 카드 성공 {player.moves[0]}/{player.moves[1]}", flush=True)
                if args.stop_on_win and outcome == "win":
                    print("이겼으므로 멈춥니다. 게임 화면에서 이어서 진행해 주세요.")
                    break
        except KeyboardInterrupt:
            print("\n중단했습니다.")
    if player.no_effect:
        print("효과가 보이지 않은 카드: " + ", ".join(f"{name} {n}번" for name, n in sorted(player.no_effect.items())))
    print(f"기록: {os.path.abspath(LOG_PATH)}")


if __name__ == "__main__":
    main()
