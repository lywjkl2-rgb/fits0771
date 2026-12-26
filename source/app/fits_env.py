import json
from collections import deque
import time
import urllib.request
import numpy as np
import gymnasium as gym
from gymnasium import spaces

BASE_URL = "http://127.0.0.1:8765"
MAX_HAND = 8
MAX_ENEMIES = 6

class FightsInTightSpacesEnv(gym.Env):
    """
    FITS 강화학습 환경 v0.8.5 (부가목표 추적 + 최우선 보상)
    - 무효 행동 반복 방지: 사용해도 상태(에너지/체력/적 HP/위치)가 안 바뀌는 카드는
      해당 턴 동안 자동 제외하고 다른 카드나 '턴 종료'로 진행 -> 무승부(최대스텝) 대폭 감소
    """
    def __init__(self, time_scale=5.0, step_wait=0.45, auto_heal=True, verbose=True, max_steps=150, max_turns=25):
        super().__init__()
        self.time_scale = time_scale
        self.step_wait = step_wait
        self.auto_heal = auto_heal
        self.verbose = verbose
        self.max_steps = max_steps
        self.max_turns = max_turns

        self.num_play_actions = MAX_HAND * MAX_ENEMIES
        self.end_turn_action = self.num_play_actions
        self.action_space = spaces.Discrete(self.num_play_actions + 1)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(71,), dtype=np.float32)

        self._last_state = None
        self._steps_in_episode = 0
        self._effective_steps = 0
        self._global_steps = 0
        self._episode = 0
        self._ep_reward = 0.0
        self._first_reset = True

        self._blocked_this_turn = set()
        self._played_slots_this_turn = set()
        self._last_turn_seen = -1
        self._noop_streak = 0
        self._end_turn_fail_streak = 0

        self._wins = 0
        self._losses = 0
        self._timeouts = 0
        self._recent_outcomes = deque(maxlen=20)
        self._decisive_since_tune = 0
        self._dmg_penalty = 0.6
        self._hp_bonus_max = 15.0
        self._prev_obj_states = {}
        self._obj_completed_total = 0
        self._obj_seen_total = 0
        self._ep_obj_printed = False
        self._fight_id = None
        self._ignore_busy = False
        self._busy_stuck = 0

    def _get(self, path, timeout=5):
        with urllib.request.urlopen(BASE_URL + path, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def _state_signature(self, st):
        player, enemies = self._extract_player_and_enemies(st)
        p_sig = (
            player["hp"], player["block"], player["energy"], player["combo"], player["tile_index"]
        ) if player else None
        e_sig = tuple((e["tile_index"], e["hp"], e["block"]) for e in enemies)
        return (st.get("turn", 0), p_sig, e_sig)

    def _extract_player_and_enemies(self, st):
        player = None
        enemies = []
        for e in st.get("entities", []):
            if e.get("playable_type") == "PlayerControlled":
                if player is None or e.get("hp", 0) > player.get("hp", 0):
                    player = e
            elif e.get("faction") == "Enemies" and e.get("hp", 0) > 0:
                enemies.append(e)
        return player, enemies

    def _fight_result(self, st):
        """지금 학습 중인 전투가 끝났으면 브릿지가 기록한 결과, 아니면 None."""
        last = st.get("last_fight")
        if last and self._fight_id and last.get("id") == self._fight_id:
            return last
        return None

    def _poll(self, done, timeout):
        """done(st)가 참이 되거나 전투가 끝나거나 시간이 다 될 때까지 상태를 읽는다."""
        t0 = time.time()
        last_st = None
        while time.time() - t0 < timeout:
            try:
                st = self._get("/state")
                last_st = st
                if self._fight_result(st) or done(st):
                    return st
            except Exception as e:
                if self.verbose:
                    print(f"  [통신 재시도] {e}", flush=True)
            time.sleep(0.15)
        return last_st if last_st is not None else {"status": "timeout"}

    def _wait_for_ready_combat(self, timeout=8.0):
        """새 전투가 시작되어 내 차례가 될 때까지 기다린다."""
        def ready(st):
            player, enemies = self._extract_player_and_enemies(st)
            return (st.get("status") == "in_combat" and player and player.get("hp", 0) > 0
                    and len(enemies) >= 1 and st.get("is_player_turn"))
        return self._poll(ready, timeout)

    def _wait_until_settled(self, timeout=8.0):
        """앞 행동의 애니메이션과 피해가 다 끝나 상태가 더 바뀌지 않을 때까지 기다린다."""
        seen = {"sig": None, "same": 0, "busy": False}

        def settled(st):
            if st.get("status") != "in_combat":
                return False
            busy = bool(st.get("busy")) and not self._ignore_busy
            sig = self._state_signature(st)
            seen["same"] = seen["same"] + 1 if sig == seen["sig"] else 0
            seen["sig"], seen["busy"] = sig, busy
            _, enemies = self._extract_player_and_enemies(st)
            if busy or not (st.get("is_player_turn") or not enemies):
                return False
            # 진행 중 표시를 믿을 수 없으면 더 오래 같은 상태인지 본다
            return seen["same"] >= (4 if self._ignore_busy or "busy" not in st else 1)

        st = self._poll(settled, timeout)
        if seen["busy"] and seen["same"] >= 10 and not self._fight_result(st):
            self._busy_stuck += 1
            if self._busy_stuck >= 3 and not self._ignore_busy:
                self._ignore_busy = True
                print("  [알림] 게임의 '동작 중' 표시가 풀리지 않아, 상태 변화만 보고 진행합니다.", flush=True)
        else:
            self._busy_stuck = 0
        return st

    def _wait_for_turn_advance(self, prev_turn, timeout=8.0):
        def advanced(st):
            # 적이 0명이어도 적 차례가 진행 중이면 전투 종료나 다음 턴을 기다린다
            return (st.get("status") == "in_combat" and st.get("turn", prev_turn) != prev_turn
                    and st.get("is_player_turn"))
        st = self._poll(advanced, timeout)
        if self._fight_result(st) or st.get("status") != "in_combat" or st.get("turn", prev_turn) == prev_turn:
            return st
        return self._wait_until_settled()

    def _build_valid_actions(self, st):
        cur_turn = st.get("turn", 0)
        if cur_turn != self._last_turn_seen:
            self._blocked_this_turn.clear()
            self._played_slots_this_turn.clear()
            self._last_turn_seen = cur_turn
            self._noop_streak = 0

        # 연속 3번 아무 변화 없으면 강제로 턴 종료
        if self._noop_streak >= 3:
            return [("end_turn",)]

        player, enemies = self._extract_player_and_enemies(st)
        hand = st.get("hand", [])
        energy = player["energy"] if player else 0
        combo = player["combo"] if player else 0

        valid = []
        for slot, card in enumerate(hand[:MAX_HAND]):
            if card.get("unplayable"):
                continue
            cost = card.get("energy_cost", 99)
            combo_cost = card.get("combo_cost", 0)
            if energy >= cost and combo >= combo_cost:
                cname = card.get("name", "?")
                if (slot, cname) in self._played_slots_this_turn:
                    continue
                for enemy_idx, e in enumerate(enemies[:MAX_ENEMIES]):
                    key = (cname, e["tile_index"])
                    if key in self._blocked_this_turn:
                        continue
                    valid.append(("play", slot, enemy_idx, cname, e["tile_index"]))

        if len(enemies) == 0:
            return [("end_turn",)]
        valid.append(("end_turn",))
        return valid

    def _encode_obs(self, st):
        obs = np.zeros(71, dtype=np.float32)
        if st.get("status") != "in_combat":
            return obs

        player, enemies = self._extract_player_and_enemies(st)
        w = max(st.get("width", 7), 1)
        h = max(st.get("height", 7), 1)

        if player:
            obs[0] = player["hp"] / max(player["max_hp"], 1)
            obs[1] = player["block"] / 20.0
            obs[2] = player["energy"] / max(player["max_energy"], 1)
            obs[3] = player["combo"] / max(player["max_combo"], 1)
            obs[4] = player["x"] / w
            obs[5] = player["y"] / h
            obs[6] = 0.0

        px = player["x"] if player else 0
        py = player["y"] if player else 0
        for i, e in enumerate(enemies[:MAX_ENEMIES]):
            base = 7 + i * 5
            obs[base + 0] = 1.0
            obs[base + 1] = e["hp"] / max(e["max_hp"], 1)
            obs[base + 2] = (e["x"] - px) / w
            obs[base + 3] = (e["y"] - py) / h
            obs[base + 4] = e["block"] / 20.0

        hand = st.get("hand", [])
        for i, c in enumerate(hand[:MAX_HAND]):
            base = 37 + i * 4
            obs[base + 0] = 1.0
            obs[base + 1] = c["energy_cost"] / 5.0
            obs[base + 2] = c["combo_cost"] / 5.0
            obs[base + 3] = 0.0 if c.get("unplayable") else 1.0

        obs[69] = min(st.get("turn", 1), 20) / 20.0
        obs[70] = min(len(enemies), MAX_ENEMIES) / MAX_ENEMIES
        return obs

    def _update_adaptive_penalty(self, is_win):
        self._recent_outcomes.append(1 if is_win else 0)
        self._decisive_since_tune += 1
        if len(self._recent_outcomes) < 10 or self._decisive_since_tune < 5:
            return
        self._decisive_since_tune = 0
        recent_wr = (sum(self._recent_outcomes) / len(self._recent_outcomes)) * 100.0
        if recent_wr >= 70.0 and (self._dmg_penalty < 1.5 or self._hp_bonus_max < 35.0):
            self._dmg_penalty = round(min(1.5, self._dmg_penalty + 0.15), 2)
            self._hp_bonus_max = round(min(35.0, self._hp_bonus_max + 5.0), 1)
            if self.verbose:
                print(f"    🎯 [체력보존 강화] 최근 {len(self._recent_outcomes)}판 승률 {recent_wr:.0f}% → 피격 -{self._dmg_penalty:.2f}/HP, 풀피보너스 +{self._hp_bonus_max:.0f}", flush=True)
        elif recent_wr < 45.0 and (self._dmg_penalty > 0.6 or self._hp_bonus_max > 10.0):
            self._dmg_penalty = round(max(0.6, self._dmg_penalty - 0.15), 2)
            self._hp_bonus_max = round(max(10.0, self._hp_bonus_max - 5.0), 1)
            if self.verbose:
                print(f"    🛡️ [체력보존 완화] 최근 {len(self._recent_outcomes)}판 승률 {recent_wr:.0f}% → 피격 -{self._dmg_penalty:.2f}/HP, 풀피보너스 +{self._hp_bonus_max:.0f}", flush=True)

    def _get_secondary_objectives(self, st):
        res = []
        for o in st.get("objectives", []):
            prio = str(o.get("priority", "")).lower()
            otype = str(o.get("type", ""))
            if not otype:
                continue
            if "primary" in prio:
                continue
            if "killall" in otype.lower() and not prio:
                continue
            res.append(o)
        return res

    @staticmethod
    def _objective_result(o):
        state = str(o.get("state", "")).lower()
        if "fail" in state:
            return "failed"
        if any(k in state for k in ("complete", "success", "won", "done")):
            return "complete"
        return "active"

    @staticmethod
    def _describe_objectives(objs):
        return ", ".join(f"{o['type']}({o['param']})" if "param" in o else str(o["type"]) for o in objs)

    @staticmethod
    def _player_count(st):
        return sum(1 for e in st.get("entities", [])
                   if e.get("playable_type") == "PlayerControlled" and e.get("hp", 0) > 0)

    def _result_after_win(self, o, hostage_hp):
        """이긴 뒤에도 게임이 Active로 남겨 두는 '실패하지 않으면 달성' 목표를 판정한다."""
        result = self._objective_result(o)
        if result == "active":
            otype = o.get("type")
            if otype == "CompleteByTurn":
                return "complete"  # 턴을 넘기면 게임이 바로 Failed로 바꾼다
            if otype == "ProtectHostage" and hostage_hp > 0:
                return "complete"
        return result

    def _wait_for_final_objectives(self, sec_objs, timeout=1.5):
        """승리 직후에는 부가목표 결과가 조금 늦게 확정될 수 있어 잠시 기다린다."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if all(self._objective_result(o) != "active" for o in sec_objs):
                break
            time.sleep(0.2)
            try:
                st = self._get("/state")
            except Exception:
                continue
            if st.get("status") == "in_combat":
                break  # 이미 다음 전투의 목표가 보이는 상태
            sec_objs = self._get_secondary_objectives(st) or sec_objs
        return sec_objs

    @staticmethod
    def _is_playable(st, choice):
        """브릿지가 알려준 대상 타일(targets)에 없는 조합이면 False. 정보가 없으면 True."""
        if choice[0] != "play":
            return True
        targets = st["hand"][choice[1]].get("targets")
        return targets is None or choice[4] in targets

    def _choose_action(self, st, action):
        # 불가능한 조합은 실제로 써 보지 않고 바로 제외한 뒤 같은 번호로 다시 고른다.
        # 행동 번호의 해석 방식을 유지하므로 기존 모델을 그대로 쓸 수 있다.
        valid = self._build_valid_actions(st)
        while True:
            choice = valid[int(action) % len(valid)]
            if self._is_playable(st, choice):
                return choice
            valid = [v for v in valid if v[0] != "play" or (v[3], v[4]) != (choice[3], choice[4])]

    def _print_record(self):
        total = self._wins + self._losses + self._timeouts
        wr = (self._wins / max(self._wins + self._losses, 1)) * 100.0
        print(
            f"    📊 누적 전적: {self._wins}승 {self._losses}패 {self._timeouts}무 "
            f"(승률 {wr:.1f}%, 총 {total}판) | 피격 -{self._dmg_penalty:.2f} / 풀피 +{self._hp_bonus_max:.0f}"
            + (f" | 부가목표 {self._obj_completed_total}/{self._obj_seen_total} ({(self._obj_completed_total/max(self._obj_seen_total,1))*100:.0f}%)" if self._obj_seen_total > 0 else ""),
            flush=True
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._episode += 1
        self._steps_in_episode = 0
        self._effective_steps = 0
        self._ep_reward = 0.0
        self._blocked_this_turn.clear()
        self._played_slots_this_turn.clear()
        self._last_turn_seen = -1
        self._end_turn_fail_streak = 0
        self._noop_streak = 0

        try:
            self._get(f"/speed?scale={self.time_scale}")
        except Exception as e:
            print(f"[경고] 배속 설정 실패: {e}", flush=True)

        self._fight_id = None  # 여기부터는 앞 전투의 결과를 보지 않는다
        st = self._wait_for_ready_combat(timeout=4.0)
        if not self._first_reset or st.get("status") != "in_combat" or self._player_count(st) > 1:
            if self.verbose:
                print(f"\n--- [에피소드 #{self._episode}] 전투 리셋 중... ---", flush=True)
            time.sleep(0.6)
            for attempt in range(3):
                try:
                    self._get("/action/reset")
                except Exception as e:
                    print(f"[경고] 리셋 실패: {e}", flush=True)
                time.sleep(1.5)
                st = self._wait_for_ready_combat(timeout=6.0)
                _, r_enemies = self._extract_player_and_enemies(st)
                if self._player_count(st) > 1:
                    print("  [경고] 조종 캐릭터가 2명 이상입니다. 전투를 다시 시작합니다.", flush=True)
                    continue
                if st.get("status") == "in_combat" and len(r_enemies) >= 1:
                    break
                if attempt < 2 and self.verbose:
                    print("  [리셋 재시도] 결과창 닫기/전투 재시작 대기 중...", flush=True)
            if self._player_count(st) > 1:
                raise RuntimeError("조종 캐릭터가 계속 2명 이상입니다. 학습을 멈춥니다. 게임을 껐다 켠 뒤 다시 실행해 주세요.")
        else:
            if self.verbose:
                print(f"\n--- [에피소드 #{self._episode}] 현재 전투 상태에서 학습 시작! ---", flush=True)

        if self.auto_heal:
            try:
                self._get("/dev/heal")
                time.sleep(0.25)
                st = self._get("/state")
            except Exception:
                pass

        if not st.get("fight_id"):
            st = self._poll(lambda s: s.get("fight_id"), 3.0)
        self._fight_id = st.get("fight_id") or None

        self._prev_obj_states = {}
        self._ep_obj_printed = False
        sec_objs = self._get_secondary_objectives(st)
        # 시작할 때 이미 끝나 있는 목표는 첫 행동의 상벌로 계산하지 않는다
        self._prev_obj_states = {(i, str(o.get("type", ""))): self._objective_result(o) for i, o in enumerate(sec_objs)}
        if any(r == "failed" for r in self._prev_obj_states.values()):
            print("  [알림] 시작할 때 이미 실패로 표시된 부가목표가 있습니다.", flush=True)
        if sec_objs and self.verbose:
            print(f"  🎯 이번 판 부가목표: {self._describe_objectives(sec_objs)}", flush=True)
            self._ep_obj_printed = True

        self._first_reset = False
        self._last_state = st
        return self._encode_obs(st), {}

    def step(self, action):
        self._steps_in_episode += 1
        self._global_steps += 1

        prev_st = self._last_state or self._get("/state")
        prev_sig = self._state_signature(prev_st)
        prev_player, prev_enemies = self._extract_player_and_enemies(prev_st)
        prev_p_hp = prev_player["hp"] if prev_player else 0
        prev_e_hp = sum(e["hp"] for e in prev_enemies)
        prev_e_cnt = len(prev_enemies)

        chosen = self._choose_action(prev_st, action)

        reward = -0.05
        prev_turn = prev_st.get("turn", 0)
        if chosen[0] == "end_turn":
            action_desc = "턴 종료"
            time.sleep(0.5)  # 애니메이션 정리 대기
            try:
                self._get("/action/end_turn")
            except Exception as e:
                action_desc += f" (통신오류: {e})"
            time.sleep(self.step_wait)
            st = self._wait_for_turn_advance(prev_turn)
            _, tmp_enemies = self._extract_player_and_enemies(st)
            if self._fight_result(st) or len(tmp_enemies) == 0:
                self._end_turn_fail_streak = 0
                action_desc += " (전투 종료)" if self._fight_result(st) else " (적 없음)"
            elif st.get("turn", prev_turn) != prev_turn:
                self._blocked_this_turn.clear()
                self._played_slots_this_turn.clear()
                self._noop_streak = 0
                self._end_turn_fail_streak = 0
                action_desc += f" (T{prev_turn}→T{st.get('turn', prev_turn)})"
            else:
                self._end_turn_fail_streak += 1
                action_desc += f" [턴전환 대기/실패 {self._end_turn_fail_streak}/2]"
        else:
            _, slot, enemy_idx, card_name, target_tile = chosen
            action_desc = f"카드 '{card_name}' → 적{enemy_idx}(타일#{target_tile})"
            blocked_by_server = False
            try:
                self._get(f"/action/play?slot={slot}&tile={target_tile}")
                time.sleep(0.15)
                res = self._get("/last_result")
                if not res.get("ok", True) and res.get("error") == "invalid_target":
                    blocked_by_server = True
            except Exception as e:
                action_desc += f" (통신오류: {e})"
            if blocked_by_server:
                self._blocked_this_turn.add((card_name, target_tile))
                self._noop_streak += 1
                reward -= 0.15
                action_desc += " [불가능타겟→차단]"
                # 턴이 덜 끝난 상태를 읽고 낸 카드일 수 있으므로 최신 상태를 다시 읽는다
                st = self._wait_until_settled()
            else:
                self._played_slots_this_turn.add((slot, card_name))
                time.sleep(self.step_wait)
                st = self._wait_until_settled()
            after, _ = self._extract_player_and_enemies(st)
            if prev_player and after and not self._fight_result(st):
                action_desc += f" (에너지 {prev_player['energy']}→{after['energy']})"
        cur_sig = self._state_signature(st)

        # 카드를 냈는데 상태 변화가 없으면 이번 턴 블랙리스트에 추가!
        if chosen[0] == "play" and not blocked_by_server and cur_sig == prev_sig:
            _, slot, enemy_idx, card_name, target_tile = chosen
            self._blocked_this_turn.add((card_name, target_tile))
            self._noop_streak += 1
            reward -= 0.15
            action_desc += " [효과없음→턴내제외]"
        elif chosen[0] == "play":
            self._noop_streak = 0

        is_wasted = (chosen[0] == "play" and (blocked_by_server or cur_sig == prev_sig))
        if not is_wasted:
            self._effective_steps += 1

        _, enemies = self._extract_player_and_enemies(st)
        if not self._fight_result(st) and (len(enemies) == 0 or st.get("status") != "in_combat"):
            # 적이 모두 쓰러졌거나 전투 화면이 사라졌으면 게임의 결과 확정을 기다린다
            st = self._poll(lambda s: s.get("status") == "in_combat" and self._extract_player_and_enemies(s)[1], 3.0)
        fight = self._fight_result(st)
        player, enemies = self._extract_player_and_enemies(st)

        self._last_state = st
        outcome = fight["outcome"] if fight else ("unknown" if st.get("status") != "in_combat" else None)
        if fight:
            # 화면에는 이미 다음 전투가 보일 수 있으므로 끝난 전투의 마지막 기록을 쓴다
            cur_p_hp = fight["player_hp"]
            cur_e_cnt = 0 if outcome == "win" else fight["enemies"]
            cur_e_hp = 0 if outcome == "win" else fight["enemy_hp"]
        elif outcome:
            cur_p_hp, cur_e_cnt, cur_e_hp = prev_p_hp, prev_e_cnt, prev_e_hp
        else:
            cur_p_hp = player["hp"] if player else 0
            cur_e_cnt = len(enemies)
            cur_e_hp = sum(e["hp"] for e in enemies)

        dmg_dealt = max(0, prev_e_hp - cur_e_hp)
        dmg_taken = max(0, prev_p_hp - cur_p_hp)
        kills = max(0, prev_e_cnt - cur_e_cnt)
        reward += dmg_dealt * 0.5 + kills * 15.0 - dmg_taken * self._dmg_penalty

        out_of_bounds = False
        if outcome is None and player:
            out_of_bounds = not (0 <= player.get("x", 0) < st.get("width", 7) and 0 <= player.get("y", 0) < st.get("height", 7))
        stuck_turn = self._end_turn_fail_streak >= 2 and cur_e_cnt > 0
        too_many_turns = st.get("turn", 0) >= self.max_turns
        terminated = outcome is not None
        truncated = not terminated and (
            self._effective_steps >= self.max_steps or self._steps_in_episode >= self.max_steps * 2
            or too_many_turns or stuck_turn or out_of_bounds)

        end_tag = ""
        if outcome == "win":
            max_hp = prev_player["max_hp"] if prev_player else 40
            hp_bonus = round(max(0.0, min(1.0, cur_p_hp / max(max_hp, 1))) * self._hp_bonus_max, 1)
            reward += 50.0 + hp_bonus
            self._wins += 1
            end_tag = f" [승리! HP보너스 +{hp_bonus:.1f}] (판정: {fight['source']})"
            self._update_adaptive_penalty(True)
        elif outcome == "loss":
            reward -= 50.0
            self._losses += 1
            end_tag = f" [패배] (판정: {fight['source']}, 직전 내HP {prev_p_hp}"
            end_tag += f", 인질HP {fight['hostage_hp']})" if fight["hostage_hp"] >= 0 else ")"
            self._update_adaptive_penalty(False)
        elif outcome:
            # 승패를 확인하지 못한 판은 추측하지 않고 무승부로 센다
            self._timeouts += 1
            end_tag = " [결과 확인 못함→무승부 처리]"
        elif truncated:
            self._timeouts += 1
            end_tag = " [턴고착→자동리셋]" if stuck_turn else (" [맵이탈→자동리셋]" if out_of_bounds else (" [최대턴→리셋]" if too_many_turns else " [최대스텝→리셋]"))
        elif cur_e_cnt == 0 and prev_e_cnt > 0:
            action_desc += " [적 전멸→증원 확인]"

        is_win = "승리!" in end_tag
        sec_objs = self._get_secondary_objectives(fight or st)
        if is_win:
            sec_objs = self._wait_for_final_objectives(sec_objs)
        if sec_objs and not self._ep_obj_printed and self.verbose:
            print(f"  🎯 이번 판 부가목표: {self._describe_objectives(sec_objs)}", flush=True)
            self._ep_obj_printed = True

        results = [self._result_after_win(o, fight["hostage_hp"]) if is_win else self._objective_result(o) for o in sec_objs]
        for i, (o, result) in enumerate(zip(sec_objs, results)):
            otype = str(o.get("type", ""))
            key = (i, otype)
            if result != self._prev_obj_states.get(key):
                if result == "complete":
                    reward += 35.0
                    end_tag += f" [부가목표달성:{otype} +35]"
                elif result == "failed":
                    reward -= 10.0
                    end_tag += f" [부가목표실패:{otype} -10]"
                self._prev_obj_states[key] = result

        if (terminated or truncated) and sec_objs:
            for o, result in zip(sec_objs, results):
                if is_win and result == "active":
                    # 이겼는데 게임이 결과를 확정하지 않은 목표는 집계에서 빼고 표시만 한다
                    end_tag += f" [부가목표미확정:{o.get('type', '')}]"
                    continue
                self._obj_seen_total += 1
                if result == "complete":
                    self._obj_completed_total += 1
            if is_win and all(r == "complete" for r in results):
                reward += 20.0
                end_tag += " [부가목표 올클리어 +20]"
        elif is_win and self._ep_obj_printed:
            end_tag += " [부가목표 결과 없음]"

        self._ep_reward += reward

        if self.verbose:
            print(
                f"[#{self._global_steps:04d} | EP{self._episode} T{fight['turn'] if fight else st.get('turn', 0)}] "
                f"{action_desc} | 보상 {reward:+.1f} (합 {self._ep_reward:+.1f}) | "
                f"내HP {cur_p_hp} | 적 {cur_e_cnt}명(HP합 {cur_e_hp}){end_tag}",
                flush=True
            )
            if terminated or truncated:
                self._print_record()

        return self._encode_obs(st), float(reward), terminated, truncated, {
            "turn": st.get("turn", 0),
            "player_hp": cur_p_hp,
            "enemies_left": cur_e_cnt
        }
