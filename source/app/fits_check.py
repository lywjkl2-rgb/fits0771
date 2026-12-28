"""AI 프로그램이 이 PC에서 돌아가는지 확인한다. 게임 없이 시뮬레이터로 전투를 몇 턴 진행해 본다.

python fits_check.py [판 수]   업데이트 프로그램(FITS_update.bat)이 설치한 뒤에 실행한다
"""
import sys
import time

import numpy as np

import fits_sim as F
from fits_bridge import Observer, sim_to_json
from fits_deck import DeckScorer
from play_v3 import MODEL_PATH, ModelPolicy, Player


def as_game_state(sim, fight):
    """시뮬레이터의 상태를 모드가 보내는 것과 같은 모양으로 바꾼다"""
    st = sim_to_json(sim.S, sim.mask[0], 0)
    sides = {"Player": "Allies", "Partner": "Allies"}
    for e in st["entities"]:
        e["faction"] = sides.get(e["playable_type"], "Enemies")
    for i, card in enumerate(st["hand"]):
        card.update(entry_id=i, card_type="Attack")
    level = F.SCENARIOS[int(sim.S.pl[0][F.P_SCEN])]["levels"][0]
    return {**st, "level_id": level, "seed": fight, "fight_id": fight, "enhancements": []}


def main():
    fights = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    start = time.time()
    policy = ModelPolicy(MODEL_PATH, search=not F.NO_NUMBA)
    if policy.search:
        policy.search.warm_up()
    ready = time.time()
    sim = F.VecSim(1, 1)
    sim.reset()
    player = Player(None, policy, None, {})
    wins = moves = 0
    for fight in range(1, fights + 1):
        done = False
        while not done:
            command = player.choose(as_game_state(sim, fight), set())
            same = Observer()
            same.encode(as_game_state(sim, fight))
            action = next(int(a) for a in np.flatnonzero(sim.mask[0]) if same.decode(int(a)) == command)
            _, reward, ended, _ = sim.step(np.array([action]))
            done, moves = bool(ended[0]), moves + 1
            wins += done and reward[0] > 0
            if policy.search is None and not F.NO_NUMBA:
                raise SystemExit("미리 두어 보기가 동작하지 않습니다.")
    scorer = DeckScorer()
    names = [F.CARDS[c][0] for c in F.DECKS[0] if c >= 0]
    offer = {"deck": names, "max_hp": 40, "options": [{"type": "Card", "id": "front_kick_upgrade"}]}
    if len(scorer.rank(offer, scorer.stages_ahead(""))[0]) != 2:
        raise SystemExit("카드 추천이 동작하지 않습니다.")
    how = f"미리 두어 보기 없음: {F.NO_NUMBA}" if F.NO_NUMBA else "미리 두어 보기 켜짐"
    print(f"AI 시험 통과 ({how}, 준비 {ready - start:.0f}초, 모의 전투 {fights}판 중 {wins}승, 행동 하나에 {(time.time() - ready) / moves:.2f}초)")


if __name__ == "__main__":
    main()
