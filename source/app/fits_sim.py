"""FITS v3 전투 시뮬레이터 + 관측/행동 규격 (시뮬레이터와 실게임 브릿지가 함께 쓰는 파일)

- 수치(카드, 적, 맵, 스테이지)는 fits_data.py에서 온다. 실제 게임 파일에서 뽑은 값이다.
- 게임 코드에서 직접 확인하지 못한 규칙은 [추정]으로 표시했다. 그중 일부는 판마다 무작위로 바꿔
  AI가 한쪽 규칙에만 맞춰지지 않게 한다 (rules 배열).
- 규격을 바꾸면 기존 모델을 쓸 수 없다. 바꿀 때는 SPEC_VERSION을 올린다.
"""
from collections import namedtuple
import numpy as np
try:
    import hashlib, os, tempfile
    import numba, fits_data
    # 컴파일 결과에는 카드/적 수치가 함께 굳는다. fits_data.py를 고치면 새로 컴파일되도록 저장 위치를 내용별로 나눈다.
    with open(fits_data.__file__, "rb") as _f:
        numba.config.CACHE_DIR = os.path.join(tempfile.gettempdir(), "fits_v3_" + hashlib.md5(_f.read()).hexdigest()[:12])
    from numba import njit
    NO_NUMBA = ""
except ImportError as _error:            # numba 없이도 플레이는 된다. 학습과 미리 두어 보기는 너무 느려서 할 수 없다
    NO_NUMBA = str(_error) or "numba가 없습니다"
    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)
from fits_data import CARD_FIELDS, CARDS, ENEMY_FIELDS, ENEMIES, ENEMY_HITS, ENEMY_MORE_FIELDS, ENEMY_MORE, MINIBOSSES, SCENARIOS, LEVELS

SPEC_VERSION = "3.3"

# ---------------------------------------------------------------- 규격 상수
GS = 14          # 보드를 담는 칸 수. 게임 좌표 (x, y)는 (x+1, y+1)에 놓인다
MAX_E = 8        # 추적하는 적 수
HAND = 10        # 관측/행동에 쓰는 손패 칸 수
PILE = 128       # 더미마다의 칸 수. 카드를 복사하는 카드 때문에 긴 전투에서는 48장을 넘는다
OFFS = np.array([(dx, dy) for dy in range(-3, 4) for dx in range(-3, 4) if abs(dx) + abs(dy) <= 3]
                + [(dx * r, dy * r) for r in (4, 5) for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0))], np.int32)
NT = len(OFFS)                       # 33: 플레이어 기준 상대 칸. 앞 25개는 3칸 이내, 뒤 8개는 직선 4~5칸 (원거리 카드용)
CENTER = int(np.where((OFFS == 0).all(1))[0][0])
N_ACT = HAND * NT + 1                # slot * 33 + offset, 마지막 번호는 턴 종료
END_TURN = N_ACT - 1
DX = np.array([0, 1, 0, -1], np.int32)   # 방향 0 북(+y) 1 동(+x) 2 남 3 서
DY = np.array([1, 0, -1, 0], np.int32)

WALL, FLOOR, HALF, VOID = 0, 1, 2, 3
C = {n: i for i, n in enumerate(CARD_FIELDS[1:])}
CARD_ID = {c[0]: i for i, c in enumerate(CARDS)}
CT = np.array([c[1:] for c in CARDS], np.int32)
E = {n: i for i, n in enumerate(ENEMY_FIELDS[1:])}
ENEMY_ID = {e[0]: i for i, e in enumerate(ENEMIES)}
ET = np.array([e[1:] for e in ENEMIES], np.int32)

(C_TYPE, C_COST, C_NEED, C_DMG, C_DPC, C_HITS, C_RANGE, C_ADV, C_PUSH, C_STUN, C_BLOCK, C_ENOW, C_ENEXT, C_CRESET,
 C_CGAIN, C_MRANGE, C_MKIND, C_KEEP, C_AREA, C_WALL, C_CNT, C_EXH, C_RET, C_HEAL, C_TGT, C_TAUNT, C_BOOST,
 C_MINR, C_RANGED, C_PDIR, C_THROW, C_DOWN, C_PIERCE, C_BLEED, C_SRC, C_SRCM, C_STUND, C_NEEDT, C_HEAVY, C_WEAK, C_VULN, C_KILLE,
 C_DRAW, C_DISC, C_DRAWEQ, C_XBLK, C_XHEAL, C_XDRAW, C_TOBLK, C_TODMG, C_TOHEAL, C_BTOC, C_CMULT, C_BREV, C_BCLR, C_BNEXT, C_DODGE, C_COND,
 C_CC, C_CSTUN, C_CBLEED, C_CDMOD, C_CKIND, C_STAT, C_SVAL, C_STURN, C_SUSE, C_PASS, C_PVAL, C_ENDT, C_NOAUTO, C_ADD, C_ADDN, C_RETN,
 C_FORCE, C_TDMG, C_TCOMBO, C_CDMGSELF, C_DISCC, C_BLEEDS, C_BLEEDM, C_CHOOSE, C_XHAND) = range(len(CARD_FIELDS) - 1)
(E_HP, E_INIT, E_RANGED, E_DMG, E_RANGE, E_ADV, E_PUSH, E_SHAPE, E_INJ, E_BLK, E_BLKALL, E_AUTO, E_BOOST, E_MOVE,
 E_TRACK, E_RANK, E_SUMMON, E_LAST, E_HEAVY) = range(len(ENEMY_FIELDS) - 1)
assert [C[n] for n in CARD_FIELDS[1:]] == list(range(len(C))) and len(E) == 19
_more = {r[0]: r[1:] for r in ENEMY_MORE}
EX = np.array([_more.get(e[0], (0,) * (len(ENEMY_MORE_FIELDS) - 1)) for e in ENEMIES], np.int32)      # 특수 능력 (fits_data의 설명 참고)
(X_STEP, X_FRONT, X_BLEED, X_CNT, X_CPUSH, X_CBLEED, X_NOPUSH, X_THORN, X_BLK1, X_BLKADD, X_BALL, X_GAIN, X_ALT, X_UTIL, X_DODGE, X_PIERCE, X_ELOSS) = range(len(ENEMY_MORE_FIELDS) - 1)
EH = np.array([ENEMY_HITS.get(e[0], 1) for e in ENEMIES], np.int32)      # 한 번의 공격에서 때리는 횟수. 표의 dmg는 합계
DUPLICATE, BACKUP = ENEMY_ID["ninja_master_duplicate"], ENEMY_ID["enemy_push_spawned"]
INJ0 = CARD_ID["injury"]
NODODGE = np.array([c[0].removesuffix('_upgrade') in ('wall_takedown', 'ground_punch', 'ground_jump_punch', 'spiked_stamp', 'stomp', 'pounce', 'fend_off') for c in CARDS])      # 회피를 무시하는 공격 (게임 데이터의 넷째 값, wall_takedown은 실제 기록으로 확인)
THROW, THROW_UP = (next(i for i, c in enumerate(CARDS) if c[0] == n) for n in ('throw', 'throw_upgrade'))
BIGGUY = ENEMY_ID['renegade_big_guy']
PBOSS, BBOSS, ARMOURED = ENEMY_ID['prisoner_boss'], ENEMY_ID['biker_boss'], ENEMY_ID['ninja_armoured']
SHORT = 1000
AGENT, GRUNT_R, GRUNT_S, GBOSS = (ENEMY_ID[n] for n in ('renegade_agent', 'renegade_grunt_ranged', 'renegade_grunt_stun', 'gangster_boss'))
MINOR, ARM, LEG, WINDED, HEMO = (CARD_ID[n] for n in ("minor_injury", "arm_injury", "leg_injury", "injury_winded", "injury_damage"))
MELEE_ID = ENEMY_ID["enemy_melee"]
JAB, JABU, FORCE, SLOWB = (CARD_ID[n] for n in ("jab_temporary", "jab_temporary_upgrade", "force_act", "slow_bleed"))

# 플레이어 필드
(P_HP, P_MHP, P_BLK, P_EN, P_MEN, P_COMBO, P_MCOMBO, P_X, P_Y, P_TURN, P_CNT, P_CDMG, P_ENEXT, P_HURT, P_FF,
 P_BOSS, P_STEPS, P_HX, P_HY, P_HHP, P_SCEN, P_MOVED, P_DMOD,      # DMOD: 이번 턴 피해 보너스 (pump_up 등)
 P_DODGE, P_COND, P_BLEED, P_CC, P_CSTUN, P_CBLEED, P_CDMOD, P_CKIND, P_BNEXT, P_RETN, P_PX, P_PY, P_VK, P_ST) = range(37)      # VK: 추락시켜 쓰러뜨린 적 수
NST = 18                             # 상태 효과. P_ST + s: 남은 턴 (99 전투 내내, 100 + n은 n번 쓰면 끝), P_SV + s: 값
P_SV = P_ST + NST
P_ISO, P_ATT, P_H = P_SV + NST, P_SV + NST + 1, P_SV + NST + 2      # ISO: 정보원 목표의 결과, ATT: 이번 턴에 공격 카드를 썼는가
# 강화(enhancement) 효과. P_H + 번호에 값이 들어간다. 이름과 수치는 게임 파일의 값
(H_DMG, H_BLK, H_BLKE, H_DRAW, H_EN, H_TAKE, H_XBLK, H_MINC, H_RISE, H_CRISE, H_LOSE, H_CRANK, H_LEG, H_RIB, H_FREE) = range(15)
NH = 15
ENH = {"strength": (H_DMG, 2), "resilience": (H_BLK, 3), "peripheral_vision": (H_BLKE, 1), "tactician": (H_DRAW, 1), "momentum_boost": (H_EN, 1),
       "momentum_mastery": (H_EN, 2), "distraction": (H_TAKE, -3), "extra_block": (H_XBLK, 25), "twitchy": (H_MINC, 1), "increasing_strength": (H_RISE, 2),
       "bonus_combo": (H_CRISE, 6), "damage_every_turn": (H_LOSE, 3), "crank": (H_CRANK, 1), "bonus_move": (H_FREE, 1),
       "fractured_leg": (H_LEG, 1), "broken_rib": (H_RIB, 1), "fractured_arm": (H_DMG, -1), "bleeding": (H_LOSE, 1)}
P_DEAL = P_H + NH      # 요원에게 이만큼 피해를 주면 이긴다 (마지막 구역). 0이면 없음
P_C0 = P_DEAL + 1        # 같은 턴에 먼저 쓴 반격 카드의 효과 (피해, 콤보 배수, 기절, 출혈, 피해 증가, 종류)
NP = P_C0 + 6
(S_KEEPEN, S_KEEPBLK, S_KEEPCOMBO, S_NOPUSH, S_MAXEN, S_UNCAP, S_MULT, S_FREE, S_DUP, S_RISE, S_COLL, S_NEED, S_BLEEDALL, S_BLEEDONE,
 S_KEEPDMG, S_ONDISC, S_ENHIT) = range(1, NST)
# 적 필드. DM은 피해 배율(%), BOOST는 추가 피해
# INTENT: 0 공격, 1 소환, 2 이미 공격함(도발), 3 공격 대신 다른 행동 (X_ALT)
(N_ON, N_T, N_X, N_Y, N_F, N_HP, N_MHP, N_BLK, N_DM, N_BOOST, N_STUN, N_ARMED, N_AUTO, N_INTENT, N_AGE, N_ORD,
 N_DOWN, N_BLEED, N_DOT, N_VULN, N_HIT, N_BM, N_DODGE, N_ISO, N_CNTR) = range(25)      # HIT: 이번 카드에 맞음 (반격용), BM: 방어도 배율(%), 0이면 100
# DODGE: 1 다음 공격의 피해를 피함, -1 이번 카드를 피하는 중. ISO: 마지막까지 살려 둘 정보원
NE = 25       # CNTR: 이번 턴에만 하는 반격의 피해 (renegade_agent)
# 목표: 0 턴 제한, 1 콤보, 2 목표 칸, 3 인질, 4 피격 제한, 5 적끼리 처치, 6 추락 처치, 7 정보원을 마지막에 (값은 등장 순번).  값 -1은 없음
NO = 8
OBJ_KEYS = ["turn", "combo", "collect", "hostage", "nodmg", "infight", "void", "isolate"]

State = namedtuple("State", "pl en grid nospawn hand nh draw nd disc nc queue qn marks obj obst rules goal")
MOVE_FIRST, LINE_MOVE, NMOVE_CARDS, ORDER_MODE, SLIP_SHIFT_FREE, ADV_COMBO = range(6)


def new_state(n):
    z = lambda *s: np.zeros((n,) + s, np.int32)
    return State(z(NP), z(MAX_E, NE), z(GS, GS), z(GS, GS), z(HAND + 2), z(1), z(PILE), z(1), z(PILE), z(1),
                 z(8, 4), z(2), z(MAX_E, 5), z(NO), z(NO), z(8), z(2))


@njit(cache=True)
def rnd(x):
    """게임의 반올림: 딱 절반이면 짝수 쪽 (10 x 1.25 = 12, 6 x 1.75 = 10, 10 x 1.75 = 18인 실제 기록)"""
    return int(np.rint(x))


# ---------------------------------------------------------------- 보드 조회
@njit(cache=True)
def enemy_at(en, x, y):
    """그 칸의 적. 쓰러진 적과 겹쳐 있으면 서 있는 적"""
    r = -1
    for i in range(MAX_E):
        if en[i, N_ON] and en[i, N_X] == x and en[i, N_Y] == y:
            if en[i, N_DOWN] == 0: return i
            r = i
    return r


@njit(cache=True)
def standing_at(en, x, y):
    i = enemy_at(en, x, y)
    return i if i >= 0 and en[i, N_DOWN] == 0 else -1


@njit(cache=True)
def occupied(pl, en, x, y):
    if pl[P_X] == x and pl[P_Y] == y:
        return True
    if pl[P_HHP] > 0 and pl[P_HX] == x and pl[P_HY] == y:
        return True
    return standing_at(en, x, y) >= 0      # 쓰러진 적이 있는 칸에는 들어갈 수 있다 (실제 기록)


@njit(cache=True)
def strike_kind(e):
    """공격 범위를 정하는 유형. renegade_agent의 3연타 턴(네 번째 턴마다)은 바로 앞 한 칸만 때리므로 SHORT를 더한다 (실제 기록)"""
    return e[N_T] + (SHORT if e[N_T] == AGENT and e[N_AGE] > 0 and e[N_AGE] % 4 == 0 else 0)


@njit(cache=True)
def area_tiles(pl, en, grid, t, x, y, f, skip_player, out):
    """유형 t의 적이 (x, y)에서 f 방향으로 공격할 때 맞는 칸. 반환: 칸 수. 직선 공격은 처음 막히는 유닛까지."""
    n = 0
    reach = 1 if t >= SHORT else ET[t, E_RANGE]
    t %= SHORT
    shape = ET[t, E_SHAPE]
    if shape == 0 or shape == 3:
        cx, cy = x, y
        for _ in range(reach):
            cx += DX[f]; cy += DY[f]
            g = grid[cy, cx]
            if g == WALL or (shape == 0 and g != FLOOR):
                break
            if g != FLOOR:
                continue          # 원거리는 낮은 장애물 위로 지나간다
            if n < 12:
                out[n, 0] = cx; out[n, 1] = cy; n += 1
            is_p = pl[P_X] == cx and pl[P_Y] == cy
            if occupied(pl, en, cx, cy) and not (is_p and skip_player):
                break
    elif shape == 4:                          # 앞과 양옆 (ninja_kendo의 실제 기록)
        for q in range(3):
            d = (f + (0, 1, 3)[q]) % 4
            if grid[y + DY[d], x + DX[d]] == FLOOR:
                out[n, 0] = x + DX[d]; out[n, 1] = y + DY[d]; n += 1
    else:
        rx, ry = DX[(f + 1) % 4], DY[(f + 1) % 4]
        for k in range(-1, 2):
            tx, ty = x + DX[f] + k * rx, y + DY[f] + k * ry
            if grid[ty, tx] == FLOOR:
                out[n, 0] = tx; out[n, 1] = ty; n += 1
        if shape == 2:
            for s in (-1, 1):
                tx, ty = x + s * rx, y + s * ry
                if grid[ty, tx] == FLOOR:
                    out[n, 0] = tx; out[n, 1] = ty; n += 1
    return n


@njit(cache=True)
def hits_friend(pl, en, grid, t, x, y, f, buf, hostage=True):
    """이 자리와 방향의 공격 범위에 플레이어(또는 인질)가 있는가"""
    n = area_tiles(pl, en, grid, t, x, y, f, False, buf)
    for k in range(n):
        if buf[k, 0] == pl[P_X] and buf[k, 1] == pl[P_Y]:
            return True
        if hostage and pl[P_HHP] > 0 and buf[k, 0] == pl[P_HX] and buf[k, 1] == pl[P_HY]:
            return True
    return False


@njit(cache=True)
def aims_at(pl, en, grid, t, x, y, f, tx, ty, buf):
    """이 자리와 방향의 공격 범위에 (tx, ty)가 있는가"""
    n = area_tiles(pl, en, grid, t, x, y, f, False, buf)
    for k in range(n):
        if buf[k, 0] == tx and buf[k, 1] == ty:
            return True
    return False


@njit(cache=True)
def enemy_damage(e):
    h = EH[e[N_T]]                     # 배율과 추가 피해는 한 대마다 붙는다
    return h * max(0, rnd(ET[e[N_T], E_DMG] // h * e[N_DM] / 100.0) + e[N_BOOST])


# ---------------------------------------------------------------- 피해와 밀치기
@njit(cache=True)
def combo_cap(pl, v):
    return max(pl[P_H + H_MINC], min(99 if pl[P_ST + S_UNCAP] else pl[P_MCOMBO], v))


@njit(cache=True)
def use_status(pl, s):
    """횟수로 세는 상태를 한 번 쓴다"""
    if pl[P_ST + s] > 100:
        pl[P_ST + s] -= 1
        if pl[P_ST + s] == 100: pl[P_ST + s] = 0; pl[P_SV + s] = 0


@njit(cache=True)
def hand_passive(hand, nh, kind):
    """손에 들고만 있어도 듣는 카드 (1 방어 배율 % 2 비용 감소 3 피해 보너스 4 비용 증가)"""
    v = 0
    for h in range(nh[0]):
        if CT[hand[h], C_PASS] == kind: v += CT[hand[h], C_PVAL] - (100 if kind == 1 else 0)
    return v


@njit(cache=True)
def gain_block(pl, hand, nh, v):
    if v <= 0:
        return
    if pl[P_COND] > 0:                               # Conditioning: 방어도를 얻을 때 1.75배 (게임 설정 파일의 값)
        pl[P_COND] -= 1; v = rnd(v * 1.75)
    pl[P_BLK] += rnd(v * (100 + pl[P_H + H_XBLK] + hand_passive(hand, nh, 1)) / 100.0)


@njit(cache=True)
def hurt_enemy(pl, en, i, dmg, by_enemy):
    e = en[i]
    if i < 0 or dmg <= 0 or not e[N_ON]:
        return
    b = min(e[N_BLK], dmg)
    e[N_BLK] -= b
    e[N_HP] -= dmg - b
    if dmg > b: e[N_BOOST] += EX[e[N_T], X_GAIN]
    if e[N_HP] <= 0:
        e[N_ON] = 0
        if by_enemy:
            pl[P_FF] += 1


@njit(cache=True)
def hurt_enemy_raw(pl, en, i, dmg):
    """방어를 무시하는 피해"""
    b = en[i, N_BLK]; en[i, N_BLK] = 0
    hurt_enemy(pl, en, i, dmg, False)
    en[i, N_BLK] = b


@njit(cache=True)
def hurt_player(pl, dmg, ignore_block):
    if dmg <= 0:
        return 0
    b = 0 if ignore_block else min(pl[P_BLK], dmg)
    pl[P_BLK] -= b
    d = dmg - b
    pl[P_HP] -= d
    pl[P_HURT] += d
    return d


@njit(cache=True)
def shift_enemy(pl, e, x, y):
    """적의 자리를 바꾼다. 범위가 바뀐 적은 새 범위에 누가 있으면 공격한다 (rearm)"""
    e[N_X] = x; e[N_Y] = y
    pl[P_PX] = x; pl[P_PY] = y
    if e[N_ARMED] == 0:
        e[N_ARMED] = 2


@njit(cache=True)
def push_enemy(pl, en, grid, i, d, by_enemy):
    """한 칸 밀기. 벽/장애물/유닛에 부딪히면 4 피해, 추락이면 즉사"""
    e = en[i]
    if not e[N_ON] or EX[e[N_T], X_NOPUSH]:
        return
    coll = 4 + (0 if by_enemy or not pl[P_ST + S_COLL] else pl[P_SV + S_COLL])
    nx, ny = e[N_X] + DX[d], e[N_Y] + DY[d]
    g = grid[ny, nx]
    if g == VOID:
        e[N_ON] = 0; e[N_HP] = 0; pl[P_VK] += 1
        if by_enemy:
            pl[P_FF] += 1
    elif g != FLOOR:
        hurt_enemy(pl, en, i, coll, by_enemy)
    elif occupied(pl, en, nx, ny):
        j = enemy_at(en, nx, ny)
        hurt_enemy(pl, en, i, coll, by_enemy)
        if j >= 0:
            hurt_enemy(pl, en, j, coll, by_enemy)
        elif pl[P_X] == nx and pl[P_Y] == ny: hurt_player(pl, 4, False)      # 밀려온 적에게 부딪히면 나도 다친다 (실제 기록 7번)
        elif pl[P_HHP] > 0 and pl[P_HX] == nx and pl[P_HY] == ny: pl[P_HHP] = max(0, pl[P_HHP] - 4)
    else:
        shift_enemy(pl, e, nx, ny)


@njit(cache=True)
def push_player(pl, en, grid, d):
    if pl[P_ST + S_NOPUSH]:
        return
    nx, ny = pl[P_X] + DX[d], pl[P_Y] + DY[d]
    g = grid[ny, nx]
    if g == VOID:
        pl[P_HP] = 0
    elif g != FLOOR:
        hurt_player(pl, 4, False)
    elif occupied(pl, en, nx, ny):
        j = enemy_at(en, nx, ny)
        hurt_player(pl, 4, False)
        if j >= 0:
            hurt_enemy(pl, en, j, 4, True)
    else:
        pl[P_X] = nx; pl[P_Y] = ny


@njit(cache=True)
def push_hostage(pl, en, grid, d):
    """인질도 밀린다 (실제 기록). 부딪히면 양쪽이 4 피해"""
    nx, ny = pl[P_HX] + DX[d], pl[P_HY] + DY[d]
    g = grid[ny, nx]
    if g == VOID: pl[P_HHP] = 0
    elif g != FLOOR or occupied(pl, en, nx, ny):
        pl[P_HHP] = max(0, pl[P_HHP] - 4)
        if g == FLOOR:
            j = enemy_at(en, nx, ny)
            if j >= 0: hurt_enemy(pl, en, j, 4, True)
            elif pl[P_X] == nx and pl[P_Y] == ny: hurt_player(pl, 4, False)
    else: pl[P_HX] = nx; pl[P_HY] = ny


# ---------------------------------------------------------------- 적 공격
@njit(cache=True)
def enemy_attack(pl, en, grid, hand, nh, disc, nc, rules, i, buf):
    e = en[i]
    t = e[N_T]
    f = e[N_F]
    if ET[t, E_ADV]:
        for _ in range(ET[t, E_RANGE] - 1):     # 표적 바로 앞까지 다가간다
            nx, ny = e[N_X] + DX[f], e[N_Y] + DY[f]
            if grid[ny, nx] != FLOOR or occupied(pl, en, nx, ny):
                break
            # 직선 위에 표적이 있을 때만 전진
            if not line_has_unit(pl, en, grid, e[N_X], e[N_Y], f, ET[t, E_RANGE]):
                break
            e[N_X] = nx; e[N_Y] = ny; pl[P_PX] = nx; pl[P_PY] = ny
    n = area_tiles(pl, en, grid, strike_kind(e), e[N_X], e[N_Y], f, False, buf)
    tx = np.zeros(12, np.int32); ty = np.zeros(12, np.int32)
    for k in range(n):
        tx[k] = buf[k, 0]; ty[k] = buf[k, 1]
    dmg = enemy_damage(e)
    hit_player = False
    for k in range(n):
        x, y = tx[k], ty[k]
        if ET[t, E_SHAPE] == 4:                      # 옆으로 맞은 쪽은 옆으로 밀린다
            for d in range(4):
                if DX[d] == x - e[N_X] and DY[d] == y - e[N_Y]: f = d
        if pl[P_X] == x and pl[P_Y] == y and not hit_player:
            hit_player = True
            if pl[P_ST + S_ENHIT]: pl[P_ENEXT] += pl[P_SV + S_ENHIT]
            if pl[P_DODGE] > 0:                      # 회피: 다음 공격 하나를 통째로 피한다
                pl[P_DODGE] -= 1
                continue
            extra = 0
            for h in range(nh[0]):
                if hand[h] == WINDED:
                    extra += 2
            blocked = pl[P_BLK] > 0
            hurt_player(pl, dmg + extra + EH[t] * pl[P_H + H_TAKE], EX[t, X_PIERCE] == 1)
            pl[P_ENEXT] -= EX[t, X_ELOSS]
            if pl[P_BLK] == 0: pl[P_BLEED] += EX[t, X_BLEED]      # 방어도가 남지 않으면 출혈 (실제 기록)
            if ET[t, E_INJ] and not blocked and nc[0] < PILE:
                disc[nc[0]] = INJ0 + np.random.randint(0, 6); nc[0] += 1
            if ET[t, E_PUSH]:
                push_player(pl, en, grid, f)
        elif pl[P_HHP] > 0 and pl[P_HX] == x and pl[P_HY] == y:
            pl[P_HHP] = max(0, pl[P_HHP] - dmg)
            if ET[t, E_PUSH] and pl[P_HHP] > 0: push_hostage(pl, en, grid, f)
        else:
            j = standing_at(en, x, y)                # 쓰러진 적은 맞지 않는다 (실제 기록)
            if j >= 0 and j != i:
                if en[j, N_DODGE] > 0 and en[j, N_STUN] == 0: en[j, N_DODGE] = 0
                elif EX[en[j, N_T], X_GAIN]: en[j, N_BOOST] += EX[en[j, N_T], X_GAIN] * EH[t]      # ninja_chonk는 다른 적에게 맞으면 체력은 그대로이고 피해만 커진다 (실제 기록 3번)
                elif not guarded(en[j], e[N_X], e[N_Y]): hurt_enemy(pl, en, j, dmg, True)
                if ET[t, E_PUSH] and en[j, N_ON]:
                    push_enemy(pl, en, grid, j, f, True)
                elif ET[t, E_PUSH] and not EX[en[j, N_T], X_NOPUSH]:      # 맞고 쓰러진 적도 밀리며 뒤에 있는 쪽에 4 피해를 준다 (실제 기록)
                    if pl[P_X] == x + DX[f] and pl[P_Y] == y + DY[f]: hurt_player(pl, 4, False)
                    else: hurt_enemy(pl, en, enemy_at(en, x + DX[f], y + DY[f]), 4, True)
    # 반격: 공격받은 뒤에도 붙어 있으면 발동 (kind 2는 2칸까지, 4는 2칸부터 거리 무관)
    if hit_player and pl[P_HP] > 0 and pl[P_CNT] > 0:
        now = np.array([pl[P_CDMG], pl[P_CC], pl[P_CSTUN], pl[P_CBLEED], pl[P_CDMOD], pl[P_CKIND]])
        for q in range(pl[P_CNT]):                 # 반격 카드마다 자기 효과로 한 번씩 (실제 기록)
            c0 = now if q == pl[P_CNT] - 1 or not pl[P_C0 + 5] else pl[P_C0:P_C0 + 6]
            reach = 2 if c0[5] == 2 else (20 if c0[5] == 4 else 1)
            ddx, ddy = pl[P_X] - e[N_X], pl[P_Y] - e[N_Y]
            if not e[N_ON]: break
            if abs(ddx) + abs(ddy) > reach or c0[5] == 4 and abs(ddx) + abs(ddy) < 2: continue      # 단검 반격은 붙어 있는 적에게는 나가지 않는다 (게임 데이터의 MinimumRange, 실제 기록 5번)
            pl[P_DMOD] += c0[4]; pl[P_H + H_DMG] += c0[4]      # 전투가 끝날 때까지 남는다 (실제 기록)
            cd = c0[0] + c0[1] * pl[P_COMBO]
            if cd > 0:
                cd += pl[P_DMOD]                                  # 이번 턴 피해 보너스가 붙는다 (실제 기록)
                if pl[P_ST + S_MULT]: cd = cd * pl[P_SV + S_MULT] // 100; use_status(pl, S_MULT)      # steel_self의 두 배도 반격마다 한 번씩 쓴다 (실제 기록 2번)
            if cd > 0 and front_guard(pl, e):
                if c0[2] or c0[3]: pl[P_COMBO] = combo_cap(pl, pl[P_COMBO] + 1)      # 피해가 막혀도 다른 효과가 있으면 콤보가 오른다 (실제 기록)
            elif cd > 0 and not dodges(e):
                if e[N_BLK] > 0 and EX[t, X_THORN]: hurt_player(pl, max(0, EX[t, X_THORN] + e[N_BOOST] + pl[P_H + H_TAKE]), False)      # 반격해도 가시에 찔린다 (실제 기록)
                hurt_enemy(pl, en, i, cd, False)
                pl[P_COMBO] = combo_cap(pl, pl[P_COMBO] + 1)      # 실제 로그로 확인
            if e[N_ON]:
                e[N_STUN] += c0[2]
                if c0[3] and e[N_BLK] == 0: e[N_BLEED] += c0[3]
                if c0[5] == 3:                              # 붙잡아 등 뒤로 넘긴다
                    bx, by = pl[P_X] + ddx, pl[P_Y] + ddy
                    if grid[by, bx] == FLOOR and not occupied(pl, en, bx, by): shift_enemy(pl, e, bx, by)


@njit(cache=True)
def line_has_unit(pl, en, grid, x, y, f, r):
    for _ in range(r):
        x += DX[f]; y += DY[f]
        if grid[y, x] != FLOOR:
            return False
        if occupied(pl, en, x, y):
            return True
    return False


@njit(cache=True)
def rearm(pl, en, grid, buf):
    """플레이어 행동 뒤: 범위 안에 내가 들어온 적은 공격 대상을 얻는다"""
    for i in range(MAX_E):
        e = en[i]
        if not e[N_ON] or e[N_INTENT] != 0 or e[N_ARMED] == 1:
            continue
        if hits_friend(pl, en, grid, strike_kind(e), e[N_X], e[N_Y], e[N_F], buf):
            e[N_ARMED] = 1
        else:
            own = e[N_ARMED] == 2              # 자신이 밀렸으면 범위 안의 누구든, 아니면 방금 밀려온 적만 본다 (실제 기록)
            e[N_ARMED] = 0
            n = area_tiles(pl, en, grid, strike_kind(e), e[N_X], e[N_Y], e[N_F], False, buf)
            for k in range(n):
                if (own or buf[k, 0] == pl[P_PX] and buf[k, 1] == pl[P_PY]) and standing_at(en, buf[k, 0], buf[k, 1]) >= 0:
                    e[N_ARMED] = 1
    pl[P_PX] = 0


# ---------------------------------------------------------------- 적 이동
@njit(cache=True)
def turn_order(en, mode, order):
    """행동 순서: Initiative가 큰 적이 먼저, 같으면 나중에 나온 적이 먼저 (게임 코드로 확인, mode 2)"""
    n = 0
    for i in range(MAX_E):
        if en[i, N_ON]:
            order[n] = i; n += 1
    for a in range(1, n):
        b = a
        while b > 0:
            p, q = order[b - 1], order[b]
            kp = (1 if mode == 1 else (-1 if mode == 2 else 0)) * ET[en[p, N_T], E_INIT] * 100 - en[p, N_ORD]
            kq = (1 if mode == 1 else (-1 if mode == 2 else 0)) * ET[en[q, N_T], E_INIT] * 100 - en[q, N_ORD]
            if kq < kp:
                order[b - 1], order[b] = q, p
                b -= 1
            else:
                break
    return n


@njit(cache=True)
def face_towards(x, y, tx, ty, cur):
    dx, dy = tx - x, ty - y
    if dx == 0 and dy == 0:
        return cur
    if abs(dx) == abs(dy) and DX[cur] * dx + DY[cur] * dy > 0:      # 대각선이면 보던 쪽을 그대로 본다 (실제 기록)
        return cur
    if abs(dx) > abs(dy):
        return 1 if dx > 0 else 3
    return 0 if dy > 0 else 2


@njit(cache=True)
def bfs(pl, en, grid, sx, sy, dist, ignore_units):
    dist[:] = 99
    qx = np.zeros(GS * GS, np.int32); qy = np.zeros(GS * GS, np.int32)
    dist[sy, sx] = 0
    qx[0] = sx; qy[0] = sy
    a, b = 0, 1
    while a < b:
        x, y = qx[a], qy[a]; a += 1
        for d in range(4):
            nx, ny = x + DX[d], y + DY[d]
            if grid[ny, nx] != FLOOR or dist[ny, nx] < 99:
                continue
            if not ignore_units and occupied(pl, en, nx, ny):
                continue
            dist[ny, nx] = dist[y, x] + 1
            qx[b] = nx; qy[b] = ny; b += 1


@njit(cache=True)
def alive_count(en):
    n = 0
    for i in range(MAX_E):
        n += en[i, N_ON]
    return n


@njit(cache=True)
def goal_distance(pl, en, grid, t, i, tx, ty, dist2, buf):
    """dist2: 이 적이 표적을 때릴 수 있는 빈 칸까지의 걸음 수 (다른 유닛은 길을 막는다). 그런 칸이 없으면 표적까지의 거리"""
    dist2[:] = 99
    qx = np.zeros(GS * GS, np.int32); qy = np.zeros(GS * GS, np.int32)
    b = 0
    sx, sy = en[i, N_X], en[i, N_Y]
    en[i, N_ON] = 0                            # 자기 자신은 길을 막지 않는다
    for y in range(1, GS - 1):
        for x in range(1, GS - 1):
            if grid[y, x] != FLOOR or occupied(pl, en, x, y):
                continue
            if ET[t % SHORT, E_RANGED] and abs(x - tx) + abs(y - ty) < 2:
                continue                       # 원거리 적은 바로 옆 칸을 목표로 삼지 않는다 (실제 기록)
            for f in range(4):
                if aims_at(pl, en, grid, t, x, y, f, tx, ty, buf):
                    dist2[y, x] = 0; qx[b] = x; qy[b] = y; b += 1
                    break
    a = 0
    while a < b:
        x, y = qx[a], qy[a]; a += 1
        for d in range(4):
            nx, ny = x + DX[d], y + DY[d]
            if grid[ny, nx] == FLOOR and dist2[ny, nx] == 99 and not occupied(pl, en, nx, ny):
                dist2[ny, nx] = dist2[y, x] + 1
                qx[b] = nx; qy[b] = ny; b += 1
    en[i, N_ON] = 1
    if dist2[sy, sx] == 99 and ET[t, E_RANGED]:
        dist2[sy, sx] = 0                      # 갈 만한 칸이 없으면 제자리
    elif dist2[sy, sx] == 99:
        bfs(pl, en, grid, tx, ty, dist2, True)


@njit(cache=True)
def enemy_move(pl, en, grid, rules, i, dist, dist2, buf, r):
    """r칸 안에서 때릴 수 있는 칸으로 간다. 없으면 가장 가까운 공격 가능 칸 쪽으로 간다 (실제 기록과 대조함)."""
    e = en[i]
    t = e[N_T]; kt = strike_kind(e)
    tx, ty = pl[P_X], pl[P_Y]
    # 표적은 플레이어. 이미 둘 이상이 플레이어를 노리고 있고 인질이 더 가까우면 인질에게 간다 (게임 코드)
    if pl[P_HHP] > 0 and abs(e[N_X] - pl[P_HX]) + abs(e[N_Y] - pl[P_HY]) < abs(e[N_X] - tx) + abs(e[N_Y] - ty):
        n = 0
        for j in range(MAX_E):
            if j != i and en[j, N_ON] and en[j, N_ARMED] and aims_at(pl, en, grid, strike_kind(en[j]), en[j, N_X], en[j, N_Y], en[j, N_F], tx, ty, buf): n += 1
        if n > 1: tx, ty = pl[P_HX], pl[P_HY]
    bfs(pl, en, grid, e[N_X], e[N_Y], dist, False)
    ox, oy = e[N_X], e[N_Y]
    best = -1e9
    bx, by, bf = ox, oy, face_towards(ox, oy, tx, ty, e[N_F])
    attack = False
    advance = ET[t, E_LAST] == 1 and alive_count(en) == 1    # 혼자 남으면 바짝 붙는다 (AILastEnemyBehaviour = Advance, 실제 기록과 일치)
    for y in range(max(1, oy - r), min(GS - 1, oy + r + 1)):
        for x in range(max(1, ox - r), min(GS - 1, ox + r + 1)):
            d = dist[y, x]
            if d > r:
                continue
            e[N_X] = x; e[N_Y] = y
            if (e[N_INTENT] == 1 or e[N_INTENT] == 3):
                continue
            for f in range(4):
                if not aims_at(pl, en, grid, kt, x, y, f, tx, ty, buf):
                    continue
                far = abs(x - tx) + abs(y - ty)
                if advance and far > 1:
                    continue
                want = 2 if ET[t, E_RANGED] else min(2, 1 if kt != t else ET[t, E_RANGE])     # 원거리 카드의 PreferredRange 2, 근접은 사거리 끝 (실제 기록)
                s = -5.0 * abs(far - want) - (0 if ET[t, E_RANGED] else d) - np.random.random() * 0.5
                if DX[f] * (tx - x) + DY[f] * (ty - y) == far:
                    s += 20.0                 # 옆 범위보다 정면으로 맞히는 칸을 고른다 (enemy_sweep, biker_shotgun의 실제 기록)
                    if d == 0 and not ET[t, E_RANGED]:
                        s += 10.0             # 이미 때릴 수 있으면 움직이지 않는다 (biker_mask의 실제 기록)
                    if t == GBOSS and d > 0: s = 15.0 + np.random.random()      # 3막 보스는 한 칸과 두 칸 앞을 가리지 않는다 (실제 기록 3번)
                attack = True
                if s > best:
                    best = s; bx = x; by = y; bf = f
    e[N_X] = ox; e[N_Y] = oy
    if not attack and r > 0:
        if advance:
            bfs(pl, en, grid, tx, ty, dist2, True)
        else:
            goal_distance(pl, en, grid, kt, i, tx, ty, dist2, buf)
        keep = ET[t, E_RANGED] == 1 or e[N_INTENT] == 1 or e[N_INTENT] == 3      # 쏠 자리가 없는 원거리 적과 부하를 부르는 보스는 4칸 거리를 찾는다 (실제 기록)
        for y in range(max(1, oy - r), min(GS - 1, oy + r + 1)):
            for x in range(max(1, ox - r), min(GS - 1, ox + r + 1)):
                if dist[y, x] <= r:
                    far = abs(x - tx) + abs(y - ty)
                    if keep and e[N_INTENT] != 1 and e[N_INTENT] != 3 and not advance:
                        s = -3.0 * max(0, 4 - far) - np.random.random()      # 원거리 적은 4칸 이상 떨어진 곳 아무 데나 (실제 기록)
                    else:
                        if t == AGENT and e[N_INTENT] in (1, 3): s = (np.random.random() if dist[y, x] > 0 else 0.0) - 1.0      # 요원은 공격하지 않는 턴마다 두 칸 안의 아무 데로나 꼭 옮긴다 (실제 기록 28번)
                        elif e[N_INTENT] == 3: s = -0.5 * abs(far - 4) - 3 * np.random.random()      # 공격하지 않는 턴에는 거의 아무 데나 (실제 기록)
                        else: s = -3.0 * (abs(far - 4) if keep and not advance else dist2[y, x]) - dist[y, x] - np.random.random() * 0.5
                    if s > best:
                        best = s; bx = x; by = y
        bf = face_towards(bx, by, tx, ty, e[N_F])
        if abs(tx - bx) == abs(ty - by):
            bf = (1 if tx > bx else 3) if np.random.random() < 0.5 else (0 if ty > by else 2)       # 대각선이면 두 방향이 모두 실제로 나온다
        elif tx != bx and ty != by and np.random.random() < 0.15:
            bf = (0 if ty > by else 2) if abs(tx - bx) > abs(ty - by) else (1 if tx > bx else 3)     # 가끔 짧은 쪽을 본다 (prisoner_brawler의 실제 기록)
        if ET[t, E_SHAPE] == 2 and tx != bx: bf = 1 if tx > bx else 3      # enemy_sweep은 좌우를 먼저 본다 (실제 기록)
        if advance:                        # 제자리에서도 때릴 수 있으면 그쪽을 본다
            e[N_X] = bx; e[N_Y] = by
            for f in range(4):
                if aims_at(pl, en, grid, kt, bx, by, f, tx, ty, buf): bf = f
    e[N_X] = bx; e[N_Y] = by; e[N_F] = bf
    if pl[P_HHP] > 0 and e[N_INTENT] == 0:      # 방향은 옮긴 뒤에 정한다. 인질도 표적이고 가까운 쪽을 때린다 (게임 코드와 실제 기록). 거리가 같으면 플레이어 [추정]
        dp, dh = abs(pl[P_X] - bx) + abs(pl[P_Y] - by), abs(pl[P_HX] - bx) + abs(pl[P_HY] - by)
        fh = -1
        for f in range(4):
            if aims_at(pl, en, grid, kt, bx, by, f, pl[P_HX], pl[P_HY], buf) and (fh < 0 or DX[f] * (pl[P_HX] - bx) + DY[f] * (pl[P_HY] - by) == dh): fh = f
        hit = aims_at(pl, en, grid, kt, bx, by, bf, pl[P_X], pl[P_Y], buf)
        if fh >= 0 and (dh < dp or not hit): e[N_F] = fh
        elif not hit and dh < dp: e[N_F] = face_towards(bx, by, pl[P_HX], pl[P_HY], bf)
    e[N_ARMED] = 1 if hits_friend(pl, en, grid, kt, bx, by, bf, buf) else 0


# ---------------------------------------------------------------- 카드 더미
@njit(cache=True)
def shuffle_disc(draw, nd, disc, nc):
    for k in range(nc[0]):
        if nd[0] < PILE: draw[nd[0]] = disc[k]; nd[0] += 1
    nc[0] = 0


@njit(cache=True)
def draw_card(hand, nh, draw, nd, disc, nc, only_move):
    if nh[0] >= HAND:
        return False
    if nd[0] == 0:
        shuffle_disc(draw, nd, disc, nc)
    for attempt in range(2):
        cnt = 0
        for k in range(nd[0]):
            if not only_move or CT[draw[k], C_TYPE] == 3:
                cnt += 1
        if cnt:
            r = np.random.randint(0, cnt)
            for k in range(nd[0]):
                if not only_move or CT[draw[k], C_TYPE] == 3:
                    if r == 0:
                        hand[nh[0]] = draw[k]; nh[0] += 1
                        nd[0] -= 1
                        draw[k] = draw[nd[0]]
                        return True
                    r -= 1
        if attempt == 0 and only_move:
            shuffle_disc(draw, nd, disc, nc)
        else:
            break
    return False


@njit(cache=True)
def sort_hand(hand, nh):
    """같은 손패는 항상 같은 순서로 보이게 카드 번호순으로 정렬"""
    for a in range(1, nh[0]):
        b = a
        while b > 0 and hand[b] < hand[b - 1]:
            hand[b], hand[b - 1] = hand[b - 1], hand[b]
            b -= 1


@njit(cache=True)
def new_hand(pl, hand, nh, draw, nd, disc, nc, rules):
    keep = np.zeros(HAND + 2, np.int32)
    for _ in range(min(pl[P_RETN], nh[0])):        # 카드 유지 효과: 어느 카드를 남길지는 무작위로 본다
        r = np.random.randint(0, nh[0])
        for q in range(nh[0]):
            h = (r + q) % nh[0]
            if not keep[h] and CT[hand[h], C_TGT] >= 0 and not CT[hand[h], C_RET]:
                keep[h] = 1
                break
    pl[P_RETN] = 0
    k = 0
    for h in range(nh[0]):
        c = hand[h]
        if CT[c, C_RET] or keep[h]:
            hand[k] = c; k += 1
        elif CT[c, C_XHAND]:
            pass                       # 손에 남으면 소멸 (ExhaustFromHand)
        elif nc[0] < PILE:
            disc[nc[0]] = c; nc[0] += 1
    nh[0] = k
    got = 0
    for _ in range(rules[NMOVE_CARDS]):    # 이동 카드 1장 보장 (실제 기록)
        if draw_card(hand, nh, draw, nd, disc, nc, True):
            got += 1
    for _ in range(5 + pl[P_H + H_DRAW] - got):
        draw_card(hand, nh, draw, nd, disc, nc, False)
    sort_hand(hand, nh)


# ---------------------------------------------------------------- 적 등장
@njit(cache=True)
def free_tile(pl, en, grid, nospawn, marks, mind, out):
    for tr in range(300):
        x = np.random.randint(1, GS - 1); y = np.random.randint(1, GS - 1)
        if grid[y, x] != FLOOR or (nospawn[y, x] and tr < 200) or occupied(pl, en, x, y) or enemy_at(en, x, y) >= 0:
            continue
        if tr < 150 and abs(x - pl[P_X]) + abs(y - pl[P_Y]) < mind:
            continue
        bad = False
        for m in range(MAX_E):
            if marks[m, 0] and marks[m, 1] == x and marks[m, 2] == y:
                bad = True
        if not bad:
            out[0] = x; out[1] = y
            return True
    return False


@njit(cache=True)
def add_enemy(en, t, hm, dm, bm, x, y, ordn):
    for i in range(MAX_E):
        if not en[i, N_ON]:
            en[i] = 0
            hp = rnd(ET[t, E_HP] * hm / 100.0)
            en[i, N_ON] = 1; en[i, N_T] = t; en[i, N_X] = x; en[i, N_Y] = y
            en[i, N_F] = np.random.randint(0, 4)
            en[i, N_HP] = hp; en[i, N_MHP] = hp; en[i, N_DM] = dm; en[i, N_BM] = bm; en[i, N_ORD] = ordn
            return i
    return -1


@njit(cache=True)
def place_marks(pl, en, grid, nospawn, queue, qn, marks, cap):
    """다음에 등장할 적의 표시. qn[0] 다음 순번, qn[1] 전체 수. marks: 켜짐, x, y, 대기열 번호, 소환 여부"""
    n = alive_count(en)
    out = np.zeros(2, np.int32)
    for m in range(MAX_E):
        n += marks[m, 0]
    while n < cap and qn[0] < qn[1]:
        if pl[P_DEAL] == 0 and qn[0] == 3 and pl[P_TURN] < 2 and queue[0, 0] == AGENT: break      # 마지막 전투의 두 번째 작은 보스는 4턴부터
        if not free_tile(pl, en, grid, nospawn, marks, 1, out):
            break
        for m in range(MAX_E):
            if not marks[m, 0]:
                marks[m, 0] = 1; marks[m, 1] = out[0]; marks[m, 2] = out[1]; marks[m, 3] = qn[0]; marks[m, 4] = 0
                break
        qn[0] += 1; n += 1


@njit(cache=True)
def mark_summon(pl, en, grid, nospawn, marks, t):
    """다음 차례에 t가 나타날 자리를 표시한다"""
    out = np.zeros(2, np.int32)
    if alive_count(en) < MAX_E and free_tile(pl, en, grid, nospawn, marks, 1, out):
        for m in range(MAX_E):
            if not marks[m, 0]:
                marks[m, 0] = 1; marks[m, 1] = out[0]; marks[m, 2] = out[1]; marks[m, 3] = t; marks[m, 4] = 1
                break


@njit(cache=True)
def push_all(pl, en, grid, i):
    """거리와 상관없이 모두 요원이 보는 쪽으로 한 칸 밀린다. 막히면 그대로 있고 다치지 않는다.
    대상은 게임 코드, 방향은 [추정] (실제 기록 한 번과 모든 적의 자리와 피해가 맞는 유일한 규칙)"""
    d = en[i, N_F]
    nx, ny = pl[P_X] + DX[d], pl[P_Y] + DY[d]
    if grid[ny, nx] == VOID: pl[P_HP] = 0
    elif grid[ny, nx] == FLOOR and not occupied(pl, en, nx, ny) and pl[P_ST + S_NOPUSH] == 0: pl[P_X] = nx; pl[P_Y] = ny
    for j in range(MAX_E):
        e = en[j]
        if j == i or not e[N_ON] or e[N_STUN] or e[N_DOWN] or EX[e[N_T], X_NOPUSH]: continue
        nx, ny = e[N_X] + DX[d], e[N_Y] + DY[d]
        if grid[ny, nx] == VOID: e[N_ON] = 0; e[N_HP] = 0; pl[P_VK] += 1; pl[P_FF] += 1
        elif grid[ny, nx] == FLOOR and not occupied(pl, en, nx, ny): shift_enemy(pl, e, nx, ny)
    for j in range(MAX_E):       # 따라 도는 적은 밀린 뒤에도 나를 본다
        e = en[j]
        if e[N_ON] and j != i and ET[e[N_T], E_TRACK] and e[N_STUN] == 0 and e[N_DOWN] == 0:
            dx, dy = pl[P_X] - e[N_X], pl[P_Y] - e[N_Y]
            if dx * dy == 0 and abs(dx) + abs(dy) <= ET[e[N_T], E_RANGE]: e[N_F] = face_towards(e[N_X], e[N_Y], pl[P_X], pl[P_Y], e[N_F])


@njit(cache=True)
def support_action(pl, en, grid, nospawn, marks, disc, nc, i):
    """공격 대신 하는 행동 (X_ALT)"""
    k = EX[en[i, N_T], X_ALT]
    if k == 1: pl[P_COMBO] = combo_cap(pl, pl[P_COMBO] - 3)          # prisoner_doctor (실제 기록)
    elif k == 2:                                              # prison_chef
        for j in range(MAX_E):
            if en[j, N_ON]: en[j, N_HP] = min(en[j, N_MHP], en[j, N_HP] + 8)
    elif k == 5: push_all(pl, en, grid, i)                    # renegade_agent
    elif k == 6:                                              # renegade_sonic_ninja: 부상 카드 한 장
        if nc[0] < PILE: disc[nc[0]] = INJ0 + np.random.randint(0, 6); nc[0] += 1
    elif k == 3: mark_summon(pl, en, grid, nospawn, marks, DUPLICATE)
    elif k == 4:                                              # gangster_support
        r = np.random.randint(0, 4)
        if r == 0: pl[P_COMBO] = combo_cap(pl, pl[P_COMBO] - 5)
        elif r == 1: pl[P_ENEXT] -= 2
        elif r == 2: pl[P_BNEXT] -= 5
        else: mark_summon(pl, en, grid, nospawn, marks, BACKUP)


@njit(cache=True)
def arrive(pl, en, grid, nospawn, queue, qn, marks):
    out = np.zeros(2, np.int32)
    for m in range(MAX_E):
        if not marks[m, 0]:
            continue
        x, y = marks[m, 1], marks[m, 2]
        if occupied(pl, en, x, y) or enemy_at(en, x, y) >= 0:             # 막히면 한 턴 늦어지고 자리를 옮긴다
            if free_tile(pl, en, grid, nospawn, marks, 1, out):
                marks[m, 1] = out[0]; marks[m, 2] = out[1]
            continue
        if marks[m, 4]:
            add_enemy(en, marks[m, 3], 100, 300 if marks[m, 3] == BACKUP else 100, 300 if marks[m, 3] == BACKUP else 100, x, y, 50 + m)
        else:
            q = queue[marks[m, 3]]
            add_enemy(en, q[0], q[1], q[2], q[3], x, y, marks[m, 3])
        marks[m, 0] = 0


@njit(cache=True)
def scaled_block(e, v):
    """적의 방어도 배율. 스테이지 데이터에 따로 있다 (1.25배 prison_guard의 방어도 6이 8인 실제 기록)"""
    return rnd(v * (e[N_BM] if e[N_BM] else 100) / 100.0)


# ---------------------------------------------------------------- 턴 진행
@njit(cache=True)
def begin_turn(pl, en, grid, hand, nh, draw, nd, disc, nc, rules, move, order, dist, dist2, buf):
    pl[P_TURN] += 1
    if not pl[P_ST + S_KEEPBLK]: pl[P_BLK] = 0
    if not pl[P_ST + S_KEEPDMG]: pl[P_DMOD] = 0
    pl[P_DMOD] += pl[P_BNEXT]; pl[P_BNEXT] = 0
    if pl[P_ST + S_RISE]: pl[P_DMOD] += pl[P_SV + S_RISE]
    if pl[P_TURN] % 3 == 0: pl[P_H + H_DMG] += pl[P_H + H_RISE]                # 정확히 몇 턴째인지는 [추정]
    if pl[P_TURN] % 5 == 4: pl[P_COMBO] += pl[P_H + H_CRISE]      # 4, 9턴 (실제 기록 7판)
    if pl[P_H + H_CRANK]:                                                  # 콤보 상한이 없고, 공격 없이 턴을 끝내면 콤보를 모두 잃는다
        pl[P_ST + S_UNCAP] = 99
        if pl[P_TURN] > 1 and pl[P_ATT] == 0: pl[P_COMBO] = 0
    pl[P_ATT] = 0
    if not pl[P_ST + S_KEEPDMG] or pl[P_TURN] == 1: pl[P_DMOD] += pl[P_H + H_DMG]      # 전투 내내 가는 보너스
    if pl[P_H + H_LOSE] > 0: hurt_player(pl, pl[P_H + H_LOSE], True)      # 첫 턴에도 빠지고(실제 기록), 이것으로도 쓰러진다 (사용자의 v0.7.9 첫 판)
    if pl[P_H + H_BLK] + pl[P_H + H_BLKE]: pl[P_BLK] += rnd((pl[P_H + H_BLK] + pl[P_H + H_BLKE] * alive_count(en)) * (100 + pl[P_H + H_XBLK]) / 100.0)      # Conditioning이 듣지 않고 닳지도 않는다 (실제 기록)
    pl[P_CNT] = 0; pl[P_DODGE] = 0; pl[P_CC] = 0; pl[P_CSTUN] = 0; pl[P_CBLEED] = 0; pl[P_CDMOD] = 0; pl[P_CKIND] = 0; pl[P_C0:P_C0 + 6] = 0
    pl[P_EN] = max(0, pl[P_MEN] + pl[P_H + H_EN] + pl[P_ENEXT] + (pl[P_EN] if pl[P_ST + S_KEEPEN] else 0)); pl[P_ENEXT] = 0
    for s in range(1, NST):
        if 0 < pl[P_ST + s] < 99:
            pl[P_ST + s] -= 1
            if pl[P_ST + s] == 0: pl[P_SV + s] = 0
    pl[P_COMBO] = min(pl[P_COMBO], combo_cap(pl, pl[P_COMBO]))
    new_hand(pl, hand, nh, draw, nd, disc, nc, rules)
    if pl[P_H + H_FREE] and nh[0] < HAND:
        hand[nh[0]] = BONUS; nh[0] += 1; sort_hand(hand, nh)
    allb = 0
    for i in range(MAX_E):
        e = en[i]
        if e[N_ON]:
            allb += ET[e[N_T], E_BLKALL]
    for i in range(MAX_E):
        e = en[i]
        if not e[N_ON]:
            continue
        t = e[N_T]
        c4, u = e[N_AGE] % 4, EX[t, X_UTIL]
        if u == 1 or u == 2: c4 = 3 if np.random.random() < 0.25 else 0      # 네 턴에 한 번인데 어느 턴부터 세는지는 판마다 다르다 (ninja_armoured의 실제 기록 12번)
        if EX[t, X_BLK1] + EX[t, X_BLKADD]:       # 턴이 바뀌어도 남는 방어도
            if EX[t, X_BLK1] and e[N_AGE] % 3 == 0: e[N_BLK] = scaled_block(e, EX[t, X_BLK1])      # 나온 턴부터 세 턴마다 처음 값으로 되돌아온다 (실제 기록)
            if c4 < 3: e[N_BLK] += scaled_block(e, EX[t, X_BLKADD])
        else:
            e[N_BLK] = scaled_block(e, ET[t, E_BLK]) + allb
        if u == 1 and c4 == 3 or EX[t, X_BALL]:
            for j in range(MAX_E):
                if en[j, N_ON] and (j != i or u != 1): en[j, N_BOOST] += 3 if u == 1 else EX[t, X_BALL]
        if u == 2 and c4 == 3: pl[P_DMOD] -= 2
        if u == 3:
            if e[N_AGE] % 3 == 0: e[N_BLK] += 10
            elif e[N_AGE] % 3 == 1: e[N_HP] = min(e[N_MHP], e[N_HP] + 10)
            else: e[N_BOOST] += 1
        e[N_AUTO] = ET[t, E_AUTO]
        if ET[t, E_BOOST] and e[N_AGE] > 0:
            e[N_BOOST] += 1
        e[N_ARMED] = 0; e[N_VULN] = 0; e[N_DODGE] = EX[t, X_DODGE]
        if u == 4:                             # renegade_agent: 방어 18, 회피, 반격, 방어 18 (실제 기록 5턴)
            if c4 == 0 or c4 == 3: e[N_BLK] += scaled_block(e, 18)
            e[N_DODGE] = 1 if c4 == 1 else 0
            e[N_CNTR] = 25 if c4 == 2 else 0
            if c4 == 3: e[N_BOOST] -= 1        # 3연타 8씩 24
            elif c4 == 0 and e[N_AGE] > 0: e[N_BOOST] += 1
        if u == 5: e[N_AUTO] = 1
        s = ET[t, E_SUMMON]
        e[N_INTENT] = 1 if s and e[N_AGE] % s == s - 1 else 0
        k = EX[t, X_ALT]
        if k == 5: e[N_INTENT] = (0, 3, 1, 0)[c4]
        elif k == 6: e[N_INTENT] = 3 if e[N_AGE] % 3 == 2 else 0
        elif k == 4 or k and c4 == 3: e[N_INTENT] = 3
        e[N_AGE] += 1
    if move:
        n = turn_order(en, rules[ORDER_MODE], order)
        for k in range(n):
            if not en[order[k], N_ON]: continue      # 앞에서 일어난 적에게 밟혀 쓰러졌다
            if en[order[k], N_DOWN] > 0:           # 쓰러진 적은 제자리에서 일어나 나를 본다. 그 칸에 누가 있으면 5 피해를 주고 계속 누워 있다 (실제 기록)
                e = en[order[k]]
                j = standing_at(en, e[N_X], e[N_Y])
                if pl[P_X] == e[N_X] and pl[P_Y] == e[N_Y]: hurt_player(pl, 5, False); e[N_INTENT] = 2
                elif j >= 0: hurt_enemy(pl, en, j, 5, True); e[N_INTENT] = 2
                elif not occupied(pl, en, e[N_X], e[N_Y]):
                    e[N_DOWN] = 0
                    if e[N_STUN] == 0: enemy_move(pl, en, grid, rules, order[k], dist, dist2, buf, 0)
            elif en[order[k], N_STUN] == 0:
                e = en[order[k]]
                # 방금 증원으로 나온 적은 움직이지 않고 방향만 돌린다 (실제 기록)
                if e[N_T] == GBOSS and pl[P_TURN] > 1 and sidestep(pl, en, grid, order[k], dist): continue
                enemy_move(pl, en, grid, rules, order[k], dist, dist2, buf, 0 if pl[P_TURN] > 1 and e[N_AGE] == 1 else ET[e[N_T], E_MOVE])
    for i in range(MAX_E):       # 뒤에 움직인 적이 앞을 막거나 비킬 수 있어 모두 움직인 뒤에 정한다 (실제 기록)
        e = en[i]
        if e[N_ON]:
            e[N_ARMED] = 1 if e[N_INTENT] == 0 and e[N_DOWN] == 0 and hits_friend(pl, en, grid, strike_kind(e), e[N_X], e[N_Y], e[N_F], buf) else 0


@njit(cache=True)
def end_turn(pl, en, grid, nospawn, hand, nh, draw, nd, disc, nc, queue, qn, marks, rules, cap, order, dist, dist2, buf):
    for h in range(nh[0]):
        if hand[h] == HEMO:
            hurt_player(pl, 6, True)
        if CT[hand[h], C_TDMG]:                # 쓰지 않으면 다치는 카드 (uncontrolled_power, force_act)
            hurt_player(pl, CT[hand[h], C_TDMG], True); pl[P_COMBO] = combo_cap(pl, pl[P_COMBO] - CT[hand[h], C_TCOMBO])
    for h in range(nh[0]):                     # injury_winded는 손패를 버린 뒤인 적의 차례에는 듣지 않는다 (실제 기록)
        if hand[h] == WINDED: hand[h] = MINOR
    n = turn_order(en, rules[ORDER_MODE], order)
    for k in range(n):
        i = order[k]
        e = en[i]
        if not e[N_ON] or pl[P_HP] <= 0:
            continue
        if e[N_BLEED] + e[N_DOT] > 0:
            hurt_enemy_raw(pl, en, i, e[N_BLEED] + e[N_DOT]); e[N_BLEED] = max(0, e[N_BLEED] - 1)
            if not e[N_ON]:
                continue
        if e[N_STUN] > 0:
            e[N_STUN] -= 1
            continue
        if e[N_DOWN] > 0:
            continue
        if e[N_INTENT] == 1:
            for _ in range(1 if e[N_T] == AGENT else 2): mark_summon(pl, en, grid, nospawn, marks, (GRUNT_R if np.random.random() < 0.5 else GRUNT_S) if e[N_T] == AGENT else MELEE_ID)
        elif e[N_INTENT] == 3:
            support_action(pl, en, grid, nospawn, marks, disc, nc, i)
        elif e[N_ARMED] or e[N_INTENT] == 0 and hits_friend(pl, en, grid, strike_kind(e), e[N_X], e[N_Y], e[N_F], buf):   # 앞선 공격에 밀려 범위에 들어와도 맞는다 (실제 기록)
            enemy_attack(pl, en, grid, hand, nh, disc, nc, rules, i, buf)
            if pl[P_PX]: rearm(pl, en, grid, buf)      # 다가가거나 밀려간 적이 아직 차례가 안 온 적의 범위에 들면 그 적도 공격한다 (실제 기록)
    if pl[P_BLEED] > 0:                        # 출혈: 적의 차례가 끝난 뒤 값만큼 다치고 1씩 줄어든다 (실제 기록)
        hurt_player(pl, pl[P_BLEED], True); pl[P_BLEED] -= 1
    if pl[P_HP] <= 0:
        return
    arrive(pl, en, grid, nospawn, queue, qn, marks)
    place_marks(pl, en, grid, nospawn, queue, qn, marks, cap)
    begin_turn(pl, en, grid, hand, nh, draw, nd, disc, nc, rules, True, order, dist, dist2, buf)


# ---------------------------------------------------------------- 합법 행동
@njit(cache=True)
def card_cost(pl, hand, nh, c):
    k = CT[c, C_COST]
    if k < 0:
        return max(1, pl[P_EN])            # X 비용: 남은 기력을 모두 쓴다
    if pl[P_ST + S_FREE]:
        return 0
    if CT[c, C_TYPE] == 1: k += pl[P_H + H_RIB]
    if CT[c, C_TYPE] == 3:
        k += pl[P_H + H_LEG]
        for h in range(nh[0]):
            if hand[h] == LEG:
                k += 1
    return max(0, k + hand_passive(hand, nh, 4) - hand_passive(hand, nh, 2))


@njit(cache=True)
def no_down(e):
    """쓰러뜨릴 수 없는 적인가 (게임 데이터의 CanBeDowned). 요원은 모두 밀기를 준비한 턴에만 TemporaryHeavy로 그렇게 된다 (실제 기록 6번)"""
    return ET[e[N_T], E_HEAVY] and e[N_T] != GBOSS or e[N_T] == AGENT and e[N_AGE] % 4 == 2


@njit(cache=True)
def next_to_obstacle(grid, x, y, d):
    for k in (0, 1, 3):
        f = (d + k) % 4
        if grid[y + DY[f], x + DX[f]] != FLOOR:      # 추락 칸은 되는 곳(23번)도 안 되는 곳(9번)도 있다. 기록만으로는 구별할 수 없다
            return True
    return False


@njit(cache=True)
def open_tile(pl, en, grid, x, y):
    return grid[y, x] == FLOOR and not occupied(pl, en, x, y)


@njit(cache=True)
def row_has_enemy(en, x, y, d):
    """d 방향을 볼 때 (x, y)를 가운데로 한 가로 세 칸에 적이 있는가"""
    rx, ry = DX[(d + 1) % 4], DY[(d + 1) % 4]
    for k in range(-1, 2):
        i = enemy_at(en, x + k * rx, y + k * ry)
        if i >= 0 and en[i, N_DOWN] == 0:
            return True
    return False


@njit(cache=True)
def legal_target(pl, en, grid, rules, c, dx, dy, dist):
    """dist: 플레이어에서의 걸음 수 (유닛 통과 불가)"""
    tgt = CT[c, C_TGT]
    if tgt < 0:
        return False
    if tgt == 0:
        if dx != 0 or dy != 0:
            return False
        if CT[c, C_AREA] == 5:                 # shock: 쓰러진 적이 있어야 한다
            for i in range(MAX_E):
                if en[i, N_ON] and en[i, N_DOWN]: return True
            return False
        return True
    if dx == 0 and dy == 0:
        return False
    px, py = pl[P_X], pl[P_Y]
    x, y = px + dx, py + dy
    if x < 1 or y < 1 or x >= GS - 1 or y >= GS - 1 or grid[y, x] != FLOOR:
        return False
    line = dx == 0 or dy == 0
    m = abs(dx) + abs(dy)
    if CT[c, C_TAUNT]:                     # 도발: 거리와 방향에 상관없이 적 하나 (행동 규격상 3칸까지)
        i = enemy_at(en, x, y)
        return i >= 0 and en[i, N_STUN] == 0 and en[i, N_DOWN] == 0 and en[i, N_INTENT] != 2
    if tgt == 1:
        i = enemy_at(en, x, y)
        if CT[c, C_RANGED] == 2:           # 방향에 상관없이 적 하나를 고르는 카드
            return i >= 0
        if not line or m > CT[c, C_RANGE] or m < CT[c, C_MINR]:
            return False
        sx, sy = int(dx > 0) - int(dx < 0), int(dy > 0) - int(dy < 0)      # numpy의 참/거짓은 numba 없이는 서로 뺄 수 없다
        d = face_towards(0, 0, dx, dy, 0)
        if CT[c, C_AREA] == 2:             # 앞 가로 세 칸: 가운데가 비어도 옆에 적이 있으면 쓸 수 있다
            if not row_has_enemy(en, x, y, d):
                return False
        elif i < 0 or (en[i, N_DOWN] > 0) != (CT[c, C_NEEDT] == 1) or CT[c, C_NEEDT] == 2 and en[i, N_STUN] == 0:
            return False                   # 쓰러진 적은 전용 카드로만 고를 수 있다
        for k in range(1, m):
            g = grid[py + sy * k, px + sx * k]
            if g != FLOOR and not (CT[c, C_RANGED] == 1 and g != WALL) or occupied(pl, en, px + sx * k, py + sy * k):
                return False               # 원거리 카드는 낮은 장애물 너머로 던질 수 있다 [추정]
        w = CT[c, C_WALL]
        if w == 1:
            return next_to_obstacle(grid, x, y, d)
        if w == 2:                         # wall_jump_punch: 내 등 뒤가 벽이나 장애물
            return grid[py - sy, px - sx] != FLOOR
        if w == 3:                         # wall_run_kick: 바로 앞칸의 옆이 벽이나 장애물
            return grid[py + sy + sx, px + sx + sy] != FLOOR or grid[py + sy - sx, px + sx - sy] != FLOOR
        if CT[c, C_ADV] < 0 and not open_tile(pl, en, grid, px - sx, py - sy):
            return False                   # flash_kick: 물러날 칸이 없으면 쓸 수 없다 (게임 코드)
        t = CT[c, C_THROW]
        if (c == THROW or c == THROW_UP) and no_down(en[i]): return False      # throw는 쓰러뜨릴 수 없는 적에게 쓸 수 없다 (실제 기록 12번)
        if t == 8:                         # rising_knee: 밀리거나 쓰러져서 그 칸이 비어야 한다 (게임 코드). 부딪히는 피해 4도 센다 (실제 기록 3번)
            if en[i, N_DODGE] > 0 and en[i, N_STUN] == 0: return False
            free = grid[y + sy, x + sx] == VOID or open_tile(pl, en, grid, x + sx, y + sy)
            if free and EX[en[i, N_T], X_NOPUSH] == 0: return True
            return (0 if front_guard(pl, en[i]) else CT[c, C_DMG] + pl[P_DMOD]) + (4 if EX[en[i, N_T], X_NOPUSH] == 0 else 0) >= en[i, N_HP] + en[i, N_BLK]
        if t == 2:                         # suplex: 등 뒤로 던진다
            return grid[py - sy, px - sx] == VOID or open_tile(pl, en, grid, px - sx, py - sy)
        if t == 3:                         # tackle: 적의 뒤가 비어야 한다
            return grid[y + sy, x + sx] == VOID or open_tile(pl, en, grid, x + sx, y + sy)
        if t == 4:
            return open_tile(pl, en, grid, x + sx, y + sy)
        if t == 5:
            return open_tile(pl, en, grid, px - sx, py - sy) or open_tile(pl, en, grid, px + sy, py + sx) or open_tile(pl, en, grid, px - sy, py - sx)
        return True
    if occupied(pl, en, x, y):
        return False
    r, kind = CT[c, C_MRANGE], CT[c, C_MKIND]
    if kind == 1 or rules[SLIP_SHIFT_FREE]:
        if m <= r and dist[y, x] <= r and (line or not rules[LINE_MOVE]) and (not line or dist[y, x] == m):
            return True
    if kind == 2 and line and m == 2:          # shift: 붙은 적의 반대편
        return occupied(pl, en, px + dx // 2, py + dy // 2)
    if kind == 4:                              # flip: 가운데에 무엇이 있든 두 칸 앞
        return line and m == 2 and grid[py + dy // 2, px + dx // 2] != VOID
    if kind == 5:                              # vault: 장애물 너머
        return line and m == 2 and grid[py + dy // 2, px + dx // 2] in (WALL, HALF)
    if kind == 3 and abs(dx) == 1 and abs(dy) == 1:   # slip: 붙은 적의 옆
        return occupied(pl, en, px + dx, py) or occupied(pl, en, px, py + dy)      # 다른 쪽이 벽이나 다른 유닛이어도 된다 (실제 기록 252번)
    return False


@njit(cache=True)
def fill_mask(pl, en, grid, hand, nh, rules, mask, dist):
    mask[:] = False
    mask[END_TURN] = True
    bfs(pl, en, grid, pl[P_X], pl[P_Y], dist, False)
    for h in range(min(nh[0], HAND)):
        c = hand[h]
        if CT[c, C_TGT] < 0 or pl[P_EN] < card_cost(pl, hand, nh, c) or pl[P_COMBO] < CT[c, C_NEED] + pl[P_SV + S_NEED] or pl[P_HP] + CT[c, C_HEAL] <= 0:
            continue
        if h > 0 and hand[h - 1] == c:
            continue                   # 같은 카드가 여러 장이면 첫 장만
        for k in range(NT):
            if legal_target(pl, en, grid, rules, c, OFFS[k, 0], OFFS[k, 1], dist):
                mask[h * NT + k] = True


# ---------------------------------------------------------------- 카드 사용
@njit(cache=True)
def base_damage(pl, hand, nh, nd, nc, c, combo, energy):
    """대상과 상관없이 정해지는 한 대의 피해"""
    b = CT[c, C_DMG] + CT[c, C_DPC] * combo
    s = CT[c, C_SRC]
    if s: b += CT[c, C_SRCM] * (pl[P_BLK] if s == 1 else nd[0] if s == 2 else nc[0] if s == 3 else energy)
    if b > 0 or CT[c, C_STUND] or CT[c, C_HITS] > 0 and CT[c, C_AREA] < 4:      # 피해가 0인 공격 카드에도 이번 턴 보너스가 붙는다 (push, scratch, shove의 실제 기록)
        if CT[c, C_AREA] != 5: b += pl[P_DMOD] + hand_passive(hand, nh, 3)
        for h in range(nh[0]):
            if hand[h] == ARM: b -= 2
        if pl[P_ST + S_MULT]: b = b * pl[P_SV + S_MULT] // 100
    return b


@njit(cache=True)
def dodges(e):
    """이번 한 대를 피하는가. 여러 번 때리는 카드는 첫 대만 피하고 (ppp_combo의 실제 기록), 기절한 적은 피하지 못한다 (게임 코드)"""
    if e[N_DODGE] <= 0 or e[N_STUN] > 0: return False
    e[N_DODGE] = -1
    return True


@njit(cache=True)
def sidestep(pl, en, grid, i, dist):
    """gangster_boss는 일직선으로 두 칸 떨어져 있으면 자기 차례에 대각선 옆 칸으로 옮긴다 (실제 기록 3번 모두). 빈 칸이 없으면 False"""
    e = en[i]
    dx, dy = pl[P_X] - e[N_X], pl[P_Y] - e[N_Y]
    if dx * dy != 0 or abs(dx) + abs(dy) != 2: return False
    bfs(pl, en, grid, e[N_X], e[N_Y], dist, False)
    best, bx, by = -1.0, 0, 0
    for x in (pl[P_X] - 1, pl[P_X] + 1):
        for y in (pl[P_Y] - 1, pl[P_Y] + 1):
            if dist[y, x] <= 2:
                v = np.random.random()
                if v > best: best = v; bx = x; by = y
    if best < 0: return False
    e[N_X] = bx; e[N_Y] = by
    if np.random.random() < 0.5: e[N_F] = 1 if pl[P_X] > bx else 3
    else: e[N_F] = 0 if pl[P_Y] > by else 2
    return True


@njit(cache=True)
def guarded(e, x, y):
    """(x, y)에서 하는 공격을 앞의 방패로 막는가"""
    dx, dy = x - e[N_X], y - e[N_Y]
    return EX[e[N_T], X_FRONT] == 1 and e[N_STUN] == 0 and e[N_DOWN] == 0 and DX[e[N_F]] * dx + DY[e[N_F]] * dy == abs(dx) + abs(dy)


@njit(cache=True)
def front_guard(pl, e):
    """방패를 든 적을 앞에서 때리는가. 피해만 막고 밀치기 같은 효과는 듣는다 (실제 기록)"""
    return guarded(e, pl[P_X], pl[P_Y])


@njit(cache=True)
def strike_back(pl, en, grid):
    """이번 카드로 맞은 적의 반격. 붙어 있을 때만 [추정]"""
    for i in range(MAX_E):
        e = en[i]
        if not e[N_HIT]:
            continue
        spiky = e[N_HIT] == 2
        e[N_HIT] = 0
        t = e[N_T]
        if not e[N_ON] or pl[P_HP] <= 0: continue
        if EX[t, X_THORN] and spiky: hurt_player(pl, max(0, EX[t, X_THORN] + e[N_BOOST] + pl[P_H + H_TAKE]), False)      # 방어도가 남아 있을 때만, 적의 피해 증감이 붙는다. 때린 뒤 떨어져 있어도 찔린다 (실제 기록)
        if abs(pl[P_X] - e[N_X]) + abs(pl[P_Y] - e[N_Y]) != 1 and e[N_CNTR] == 0 or pl[P_HP] <= 0: continue      # 요원의 반격은 떨어져 있어도 나온다 (long_strike의 실제 기록)
        cnt = EX[t, X_CNT] + e[N_CNTR]
        if cnt and e[N_STUN] == 0 and e[N_DOWN] == 0:
            if pl[P_DODGE] > 0:
                pl[P_DODGE] -= 1
                continue
            hurt_player(pl, max(0, rnd(cnt * e[N_DM] / 100.0) + e[N_BOOST] + pl[P_H + H_TAKE]), False)      # 받는 피해를 줄이는 강화(distraction)는 반격에도 듣는다 (실제 기록 6번)
            if pl[P_BLK] == 0: pl[P_BLEED] += EX[t, X_CBLEED]
            if EX[t, X_CPUSH] and pl[P_HP] > 0: push_player(pl, en, grid, face_towards(e[N_X], e[N_Y], pl[P_X], pl[P_Y], 0))


@njit(cache=True)
def hit_enemy(pl, en, i, c, base, count):
    """카드의 공격 효과를 적 하나에 적용한다 (밀치기와 던지기는 따로)"""
    e = en[i]
    if CT[c, C_HITS] > 0 and not NODODGE[c] and not CT[c, C_DOWN] and dodges(e): return       # 피한 공격은 피해도 효과도 콤보도 없다. 쓰러뜨리는 공격(throw)은 피하지 못한다 (실제 기록 2번, 게임 코드)
    if CT[c, C_DMG] + CT[c, C_DPC] > 0 or CT[c, C_SRC] or base > 0: e[N_HIT] = max(e[N_HIT], 2 if e[N_BLK] > 0 else 1)
    stopped = False                                  # 방어도가 피해를 모두 막으면 기절하지 않는다 (throat_punch의 실제 기록 4번)
    miss = CT[c, C_WALL] != 1 and front_guard(pl, e)      # 벽에 찧는 wall_takedown은 방패로 막지 못한다 (실제 기록)
    if (base > 0 or CT[c, C_STUND]) and not miss:
        d = base
        if e[N_STUN] > 0: d += CT[c, C_STUND]
        if CT[c, C_HEAVY] and ET[e[N_T], E_HEAVY]: d = d * CT[c, C_HEAVY] // 100
        if d > 0:
            d += e[N_VULN]
            stopped = CT[c, C_PIERCE] != 1 and e[N_BLK] >= d
            if CT[c, C_PIERCE] == 1: hurt_enemy_raw(pl, en, i, d)
            else: hurt_enemy(pl, en, i, d, False)
            if e[N_ON] and e[N_BLK] == 0:
                e[N_BLEED] += pl[P_SV + S_BLEEDALL] + pl[P_SV + S_BLEEDONE]
    if count and not ((miss or base <= 0 and CT[c, C_HITS] > 0) and CT[c, C_PUSH] * (1 - EX[e[N_T], X_NOPUSH]) + CT[c, C_STUND] + CT[c, C_DOWN] + (CT[c, C_NOAUTO] & 2) + CT[c, C_STUN] + CT[c, C_BLEED] + CT[c, C_WEAK] + CT[c, C_VULN] + CT[c, C_THROW] == 0): pl[P_COMBO] = combo_cap(pl, pl[P_COMBO] + 1)
    if e[N_ON]:
        if not stopped: e[N_STUN] += CT[c, C_STUN]
        if CT[c, C_BLEED]:
            if CT[c, C_PIERCE] == 2: e[N_DOT] += CT[c, C_BLEED]
            elif CT[c, C_PIERCE] == 1 or e[N_BLK] == 0: e[N_BLEED] += CT[c, C_BLEED]
        e[N_BOOST] -= CT[c, C_WEAK]
        e[N_VULN] += CT[c, C_VULN]
        if CT[c, C_NOAUTO] & 2: e[N_BLK] = 0
        if CT[c, C_DOWN] and not no_down(e): e[N_DOWN] = 1
    elif CT[c, C_KILLE]:
        pl[P_EN] += CT[c, C_KILLE]


@njit(cache=True)
def pick_dir(pl, en, grid, i, d, kind, buf):
    """칸을 하나 더 고르는 카드의 선택. 0 redirect(적이 볼 방향) 1 shove(밀 방향) 2 human_shield(옮길 방향). 실게임도 이 함수로 고른다"""
    e = en[i]
    best, bs = -1, -99
    for q in range(1, 5):
        f = (d + q) % 4
        s = 0
        if kind == 0:                      # 다른 적을 많이 맞히고 나는 안 맞는 쪽
            n = area_tiles(pl, en, grid, strike_kind(e), e[N_X], e[N_Y], f, False, buf)
            for k in range(n):
                if buf[k, 0] == pl[P_X] and buf[k, 1] == pl[P_Y] or pl[P_HHP] > 0 and buf[k, 0] == pl[P_HX] and buf[k, 1] == pl[P_HY]: s -= 5
                elif enemy_at(en, buf[k, 0], buf[k, 1]) >= 0: s += 1
        elif kind == 1:                    # 추락, 적끼리 충돌, 장애물 충돌, 빈칸 순
            if q % 2 == 0: continue
            x, y = e[N_X] + DX[f], e[N_Y] + DY[f]
            g = grid[y, x]
            s = 9 if g == VOID else (3 if g != FLOOR else (5 if enemy_at(en, x, y) >= 0 else (-5 if occupied(pl, en, x, y) else 0)))
        else:                              # 다른 적의 공격 범위 안에 놓는다
            x, y = pl[P_X] + DX[f], pl[P_Y] + DY[f]
            if q == 4 or not open_tile(pl, en, grid, x, y): continue
            for j in range(MAX_E):
                o = en[j]
                if j != i and o[N_ON] and o[N_INTENT] == 0 and o[N_STUN] == 0 and o[N_DOWN] == 0:
                    n = area_tiles(pl, en, grid, strike_kind(o), o[N_X], o[N_Y], o[N_F], True, buf)
                    for k in range(n):
                        if buf[k, 0] == x and buf[k, 1] == y: s += enemy_damage(o)
        if s > bs: bs = s; best = f
    return best


@njit(cache=True)
def throw_enemy(pl, en, grid, i, d, kind, buf):
    """1 자리 바꿔 던지기 2 등 뒤로 3 밀고 들어가기 4 타고 넘기 5 옮기기 6, 7 자리 바꾸기"""
    e = en[i]
    px, py, x, y = pl[P_X], pl[P_Y], e[N_X], e[N_Y]
    if kind == 1 or kind == 6 or kind == 7:
        pl[P_X] = x; pl[P_Y] = y
        if e[N_ON]:
            shift_enemy(pl, e, px, py)
            if kind != 1: e[N_F] = d                 # 자리를 바꾼 뒤 나를 본다 (실제 기록 10번)
    elif kind == 2 or kind == 3:
        s = -1 if kind == 2 else 2
        if kind == 3: pl[P_X] = x; pl[P_Y] = y
        if e[N_ON]:
            nx, ny = px + s * DX[d], py + s * DY[d]
            if grid[ny, nx] == VOID: e[N_ON] = 0; e[N_HP] = 0
            else: shift_enemy(pl, e, nx, ny)
    elif kind == 4:
        pl[P_X] = x + DX[d]; pl[P_Y] = y + DY[d]
    elif kind == 5:
        f = pick_dir(pl, en, grid, i, d, 2, buf)
        if f >= 0: shift_enemy(pl, e, px + DX[f], py + DY[f]); e[N_F] = f


@njit(cache=True)
def on_discard(pl, hand, nh, c):
    pl[P_COMBO] = combo_cap(pl, pl[P_COMBO] + CT[c, C_DISCC])
    v = pl[P_SV + S_ONDISC]
    if v > 0: gain_block(pl, hand, nh, v)
    elif v < 0: pl[P_DMOD] -= v


@njit(cache=True)
def card_piles(pl, hand, nh, draw, nd, disc, nc, c, energy):
    """카드를 버리고 뽑고 더하는 효과. 고르는 카드는 무작위로 본다"""
    n = 0
    m = CT[c, C_DISC]
    if CT[c, C_DISC] == 1 and CT[c, C_DRAW] and CT[c, C_CHOOSE]:         # draw_and_discard: 먼저 뽑고 버린다
        for _ in range(CT[c, C_DRAW]): draw_card(hand, nh, draw, nd, disc, nc, False)
    if m >= 98:
        k = 0
        for h in range(nh[0]):
            q = hand[h]
            if m == 98 and (CT[q, C_TYPE] == 1 or CT[q, C_TYPE] == 6):
                hand[k] = q; k += 1
            else:
                n += 1
                if nc[0] < PILE: disc[nc[0]] = q; nc[0] += 1
        nh[0] = k
        for k in range(n): on_discard(pl, hand, nh, disc[nc[0] - 1 - k])
    else:
        for _ in range(min(m, nh[0])):
            h = np.random.randint(0, nh[0]); q = hand[h]
            nh[0] -= 1; hand[h] = hand[nh[0]]; n += 1
            if nc[0] < PILE: disc[nc[0]] = q; nc[0] += 1
            on_discard(pl, hand, nh, q)
    k = energy if CT[c, C_XDRAW] else (n if CT[c, C_DRAWEQ] else (0 if m == 1 and CT[c, C_CHOOSE] else CT[c, C_DRAW]))
    for _ in range(k): draw_card(hand, nh, draw, nd, disc, nc, False)
    pl[P_RETN] += CT[c, C_RETN]
    a = CT[c, C_ADD]
    if a == 10:                                      # rewind: 버린 더미를 바로 섞어 넣는다
        shuffle_disc(draw, nd, disc, nc)
    for _ in range(CT[c, C_ADDN]):
        if a == 9:                                   # 손패 한 장을 강화판으로
            for _ in range(12):
                if nh[0] == 0: break
                h = np.random.randint(0, nh[0])
                if UPGRADE[hand[h]] != hand[h]: hand[h] = UPGRADE[hand[h]]; break
        elif a == 11:
            if nh[0]:
                h = np.random.randint(0, nh[0]); nh[0] -= 1; hand[h] = hand[nh[0]]
        elif a == 8:
            if nc[0] and nh[0] < HAND:
                h = np.random.randint(0, nc[0]); hand[nh[0]] = disc[h]; nh[0] += 1; nc[0] -= 1; disc[h] = disc[nc[0]]
        elif a == 4:
            if nc[0] < PILE: disc[nc[0]] = SLOWB; nc[0] += 1
        elif nh[0] < HAND:
            q = JAB if a == 1 else JABU if a == 2 else FORCE
            if a == 5 or a == 6:
                want = 1 if a == 5 else 3
                q = STARTER[0]
                for _ in range(200):
                    r = REWARDS[np.random.randint(0, len(REWARDS))]
                    if CT[r, C_TYPE] == want: q = r; break
            elif a == 7:
                q = -1
                for h in range(nh[0]):
                    if CT[hand[h], C_TYPE] == 1 and (q < 0 or np.random.random() < 0.5): q = hand[h]
            if q >= 0: hand[nh[0]] = q; nh[0] += 1


@njit(cache=True)
def follow(pl, en, grid, i, dist):
    """내가 움직이면 한 칸 다가와 나를 본다. 이번 턴에 공격하지 않으면 한 칸 물러난다 (prisoner_doctor의 실제 기록)"""
    e = en[i]
    away = e[N_INTENT] == 3
    if away or abs(pl[P_X] - e[N_X]) + abs(pl[P_Y] - e[N_Y]) > 1:
        bfs(pl, en, grid, pl[P_X], pl[P_Y], dist, False)
        best, d = 98.0, -1
        for f in range(4):
            x, y = e[N_X] + DX[f], e[N_Y] + DY[f]
            if dist[y, x] >= 99 or dist[y, x] == 0: continue
            v = (-abs(x - pl[P_X]) - abs(y - pl[P_Y]) if away else dist[y, x]) + np.random.random() * 0.5 + (0.3 if f % 2 == 0 else 0.0)
            if v < best: best = v; d = f
        if d >= 0: e[N_X] += DX[d]; e[N_Y] += DY[d]
    e[N_F] = face_towards(e[N_X], e[N_Y], pl[P_X], pl[P_Y], e[N_F])


@njit(cache=True)
def force_attack(pl, en, grid, hand, nh, disc, nc, rules, i, buf):
    """적이 지금 바로 공격하고 이번 적 차례에는 쉰다"""
    e = en[i]
    if e[N_ON] and e[N_STUN] == 0 and e[N_DOWN] == 0 and e[N_INTENT] == 0 and pl[P_HP] > 0:
        e[N_ARMED] = 0; e[N_INTENT] = 2
        enemy_attack(pl, en, grid, hand, nh, disc, nc, rules, i, buf)


@njit(cache=True)
def play_card(pl, en, grid, hand, nh, draw, nd, disc, nc, rules, slot, k, dist, buf):
    c = hand[slot]
    dx, dy = OFFS[k, 0], OFFS[k, 1]
    x0, y0, aimed = pl[P_X], pl[P_Y], en[:, N_ARMED] == 1
    energy = pl[P_EN]
    pl[P_EN] -= min(energy, card_cost(pl, hand, nh, c))
    if CT[c, C_COST] >= 0: use_status(pl, S_FREE)
    dup = pl[P_ST + S_DUP] > 0
    use_status(pl, S_DUP)
    attack = CT[c, C_TYPE] == 1 or CT[c, C_TYPE] == 6
    if attack: pl[P_ATT] = 1
    j = 0
    for h in range(nh[0]):
        if h != slot and not (attack and hand[h] == FORCE) and hand[h] != BONUS:      # 공격 카드를 쓰면 force_act가 사라진다
            hand[j] = hand[h]; j += 1
            if CT[hand[h], C_CDMGSELF]: hurt_player(pl, CT[hand[h], C_CDMGSELF], True)
    nh[0] = j
    combo0 = pl[P_COMBO]
    base = base_damage(pl, hand, nh, nd, nc, c, combo0, energy)
    blk0 = pl[P_BLK]
    if not CT[c, C_EXH] and nc[0] < PILE:
        disc[nc[0]] = c; nc[0] += 1
    if CT[c, C_BLOCK] >= 0: gain_block(pl, hand, nh, CT[c, C_BLOCK] + CT[c, C_XBLK] * energy)
    elif not CT[c, C_NOAUTO] & 2: pl[P_BLK] = 0      # 방어도를 모두 잃는다 (move_lose_block)
    pl[P_EN] += CT[c, C_ENOW]
    pl[P_ENEXT] += CT[c, C_ENEXT]
    pl[P_HP] = min(pl[P_MHP], pl[P_HP] + CT[c, C_HEAL] + CT[c, C_XHEAL] * energy)
    pl[P_DODGE] += CT[c, C_DODGE]
    if CT[c, C_CKIND]:
        if pl[P_CNT]:
            for q, v in enumerate((pl[P_CDMG], pl[P_CC], pl[P_CSTUN], pl[P_CBLEED], pl[P_CDMOD], pl[P_CKIND])): pl[P_C0 + q] = v
        pl[P_CNT] += 1; pl[P_CDMG] = CT[c, C_CNT]; pl[P_CC] = CT[c, C_CC]; pl[P_CSTUN] = CT[c, C_CSTUN]
        pl[P_CBLEED] = CT[c, C_CBLEED]; pl[P_CDMOD] = CT[c, C_CDMOD]; pl[P_CKIND] = CT[c, C_CKIND]
    moved = False
    tgt = CT[c, C_TGT]
    force = CT[c, C_FORCE]
    armed = np.zeros(MAX_E, np.int32)
    for i in range(MAX_E): armed[i] = en[i, N_ON] and en[i, N_ARMED] == 1
    if CT[c, C_TAUNT]:
        force_attack(pl, en, grid, hand, nh, disc, nc, rules, enemy_at(en, pl[P_X] + dx, pl[P_Y] + dy), buf)
        tgt = 0                                      # 도발은 자동 공격을 부르지 않는다
    if tgt == 0 and CT[c, C_AREA] >= 4:              # 모든 적 (5는 쓰러진 적만)
        for i in range(MAX_E):
            if en[i, N_ON] and (CT[c, C_AREA] == 4 or en[i, N_DOWN]):
                hit_enemy(pl, en, i, c, base, CT[c, C_HITS] > 0)
                if CT[c, C_BLEEDM] == 1: en[i, N_BLEED] *= 2
    if tgt == 1:
        d = face_towards(0, 0, dx, dy, 0)
        m = abs(dx) + abs(dy)
        area = CT[c, C_AREA]
        if force == 4:                               # get_over_here: 내 쪽으로 두 칸까지 걸어오게 한다
            i = enemy_at(en, pl[P_X] + dx, pl[P_Y] + dy)
            q = min(2, m - 1)
            shift_enemy(pl, en[i], pl[P_X] + DX[d] * (m - q), pl[P_Y] + DY[d] * (m - q))
        elif force == 1:                             # redirect: 다른 적을 맞힐 수 있는 쪽으로 돌려 바로 공격시킨다
            i = enemy_at(en, pl[P_X] + dx, pl[P_Y] + dy)
            en[i, N_F] = pick_dir(pl, en, grid, i, d, 0, buf)
            force_attack(pl, en, grid, hand, nh, disc, nc, rules, i, buf)
        elif CT[c, C_RANGED] == 2:
            hit_enemy(pl, en, enemy_at(en, pl[P_X] + dx, pl[P_Y] + dy), c, base, CT[c, C_HITS] > 0)
        else:
            if CT[c, C_ADV] > 0 and m > 1:
                pl[P_X] += DX[d] * (m - 1); pl[P_Y] += DY[d] * (m - 1)
                moved = True
                for i in range(MAX_E):               # 다가간 순간 내가 범위에 든 적은 밀려나도 공격한다 (실제 기록 2번)
                    if en[i, N_ON] and en[i, N_ARMED] == 0 and en[i, N_INTENT] == 0 and hits_friend(pl, en, grid, strike_kind(en[i]), en[i, N_X], en[i, N_Y], en[i, N_F], buf): en[i, N_ARMED] = 1
                if rules[ADV_COMBO]:
                    pl[P_COMBO] = combo_cap(pl, pl[P_COMBO] - (m - 1))
                m = 1
            cx, cy = pl[P_X] + DX[d] * m, pl[P_Y] + DY[d] * m
            for a in range((1, 2, 3, 4)[area]):
                f = d
                x, y = cx, cy
                if area == 1 or area == 3:           # 앞뒤 또는 네 방향
                    f = (d + (2 * a if area == 1 else a)) % 4
                    x = pl[P_X] + DX[f] * m; y = pl[P_Y] + DY[f] * m
                elif area == 2:
                    s = (0, 1, -1)[a]
                    x += s * DX[(d + 1) % 4]; y += s * DY[(d + 1) % 4]
                i = enemy_at(en, x, y)
                if i < 0 or a > 0 and en[i, N_DOWN]:
                    continue
                ex, ey = en[i, N_X], en[i, N_Y]
                for _ in range(CT[c, C_HITS]):
                    if en[i, N_ON]: hit_enemy(pl, en, i, c, base, True)
                if en[i, N_ON] and en[i, N_DODGE] < 0 and CT[c, C_HITS] == 1: continue
                if CT[c, C_WALL] == 1 or c == THROW or c == THROW_UP: en[i, N_F] = (d + 2) % 4; en[i, N_ARMED] = 2      # wall_takedown과 throw는 적을 나를 보게 돌려세운다 (실제 기록)
                t = CT[c, C_THROW]
                if t and t != 8: throw_enemy(pl, en, grid, i, d, t, buf); moved = moved or t != 5      # human_shield는 내가 움직이지 않아 적이 따라 돌지 않는다 (실제 기록)
                if en[i, N_ON] and CT[c, C_PUSH]:
                    q = CT[c, C_PDIR]
                    if t == 7: f = (d + 2) % 4       # back_slam: 자리를 바꾼 뒤 반대쪽으로 민다
                    elif q == 5: f = pick_dir(pl, en, grid, i, d, 1, buf)       # shove: 좌우 중 하나
                    elif q: f = (f + q) % 4
                    push_enemy(pl, en, grid, i, f, False)
                elif not en[i, N_ON] and CT[c, C_PUSH] and CT[c, C_PDIR] < 5 and (not t or t == 8):      # 맞고 쓰러진 적도 밀리면서 뒤의 적에게 4 피해를 준다 (실제 기록)
                    f = (f + CT[c, C_PDIR]) % 4
                    hurt_enemy(pl, en, enemy_at(en, ex + DX[f], ey + DY[f]), 4, False)
                if t == 8 and open_tile(pl, en, grid, cx, cy):      # rising_knee. 반격은 내가 따라 들어가기 전에 따지므로 밀려난 적은 반격하지 못한다 (실제 기록)
                    strike_back(pl, en, grid)
                    if pl[P_HP] > 0: pl[P_X] = cx; pl[P_Y] = cy; moved = True
                if force == 2 and en[i, N_ON]:
                    en[i, N_F] = face_towards(en[i, N_X], en[i, N_Y], pl[P_X], pl[P_Y], en[i, N_F])
                    force_attack(pl, en, grid, hand, nh, disc, nc, rules, i, buf)
            if CT[c, C_ADV] < 0:                     # flash_kick: 때린 뒤 한 칸 물러난다. 막혔으면 제자리
                x, y = pl[P_X] - DX[d], pl[P_Y] - DY[d]
                if grid[y, x] == FLOOR and not occupied(pl, en, x, y):
                    pl[P_X] = x; pl[P_Y] = y; moved = True
    elif tgt == 2:
        steps = max(1, dist[pl[P_Y] + dy, pl[P_X] + dx]) if dist[pl[P_Y] + dy, pl[P_X] + dx] < 99 else 2
        pl[P_X] += dx; pl[P_Y] += dy
        moved = True
        if not CT[c, C_KEEP] and not pl[P_ST + S_KEEPCOMBO]:
            pl[P_COMBO] = combo_cap(pl, pl[P_COMBO] - min(steps, abs(dx) + abs(dy)))
    if base > 0 or CT[c, C_STUND]:
        use_status(pl, S_MULT); use_status(pl, S_BLEEDONE)
    if force == 3:                                   # dodge: 나를 노리던 적이 바로 공격한다
        for i in range(MAX_E):
            if armed[i]: force_attack(pl, en, grid, hand, nh, disc, nc, rules, i, buf)
    # 콤보, 방어도, 출혈 바꾸기
    if CT[c, C_TOBLK]: gain_block(pl, hand, nh, pl[P_COMBO] * CT[c, C_TOBLK] // 100)
    pl[P_DMOD] += CT[c, C_BOOST] + pl[P_COMBO] * CT[c, C_TODMG] // 100
    if CT[c, C_TOHEAL]: pl[P_HP] = min(pl[P_MHP], pl[P_HP] + pl[P_COMBO] * CT[c, C_TOHEAL] // 100)
    if CT[c, C_CMULT]: pl[P_COMBO] = combo_cap(pl, pl[P_COMBO] * CT[c, C_CMULT])
    if CT[c, C_BTOC]: pl[P_COMBO] = combo_cap(pl, pl[P_COMBO] + blk0 * CT[c, C_BTOC] // 100)
    if CT[c, C_BLEEDM] == 2: pl[P_COMBO] = combo_cap(pl, pl[P_COMBO] + pl[P_BLEED])
    pl[P_BLEED] = max(0, pl[P_BLEED] + CT[c, C_BLEEDS])
    pl[P_BNEXT] += CT[c, C_BNEXT]
    pl[P_COND] += CT[c, C_COND]
    if CT[c, C_CRESET]:
        pl[P_COMBO] = pl[P_H + H_MINC]
    if CT[c, C_CGAIN]: pl[P_COMBO] = combo_cap(pl, pl[P_COMBO] + CT[c, C_CGAIN])
    s = CT[c, C_STAT]
    if s == S_MAXEN: pl[P_MEN] += CT[c, C_SVAL]
    elif s:
        t = CT[c, C_STURN]
        one = s == S_MULT or s == S_FREE or s == S_DUP or s == S_BLEEDONE
        if t == 99 and one: t = max(100, pl[P_ST + s]) + max(1, CT[c, C_SUSE])
        elif t < 99 and pl[P_ST + s] < 99: t += pl[P_ST + s] if s != S_RISE and s != S_MULT else 0
        pl[P_ST + s] = max(t, pl[P_ST + s])
        v = -CT[c, C_SVAL] if s == S_ONDISC and CT[c, C_SUSE] == 2 else CT[c, C_SVAL]
        pl[P_SV + s] = v if s == S_MULT else pl[P_SV + s] + v
    if CT[c, C_DRAW] + CT[c, C_DISC] + CT[c, C_XDRAW] + CT[c, C_ADD] + CT[c, C_RETN]:
        card_piles(pl, hand, nh, draw, nd, disc, nc, c, energy)
        sort_hand(hand, nh)
    if dup and nh[0] < HAND:                         # 다음 카드 복제: 같은 카드를 한 장 더 받는 것으로 본다
        hand[nh[0]] = c; nh[0] += 1
        sort_hand(hand, nh)
    qx, qy = pl[P_PX], pl[P_PY]                # 이번 카드로 밀려난 적의 자리
    if CT[c, C_RANGED]: en[:, N_HIT] = 0
    strike_back(pl, en, grid)
    for i in range(MAX_E): en[i, N_DODGE] = max(0, en[i, N_DODGE])
    order = np.zeros(MAX_E, np.int32); turned = np.zeros(MAX_E, np.int32)
    no = turn_order(en, rules[ORDER_MODE], order)
    if moved:
        for k2 in range(no):
            i = order[k2]
            e = en[i]
            if (CT[c, C_TYPE] == 3 or c == BONUS) and c != EMERGENCY and e[N_ON] and (EX[e[N_T], X_STEP] or e[N_T] == AGENT and e[N_AGE] > 0 and e[N_AGE] % 4 == 0) and e[N_STUN] == 0 and e[N_DOWN] == 0:      # 이동 카드에만 반응하고 emergency_move와 전진 공격에는 가만히 있다 (실제 기록)
                rearm(pl, en, grid, buf)
                if ET[e[N_T], E_RANGED] or e[N_T] == AGENT or e[N_T] == ARMOURED: enemy_move(pl, en, grid, rules, i, dist, np.zeros((GS, GS), np.int32), buf, 2 if e[N_T] == ARMOURED or e[N_T] == AGENT else 1)      # ninja_armoured는 자기 차례처럼 두 칸까지 자리를 다시 잡는다 (실제 기록 9번).
                     # renegade_grunt_ranged는 쏠 수 있는 칸을 다시 찾는다 (실제 기록 4번)
                elif e[N_T] == GBOSS:                # 두 칸까지 움직여 때릴 수 있는 칸을 찾고, 없거나 이미 때릴 수 있으면 제자리에서 돈다 (실제 기록 8번)
                    bx, by = e[N_X], e[N_Y]
                    enemy_move(pl, en, grid, rules, i, dist, np.zeros((GS, GS), np.int32), buf, 2)
                    if not hits_friend(pl, en, grid, strike_kind(e), e[N_X], e[N_Y], e[N_F], buf): e[N_X] = bx; e[N_Y] = by; e[N_F] = face_towards(bx, by, pl[P_X], pl[P_Y], e[N_F])
                else: follow(pl, en, grid, i, dist)
                e[N_ARMED] = 1 if e[N_INTENT] == 0 and hits_friend(pl, en, grid, strike_kind(e), e[N_X], e[N_Y], e[N_F], buf) else 0
            if e[N_ON] and ET[e[N_T], E_TRACK] and e[N_STUN] == 0 and e[N_DOWN] == 0:
                ddx, ddy = pl[P_X] - e[N_X], pl[P_Y] - e[N_Y]
                near = ddx * ddy == 0 and (abs(ddx) + abs(ddy) <= ET[e[N_T], E_RANGE] or e[N_T] == PBOSS) and e[N_T] != BBOSS      # 준비하지 않았으면 돌아서 때릴 수 있을 때만 돈다. 1막 보스는 돌지 않고, 감옥 보스는 일직선이면 돈다 (실제 기록)
                if near if e[N_ARMED] != 1 else ddx * ddy == 0 or DX[e[N_F]] * ddx + DY[e[N_F]] * ddy <= 0:      # 아직 앞쪽에 비껴 있으면 돌지 않는다 (실제 기록 2번)
                    f0 = e[N_F]
                    e[N_F] = face_towards(e[N_X], e[N_Y], pl[P_X], pl[P_Y], e[N_F])
                    turned[i] = e[N_F] != f0
    rearm(pl, en, grid, buf)
    if tgt >= 1 and not CT[c, C_NOAUTO] & 1 and (CT[c, C_TYPE] != 4 or CT[c, C_THROW] == 5 or CT[c, C_NOAUTO] & 4):       # human_shield도 부른다 (실제 기록 4번). 자동 공격(enemy_push): 내가 범위 안에서 움직이거나 공격하면, 또는 다른 적이 범위로 밀려오면 턴당 한 번 (실제 기록)
        for k2 in range(no):
            i = order[k2]
            e = en[i]
            if e[N_ON] and e[N_AUTO] > 0 and not turned[i] and e[N_STUN] == 0 and e[N_DOWN] == 0 and pl[P_HP] > 0:
                hit = hits_friend(pl, en, grid, strike_kind(e), e[N_X], e[N_Y], e[N_F], buf)
                if not hit and qx and enemy_at(en, qx, qy) >= 0:
                    own = qx == e[N_X] and qy == e[N_Y]          # 밀려난 적 자신도 새 범위에 누가 있으면 때린다 (실제 기록)
                    n = area_tiles(pl, en, grid, strike_kind(e), e[N_X], e[N_Y], e[N_F], False, buf)
                    for q in range(n):
                        if own and standing_at(en, buf[q, 0], buf[q, 1]) >= 0 or buf[q, 0] == qx and buf[q, 1] == qy: hit = True
                if not hit and aimed[i] and (pl[P_X] != x0 or pl[P_Y] != y0):      # 나를 겨누던 적은 내가 비켜도 쏜다. 뒤에 있던 다른 적이 대신 맞는다 (실제 기록 2번)
                    n = area_tiles(pl, en, grid, strike_kind(e), e[N_X], e[N_Y], e[N_F], False, buf)
                    for q in range(n):
                        if standing_at(en, buf[q, 0], buf[q, 1]) >= 0: hit = True
                if hit:
                    if e[N_T] != BIGGUY: e[N_AUTO] -= 1      # renegade_big_guy의 자동 공격은 줄지 않는다 (실제 기록: 한 턴에 20씩 두 번)
                    enemy_attack(pl, en, grid, hand, nh, disc, nc, rules, i, buf)
                    rearm(pl, en, grid, buf)


# ---------------------------------------------------------------- 관측
CARD_COLS = np.array([C_COST, C_NEED, C_DMG, C_DPC, C_HITS, C_RANGE, C_ADV, C_PUSH, C_STUN, C_BLOCK, C_ENOW, C_ENEXT, C_CRESET,
                      C_CGAIN, C_MRANGE, C_KEEP, C_AREA, C_WALL, C_CNT, C_EXH, C_RET, C_HEAL, C_TAUNT], np.int32)
CARD_SCALE = np.array([3, 8, 20, 3, 3, 3, 1, 1, 1, 20, 2, 2, 1, 3, 3, 1, 1, 1, 10, 1, 1, 10, 1], np.float32)
# 규격 3.1에서 늘어난 카드 항목. (열, 나눌 값) 또는 (열, "값 목록")이면 값마다 한 칸씩
CARD_MORE = [(C_MINR, 3), (C_RANGED, [1, 2]), (C_PDIR, [1, 2, 3, 5]), (C_THROW, [1, 2, 3, 4, 5, 6, 7, 8]), (C_DOWN, 1), (C_PIERCE, [1, 2]), (C_BLEED, 5),
             (C_SRC, [1, 2, 3, 4]), (C_SRCM, 5), (C_STUND, 20), (C_NEEDT, [1, 2]), (C_HEAVY, 200), (C_WEAK, 3), (C_VULN, 5), (C_KILLE, 3), (C_DRAW, 2),
             (C_DISC, [1, 98, 99]), (C_DRAWEQ, 1), (C_XBLK, 5), (C_XHEAL, 4), (C_XDRAW, 1), (C_TOBLK, 200), (C_TODMG, 100), (C_TOHEAL, 100), (C_BTOC, 50),
             (C_CMULT, 2), (C_BNEXT, 2), (C_DODGE, 1), (C_COND, 2), (C_CC, 3), (C_CSTUN, 2), (C_CBLEED, 5), (C_CDMOD, 2), (C_CKIND, [1, 2, 3, 4]),
             (C_STAT, list(range(1, NST))), (C_SVAL, 5), (C_STURN, 99), (C_SUSE, 2), (C_PASS, [1, 2, 3, 4]), (C_PVAL, 5), (C_ENDT, 1), (C_NOAUTO, [1, 2]),
             (C_ADD, list(range(1, 12))), (C_ADDN, 3), (C_RETN, 3), (C_FORCE, [1, 2, 3, 4]), (C_TDMG, 10), (C_TCOMBO, 8), (C_CDMGSELF, 1), (C_DISCC, 5),
             (C_BLEEDS, 5), (C_BLEEDM, [1, 2]), (C_XHAND, 1), (C_AREA, [2, 3, 4, 5]), (C_WALL, [2, 3]), (C_MKIND, [4, 5]), (C_TYPE, [1, 2, 3, 4, 6])]


def _card_table():
    """카드마다 변하지 않는 관측 항목을 미리 계산한다: (앞 23칸, 뒤에 붙는 칸)"""
    a = CT[:, CARD_COLS] / CARD_SCALE
    a[:, list(CARD_COLS).index(C_AREA)] = CT[:, C_AREA] == 1
    a[:, list(CARD_COLS).index(C_WALL)] = CT[:, C_WALL] > 0
    b = []
    for col, k in CARD_MORE:
        b += [CT[:, col] == v for v in k] if isinstance(k, list) else [np.clip(CT[:, col] / k, -3, 3)]
    return a.astype(np.float32), np.stack(b, 1).astype(np.float32)


CARD_A, CARD_B = _card_table()
F_CTX0, F_EN0, F_CARD0, F_TILE0 = 34, 31, len(CARD_COLS) + 4 + 6, 19      # 규격 3.0의 크기 (옛 모델 변환용)
F_CTX1, F_EN1, F_TILE1 = F_CTX0 + 16 + NST, F_EN0 + 5, F_TILE0 + 5      # 규격 3.1의 크기
F_CTX2, F_EN2, F_TILE2 = F_CTX1 + 2, F_EN1 + 8, F_TILE1 + 2      # 규격 3.2의 크기
H_SCALE = np.array([2, 5, 2, 1, 1, 3, 25, 1, 2, 6, 3, 1, 1, 1, 1], np.float32)
F_CTX = F_CTX2 + 2 + NH
F_EN = F_EN2 + 3
F_CARD = F_CARD0 + CARD_B.shape[1]
F_TILE = F_TILE2 + 1
FAR = 5                              # 플레이어 중심 11x11 지형/위협
F_MAP = (2 * FAR + 1) ** 2 * 2
OBS_DIM = F_CTX + F_MAP + MAX_E * F_EN + HAND * F_CARD + NT * F_TILE


@njit(cache=True)
def threat_map(pl, en, grid, thr, buf):
    """턴이 지금 끝날 때 그 칸에 서 있으면 받을 피해의 합 (방어 전)"""
    thr[:] = 0
    for i in range(MAX_E):
        e = en[i]
        if e[N_ON] and e[N_STUN] == 0 and e[N_DOWN] == 0 and e[N_INTENT] == 0:
            n = area_tiles(pl, en, grid, strike_kind(e), e[N_X], e[N_Y], e[N_F], True, buf)
            d = max(0, enemy_damage(e) + EH[e[N_T]] * pl[P_H + H_TAKE])
            for k in range(n):
                thr[buf[k, 1], buf[k, 0]] += d


@njit(cache=True)
def encode(pl, en, grid, hand, nh, nd, nc, marks, obj, obst, goal, mask, obs, thr, buf):
    """표준 상태 배열 -> 관측 벡터. 실게임 쪽도 배열을 채운 뒤 이 함수를 그대로 부른다."""
    obs[:] = 0
    threat_map(pl, en, grid, thr, buf)
    px, py = pl[P_X], pl[P_Y]
    hp = pl[P_HP]
    o = 0
    v = obs[o:o + F_CTX]
    here = thr[py, px]
    na = alive_count(en)
    v[0] = hp / max(1, pl[P_MHP]); v[1] = hp / 40.0; v[2] = pl[P_BLK] / 20.0; v[3] = pl[P_EN] / 3.0
    v[4] = pl[P_COMBO] / 10.0; v[5] = min(pl[P_TURN], 20) / 10.0; v[6] = pl[P_CNT]; v[7] = pl[P_ENEXT] / 2.0
    v[8] = here / 20.0; v[9] = max(0, here - pl[P_BLK]) / 20.0; v[10] = 1.0 if here - pl[P_BLK] >= hp else 0.0
    v[11] = na / 4.0
    nm = 0
    for m in range(MAX_E):
        nm += marks[m, 0]
    v[12] = nm / 2.0
    v[13] = nd[0] / 15.0; v[14] = nc[0] / 15.0; v[15] = nh[0] / 5.0
    for j in range(6):
        if obj[j] >= 0:
            v[16 + j] = 1.0 if obst[j] == 0 else 0.0     # 아직 진행 중
    if obj[0] >= 0: v[22] = (obj[0] - pl[P_TURN]) / 6.0
    if obj[1] >= 0: v[23] = (obj[1] - pl[P_COMBO]) / 8.0
    if obj[2] >= 0 and obst[2] == 0:
        v[24] = (obj[2] - pl[P_TURN]) / 6.0; v[25] = (goal[0] - px) / 5.0; v[26] = (goal[1] - py) / 5.0
    if pl[P_HHP] > 0:
        v[27] = pl[P_HHP] / 28.0; v[28] = (pl[P_HX] - px) / 5.0; v[29] = (pl[P_HY] - py) / 5.0
        v[30] = thr[pl[P_HY], pl[P_HX]] / 20.0
    if obj[4] >= 0: v[31] = (obj[4] - pl[P_HURT]) / 10.0
    if obj[5] >= 0: v[32] = (obj[5] - pl[P_FF]) / 2.0
    v[33] = pl[P_BOSS]
    w = obs[o + F_CTX0:o + F_CTX1]         # 3.1에서 늘어난 항목
    w[0] = pl[P_DODGE]; w[1] = pl[P_COND] / 2.0; w[2] = pl[P_BLEED] / 5.0; w[3] = (pl[P_DMOD] + hand_passive(hand, nh, 3)) / 5.0
    w[4] = pl[P_CC] / 2.0; w[5] = pl[P_CSTUN]; w[6] = pl[P_CBLEED] / 3.0; w[7] = pl[P_CDMOD]; w[8] = 1.0 if pl[P_CKIND] == 2 or pl[P_CKIND] == 4 else 0.0
    w[9] = pl[P_CDMG] / 10.0 if pl[P_CNT] else 0.0; w[10] = pl[P_BNEXT] / 3.0; w[11] = min(pl[P_RETN], 3) / 3.0
    w[12] = (pl[P_MEN] - 3) / 2.0; w[13] = (pl[P_MCOMBO] - 10) / 5.0; w[14] = (pl[P_MHP] - 40) / 20.0; w[15] = pl[P_MHP] / 40.0 - 1.0
    for s in range(1, NST):
        if pl[P_ST + s]: w[15 + s] = max(-2.0, min(2.0, (pl[P_SV + s] / (200.0 if s == S_MULT else 5.0)) if pl[P_SV + s] else 1.0))
    if obj[6] >= 0:
        v[F_CTX1] = 1.0 if obst[6] == 0 else 0.0; v[F_CTX1 + 1] = (obj[6] - pl[P_VK]) / 2.0
    if obj[7] >= 0: v[F_CTX2] = 1.0 if obst[7] == 0 else 0.0
    for h in range(1, NH): v[F_CTX2 + 2 + h] = pl[P_H + h] / H_SCALE[h]      # H_DMG는 이번 턴 보너스에 이미 들어 있다
    for i in range(MAX_E):
        if en[i, N_ON] and en[i, N_DOWN] and en[i, N_X] == px and en[i, N_Y] == py: v[F_CTX2 + 1] = 1.0      # 쓰러진 적 위에 서 있다
    o += F_CTX
    for dy in range(-FAR, FAR + 1):
        for dx in range(-FAR, FAR + 1):
            x, y = px + dx, py + dy
            if 0 <= x < GS and 0 <= y < GS:
                g = grid[y, x]
                obs[o] = 1.0 if g == FLOOR else (0.5 if g == HALF else (-1.0 if g == VOID else 0.0))
                obs[o + 1] = thr[y, x] / 20.0
            o += 2
    for i in range(MAX_E):
        e = en[i]
        if e[N_ON]:
            v = obs[o:o + F_EN]
            t = e[N_T]
            v[0] = 1.0; v[1] = (e[N_X] - px) / 5.0; v[2] = (e[N_Y] - py) / 5.0
            v[3] = shown_hp(pl, e) / 30.0; v[4] = shown_hp(pl, e) / max(1, pl[P_DEAL] if pl[P_DEAL] and t == AGENT else e[N_MHP]); v[5] = e[N_BLK] / 10.0
            v[6 + e[N_F]] = 1.0
            v[10] = enemy_damage(e) / 15.0; v[11] = min(ET[t, E_RANGE], 5) / 3.0; v[12] = ET[t, E_ADV]; v[13] = ET[t, E_PUSH]
            v[14 + (2 if ET[t, E_SHAPE] == 4 else ET[t, E_SHAPE])] = 1.0
            v[18] = ET[t, E_INJ]; v[19] = e[N_AUTO]; v[20] = 1.0 if e[N_ARMED] == 1 and e[N_STUN] == 0 else 0.0
            v[21] = e[N_STUN]; v[22] = 1.0 if e[N_INTENT] == 1 else 0.0; v[23] = ET[t, E_TRACK]; v[24] = ET[t, E_BOOST]
            v[25] = ET[t, E_RANK] / 2.0; v[26] = ET[t, E_BLK] / 10.0; v[27] = ET[t, E_BLKALL] / 5.0
            n = area_tiles(pl, en, grid, strike_kind(e), e[N_X], e[N_Y], e[N_F], False, buf)
            for k in range(n):
                if buf[k, 0] == px and buf[k, 1] == py:
                    v[28] = 1.0
            v[30] = 1.0 if e[N_INTENT] == 2 else 0.0
            v[29] = (abs(e[N_X] - px) + abs(e[N_Y] - py)) / 5.0
            v[31] = 1.0 if e[N_DOWN] else 0.0; v[32] = e[N_BLEED] / 5.0; v[33] = e[N_DOT] / 10.0; v[34] = e[N_VULN] / 5.0; v[35] = ET[t, E_HEAVY]
            v[36] = EX[t, X_FRONT]; v[37] = (EX[t, X_CNT] + e[N_CNTR]) * e[N_DM] / 1000.0; v[38] = EX[t, X_CPUSH]; v[39] = EX[t, X_STEP]; v[40] = EX[t, X_BLEED] / 4.0
            v[41] = EX[t, X_NOPUSH]; v[42] = EX[t, X_THORN] / 6.0 + EX[t, X_GAIN] / 2.0; v[43] = 1.0 if e[N_INTENT] == 3 else 0.0
            v[F_EN2] = e[N_ISO]; v[F_EN2 + 1] = e[N_DODGE]; v[F_EN2 + 2] = EX[t, X_PIERCE]
        o += F_EN
    for h in range(HAND):
        if h < nh[0]:
            v = obs[o:o + F_CARD]
            c = hand[h]
            q = len(CARD_COLS)
            v[:q] = CARD_A[c]
            v[F_CARD0:] = CARD_B[c]
            v[0] = card_cost(pl, hand, nh, c) / 3.0
            now = base_damage(pl, hand, nh, nd, nc, c, pl[P_COMBO], pl[P_EN])     # 지금 쓰면 들어갈 한 대의 피해
            if CT[c, C_BOOST]: v[2] += CT[c, C_BOOST] / 20.0; now = CT[c, C_BOOST]      # 보너스 카드는 피해 칸에 보너스를 적는다
            elif CT[c, C_DMG] + CT[c, C_DPC] > 0: v[2] += (pl[P_DMOD] + hand_passive(hand, nh, 3)) / 20.0
            v[q] = 1.0
            legal = False
            for k in range(NT):
                if mask[h * NT + k]:
                    legal = True
                    break
            v[q + 1] = 1.0 if legal else 0.0
            v[q + 2] = 1.0 if CT[c, C_TYPE] == 7 else 0.0
            v[q + 3] = now / 20.0
            kind = CT[c, C_MKIND]
            if 0 < kind <= 3: v[q + 3 + kind] = 1.0
            if ARM <= c <= HEMO: v[q + 7 + min(c - ARM, 2)] = 1.0
        o += F_CARD
    for k in range(NT):
        v = obs[o:o + F_TILE]
        dx, dy = OFFS[k, 0], OFFS[k, 1]
        x, y = px + dx, py + dy
        g = WALL
        if 0 < x < GS - 1 and 0 < y < GS - 1:
            g = grid[y, x]
        v[g] = 1.0
        if 0 < x < GS - 1 and 0 < y < GS - 1:
            v[4] = thr[y, x] / 20.0
            v[5] = 1.0 if thr[y, x] - pl[P_BLK] >= hp else 0.0
            i = enemy_at(en, x, y)
            if i >= 0:
                v[6] = 1.0; v[7] = shown_hp(pl, en[i]) / 20.0; v[8] = en[i, N_BLK] / 10.0
                v[9] = enemy_damage(en[i]) / 15.0 if en[i, N_ARMED] == 1 and en[i, N_STUN] == 0 and en[i, N_DOWN] == 0 else 0.0
                v[24] = 1.0 if front_guard(pl, en[i]) or en[i, N_DODGE] > 0 else 0.0; v[F_TILE2] = en[i, N_ISO]
                if en[i, N_STUN] == 0 and en[i, N_DOWN] == 0: v[25] = ((EX[en[i, N_T], X_CNT] + en[i, N_CNTR]) * en[i, N_DM] / 100.0 + EX[en[i, N_T], X_THORN]) / 20.0
                v[19] = 1.0 if en[i, N_DOWN] else 0.0; v[20] = min(en[i, N_STUN], 2)
                if (dx == 0) != (dy == 0):     # 밀었을 때의 결과
                    d = face_towards(0, 0, dx, dy, 0)
                    bx, by = x + DX[d], y + DY[d]
                    bg = grid[by, bx]
                    if bg == VOID: v[10] = 1.0
                    elif bg != FLOOR: v[11] = 1.0
                    elif enemy_at(en, bx, by) >= 0: v[12] = 1.0
                    else: v[13] = 1.0
                    v[14] = 1.0 if next_to_obstacle(grid, x, y, d) else 0.0
            if pl[P_HHP] > 0 and pl[P_HX] == x and pl[P_HY] == y: v[15] = 1.0
            for m in range(MAX_E):
                if marks[m, 0] and marks[m, 1] == x and marks[m, 2] == y: v[16] = 1.0
            if obj[2] >= 0 and obst[2] == 0 and goal[0] == x and goal[1] == y: v[17] = 1.0
            adj = 0
            for d in range(4):
                if enemy_at(en, x + DX[d], y + DY[d]) >= 0: adj += 1
            v[18] = adj / 2.0
        v[21] = (abs(dx) + abs(dy)) / 3.0; v[22] = 1.0 if dx == 0 or dy == 0 else 0.0; v[23] = 1.0 if k == CENTER else 0.0
        o += F_TILE


# ---------------------------------------------------------------- 목표와 보상
R_WIN, R_LOSS, R_OBJ, R_DMG, R_KILL, R_HURT, R_STEP, R_TURN, R_HP = 1.0, -1.0, 0.1, 0.008, 0.08, 0.025, 0.002, 0.03, 1.5      # 생존 우선: 체력은 다음 전투로 이어지므로 가장 비싸고, 턴 하나는 체력 0.5만큼, 부가 목표는 체력 2만큼의 값
R_GOAL = 0.03          # Collect 목표 칸에 한 칸 가까워질 때마다
MAX_TURNS, MAX_STEPS = 25, 200


@njit(cache=True)
def update_objectives(pl, obj, obst, goal, won, over):
    """진행 중인 부가목표의 달성(1)/실패(2)를 갱신하고 달성-실패 수를 돌려준다"""
    r = 0
    for j in range(NO):
        if obj[j] < 0 or obst[j] != 0:
            continue
        s = 0
        if j == 0:
            s = 1 if won and pl[P_TURN] <= obj[0] else (2 if pl[P_TURN] > obj[0] or over else 0)
        elif j == 1:
            s = 1 if pl[P_COMBO] >= obj[1] else (2 if over else 0)
        elif j == 2:
            s = 1 if pl[P_X] == goal[0] and pl[P_Y] == goal[1] or won and pl[P_TURN] <= obj[2] else (2 if over or pl[P_TURN] > obj[2] else 0)
        elif j == 3:
            s = 2 if pl[P_HHP] <= 0 else (1 if won else (2 if over else 0))
        elif j == 4:
            s = 2 if pl[P_HURT] >= obj[4] else (1 if won else (2 if over else 0))
        elif j == 5:
            s = 1 if pl[P_FF] >= obj[5] else (2 if over else 0)
        elif j == 6:
            s = 1 if pl[P_VK] >= obj[6] else (2 if over else 0)
        else:
            s = pl[P_ISO] if pl[P_ISO] else (2 if over else 0)
        obst[j] = s
        if s == 1: r += 1
    return r


@njit(cache=True)
def isolate(pl, en, obj, obst, qn, marks):
    """정보원 표시와 목표의 결과. 다른 적이 (아직 안 나온 적까지) 모두 사라지면 달성, 정보원이 먼저 쓰러지면 실패 (게임 코드)"""
    pl[P_ISO] = 0
    t, wait = -1, False
    for i in range(MAX_E):
        en[i, N_ISO] = 1 if obj[7] >= 0 and obst[7] == 0 and en[i, N_ON] and en[i, N_ORD] == obj[7] else 0
        if en[i, N_ISO]: t = i
        if marks[i, 0] and marks[i, 3] == obj[7] and not marks[i, 4]: wait = True
    if obj[7] < 0 or obst[7]: return
    if t < 0:
        if qn[0] > obj[7] and not wait: pl[P_ISO] = 2
    elif alive_count(en) == 1 and qn[0] >= qn[1] and marks[:, 0].sum() == 0: pl[P_ISO] = 1


# ---------------------------------------------------------------- 한 판 만들기 (표)
def _build_tables():
    names = list(LEVELS)
    lv = np.zeros((len(names), GS, GS), np.int32)
    sp = np.zeros((len(names), GS, GS), np.int32)   # 1 플레이어 시작 2 증원 금지 3 목표 4 인질 시작
    info = np.zeros((len(names), 4), np.int32)
    for i, n in enumerate(names):
        mx, st, rows = LEVELS[n]
        h, w = len(rows), len(rows[0])
        info[i] = (mx, st, w, h)
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                lv[i, y + 1, x + 1] = {"#": WALL, "h": HALF, "v": VOID, "V": VOID}.get(ch, FLOOR)
                sp[i, y + 1, x + 1] = {"p": 1, "n": 2, "o": 3, "s": 4}.get(ch, 0)
    ns = len(SCENARIOS)
    MINI = {"MINIBOSS_A": -1, "MINIBOSS_B": -2}
    eid = lambda s: MINI[s] if s in MINI else ENEMY_ID[s]
    pc = lambda f: int(round(f * 100))
    si = np.full((ns, 5), 0, np.int32)
    fx = np.zeros((ns, 8, 4), np.int32); rn = np.zeros((ns, 6, 4), np.int32); rw = np.zeros((ns, 6), np.float64)
    ob = np.full((ns, NO), -1, np.int32); sl = np.zeros((ns, 8), np.int32)
    for i, s in enumerate(SCENARIOS):
        si[i] = (s["max"], len(s["fixed"]), s["nrand"], len(s["levels"]), s["boss"])
        for j, (n, a, b, m) in enumerate(s["fixed"]): fx[i, j] = (eid(n), pc(a), pc(b), pc(m))
        for j, (n, a, b, w, m) in enumerate(s["rand"]): rn[i, j] = (eid(n), pc(a), pc(b), pc(m)); rw[i, j] = w
        for k, v in s["obj"].items(): ob[i, OBJ_KEYS.index(k)] = v
        for j, n in enumerate(s["levels"]): sl[i, j] = names.index(n)
    return lv, sp, info, si, fx, rn, rw, ob, sl, np.array([s.get("deal", 0) for s in SCENARIOS], np.int32)


T_LV, T_SP, T_LI, T_SI, T_FX, T_RN, T_RW, T_OB, T_SL, T_DEAL = _build_tables()
STARTER = np.array([CARD_ID[n] for n in ("quick_strike push block wall_takedown front_kick quick_block long_strike dash step slip shift "
                                         "finishing_blow quick_kick counter hammerfist").split()], np.int32)
EMERGENCY, BONUS, REDRAW = CARD_ID["emergency_move"], CARD_ID["bonus_move"], CARD_ID["redraw_hand"]
# 자동 공격을 부르는지는 게임 데이터의 TriggersOverwatchAutoAttack을 따른다
for _n in ('emergency_move', 'emergency_move_upgrade', 'bonus_move', 'close_range', 'close_range_upgrade'): CT[CARD_ID[_n], C_NOAUTO] |= 4
for _n in ('dynamic_move', 'dynamic_move_upgrade'): CT[CARD_ID[_n], C_NOAUTO] |= 1
# 시작 덱 6종과 그 덱의 시작 강화 (게임 파일의 값). 강화 -1은 emergency_move, -2는 최대 체력 +8, -3은 전투 중 효과 없음
_decks = [(STARTER, -1),
          ("quick_slash jumping_stab caltrops hidden_blade scratch counter_stab shove shift Jab snap_strike quick_block front_kick ppp_combo puncture swap heavy_strike", H_FREE),
          ("block quick_block counter long_counter dash step slip quick_kick quick_strike jump_kick push counter_gain_attack counter_combo wall_takedown snap_strike", -2),
          ("quick_strike front_kick dash slip roundhouse_kick steel_self counter_surprise_attack Jab wall_jump_punch jumping_back_kick grab hook_kick quick_block "
           "five_forty_kick step", H_DRAW),
          ("throw suplex headbutt human_shield counter_throw quick_block swap wall_takedown guyver_kick roll_throw tackle stomp draw_and_discard option_play dash shoulder_throw", -3),
          ("extra_push_damage human_shield push energy_to_block wall_run_kick quick_kick push_the_limits back_slam exhausting_blow chain_strike dash shift swap "
           "draw_and_discard improvisation counter_gain_energy", H_EN)]
DECKS = np.full((len(_decks), 16), -1, np.int32)
for _i, (_d, _) in enumerate(_decks):
    _d = _d if _i == 0 else [CARD_ID[n] for n in _d.split()]
    DECKS[_i, :len(_d)] = _d
DECK_ENH = np.array([d[1] for d in _decks], np.int32)
DECK_P = np.array([0.45, 0.23, 0.07, 0.07, 0.07, 0.07])      # 나머지 4%는 무작위 카드 15장. 실제로 고른 두 덱을 가장 많이 연습한다
ENH_GOOD = np.array([v for k, v in ENH.items() if k not in ("bonus_move", "fractured_leg", "broken_rib", "fractured_arm", "bleeding")], np.int32)
ENH_BAD = np.array([ENH[k] for k in ("fractured_leg", "broken_rib", "fractured_arm", "bleeding")], np.int32)
UPGRADE = np.array([CARD_ID.get(c[0] + "_upgrade", i) for i, c in enumerate(CARDS)], np.int32)
REWARDS = np.array([i for i, c in enumerate(CARDS) if c[1] != 7 and i != EMERGENCY and i != BONUS and not c[0].startswith("jab_temporary")], np.int32)
MINIBOSS = np.array([[ENEMY_ID[n] for n in r] for r in MINIBOSSES], np.int32)
ACT = np.array([s["act"] for s in SCENARIOS], np.int32)
FIGHTS = np.array([i if s["act"] == 0 else 9 + 9 * (s["act"] - 1) + s["level"] for i, s in enumerate(SCENARIOS)], np.int32)      # 그때까지 얻었을 보상 수의 기준
ACT_NAMES = ["1막 바이커", "2막 감옥", "3막 닌자", "4막 갱스터", "마지막 구역"]
ACT_WEIGHT = [1.0, 1.4, 0.8, 0.6, 0.35]      # 학습할 때 구역마다 판을 나누는 비율. 앞 구역을 못 깨면 뒤 구역에 가지 못한다


@njit(cache=True)
def seed_numba(s):
    np.random.seed(s)


@njit(cache=True)
def reset_one(sc, vary, pl, en, grid, nospawn, hand, nh, draw, nd, disc, nc, queue, qn, marks, obj, obst, rules, goal,
              order, dist, dist2, buf, deck=-1):
    pl[:] = 0; en[:] = 0; marks[:] = 0; queue[:] = 0; nospawn[:] = 0; obst[:] = 0
    # 확인하지 못한 규칙은 판마다 바꾼다
    rules[MOVE_FIRST] = 1; rules[LINE_MOVE] = 1      # 게임 코드로 확인: 이동은 직선만
    rules[NMOVE_CARDS] = 1; rules[ORDER_MODE] = 2
    rules[SLIP_SHIFT_FREE] = 0;      # 게임 코드로 확인
    rules[ADV_COMBO] = 0      # 실제 기록: 콤보 3에서 한 칸 전진한 finishing_blow가 14 피해
    lev = T_SL[sc, np.random.randint(0, T_SI[sc, 3])]
    rot, flip = np.random.randint(0, 4), np.random.randint(0, 2)      # 대칭으로 맵을 늘린다
    npl = 0
    sx = np.zeros(32, np.int32); sy = np.zeros(32, np.int32)
    ngo, nho = 0, 0
    obj[:] = T_OB[sc]
    gx, gy, hx, hy = 0, 0, 0, 0
    for y in range(GS):
        for x in range(GS):
            a, b = x, y
            if flip: a = GS - 1 - a
            for _ in range(rot): a, b = b, GS - 1 - a
            grid[b, a] = T_LV[lev, y, x]
            s = T_SP[lev, y, x]
            if s == 1 and npl < 32: sx[npl] = a; sy[npl] = b; npl += 1
            if s in (1, 2): nospawn[b, a] = 1
            if s == 3:
                ngo += 1
                if np.random.randint(0, ngo) == 0: gx = a; gy = b
            if s == 4:
                nho += 1
                if np.random.randint(0, nho) == 0: hx = a; hy = b
    if npl == 0:                       # 시작 칸이 정해지지 않은 맵: 아무 바닥
        for y in range(GS):
            for x in range(GS):
                if grid[y, x] == FLOOR:
                    npl += 1
                    if np.random.randint(0, npl) == 0: sx[0] = x; sy[0] = y
        npl = 1
    k = np.random.randint(0, npl)
    pl[P_X] = sx[k]; pl[P_Y] = sy[k]
    if obj[2] >= 0 and nho:            # Collect 스테이지에서는 플레이어가 목표 반대편의 s 칸에서 시작한다 (실제 기록과 일치)
        pl[P_X] = hx; pl[P_Y] = hy
    goal[0] = gx; goal[1] = gy
    if ngo == 0: obj[2] = -1
    pl[P_HHP] = 0
    if obj[3] >= 0:
        if nho: pl[P_HX] = hx; pl[P_HY] = hy; pl[P_HHP] = 28
        else: obj[3] = -1
    pl[P_SCEN] = sc; pl[P_BOSS] = T_SI[sc, 4]; pl[P_DEAL] = T_DEAL[sc]
    if pl[P_DEAL]: pl[P_BOSS] = 1
    pl[P_MHP] = 40; pl[P_HP] = 40; pl[P_MEN] = 3; pl[P_MCOMBO] = 10
    # 덱: 기본 덱 + 진행도만큼의 보상 카드
    nd[0] = 0; nc[0] = 0; nh[0] = 0
    pg = FIGHTS[sc]
    if deck < 0:
        deck = 0
        u = np.random.random()
        while deck < len(DECK_P) and u >= DECK_P[deck]: u -= DECK_P[deck]; deck += 1
        if not vary: deck = 0
    for k in range(16 if deck < len(DECK_P) else 15):
        c = DECKS[deck, k] if deck < len(DECK_P) else REWARDS[np.random.randint(0, len(REWARDS))]
        if c >= 0: draw[nd[0]] = c; nd[0] += 1
    first = DECK_ENH[deck] if deck < len(DECK_P) else (-1 if np.random.random() < 0.5 else H_FREE)
    if first >= 0: pl[P_H + first] = 1
    if vary:
        for k in range(nd[0]):                  # 진행할수록 기본 덱도 강화되어 있다
            if np.random.random() < min(0.6, 0.015 * pg): draw[k] = UPGRADE[draw[k]]
        pl[P_MHP] = 40 + 6 * min(3, ACT[sc]) + np.random.randint(0, min(pg, 20) + 1)
        if first == -2: pl[P_MHP] += 8
        for _ in range(np.random.randint(0, ACT[sc] + 2)):      # 진행하며 얻는 강화 (실제 기록: 2막 2개, 3막 4개)
            e = ENH_GOOD[np.random.randint(0, len(ENH_GOOD))]
            if pl[P_H + e[0]] == 0: pl[P_H + e[0]] = e[1]
        if np.random.random() < 0.15: pl[P_H + H_LOSE] = 3      # damage_every_turn: 턴마다 3을 잃는 대신 전투가 끝나면 다 낫는다
        if np.random.random() < 0.06:
            e = ENH_BAD[np.random.randint(0, len(ENH_BAD))]; pl[P_H + e[0]] += e[1]
        if np.random.random() < 0.06: pl[P_MCOMBO] = 15
        if np.random.random() < 0.6:            # 게임에서는 HP가 다음 전투로 이어진다
            pl[P_HP] = int(pl[P_MHP] * (0.1 + 0.9 * np.random.random()))
        if pl[P_H + H_LOSE] >= 3: pl[P_HP] = pl[P_MHP] if np.random.random() < 0.85 else max(12, pl[P_HP])      # 얻은 직후의 첫 전투만 남은 HP로 시작한다
        for _ in range(np.random.randint(ACT[sc] * 4, 2 + pg)):
            if nd[0] < 34:
                draw[nd[0]] = REWARDS[np.random.randint(0, len(REWARDS))]; nd[0] += 1
        for _ in range(np.random.randint(0, 3)):
            if nd[0] > 12:
                r = np.random.randint(0, nd[0]); nd[0] -= 1; draw[r] = draw[nd[0]]
    if first == -1: hand[nh[0]] = EMERGENCY; nh[0] += 1
    if vary and np.random.random() < 0.05: hand[nh[0]] = REDRAW; nh[0] += 1
    # 적 명단: 고정 적 다음에 무작위 적 (실제 로그의 등장 순서와 같다)
    ma = np.random.randint(0, 3); mb = (ma + 1 + np.random.randint(0, 2)) % 3
    q = 0
    for j in range(T_SI[sc, 1]):
        queue[q] = T_FX[sc, j]; q += 1
    for _ in range(T_SI[sc, 2]):
        r = np.random.random() * T_RW[sc].sum(); j = 0
        while j < 5 and r >= T_RW[sc, j]:
            r -= T_RW[sc, j]; j += 1
        queue[q] = T_RN[sc, j]; q += 1
    for j in range(q):
        if queue[j, 0] == -1: queue[j, 0] = MINIBOSS[ACT[sc], ma]
        elif queue[j, 0] == -2: queue[j, 0] = MINIBOSS[ACT[sc], mb]
    start = min(T_LI[lev, 1], q)
    if ACT[sc] == 4:
        if mb == ma or MINIBOSS[4, ma] == MINIBOSS[4, mb]: mb = 1 - ma if ma < 2 else 1
        for j in range(q):
            if T_FX[sc, j, 0] == -2 and j < T_SI[sc, 1]: queue[j, 0] = MINIBOSS[4, mb]
        if pl[P_DEAL] == 0: queue[4] = queue[3]; queue[3] = queue[2]; queue[2] = queue[1]; queue[1] = queue[4]; queue[4] = 0; start = 2      # 마지막 전투: 작은 보스는 2턴과 4턴부터 나온다
    qn[0] = 0; qn[1] = q
    out = np.zeros(2, np.int32)
    for _ in range(start):
        if free_tile(pl, en, grid, nospawn, marks, 1, out):
            add_enemy(en, queue[qn[0], 0], queue[qn[0], 1], queue[qn[0], 2], queue[qn[0], 3], out[0], out[1], qn[0])
            qn[0] += 1
    rules[7] = T_LI[lev, 0]        # 동시에 있을 수 있는 적 수. 로그에서 스테이지 값(MaxEnemies 2)이 아니라 맵 값(3)을 따랐다
    place_marks(pl, en, grid, nospawn, queue, qn, marks, rules[7])
    begin_turn(pl, en, grid, hand, nh, draw, nd, disc, nc, rules, rules[MOVE_FIRST] == 1, order, dist, dist2, buf)


@njit(cache=True)
def shown_hp(pl, e):
    """관측에 적는 적의 체력. 피해를 주는 것이 목표면 이기기까지 남은 피해를 적는다"""
    return max(0, pl[P_DEAL] - e[N_MHP] + e[N_HP]) if pl[P_DEAL] and e[N_T] == AGENT else e[N_HP]


@njit(cache=True)
def agent_alive(en):
    for i in range(MAX_E):
        if en[i, N_ON] and en[i, N_T] == AGENT: return True
    return False


@njit(cache=True)
def dealt(pl, en):
    """요원의 체력을 목표만큼 깎았는가. 방어도에 준 피해는 세지 않는다 (실제 기록)"""
    for i in range(MAX_E):
        if en[i, N_ON] and en[i, N_T] == AGENT: return shown_hp(pl, en[i]) == 0
    return True


@njit(cache=True)
def total_enemy_hp(en):
    s = 0
    for i in range(MAX_E):
        if en[i, N_ON]: s += en[i, N_HP]
    return s


@njit(cache=True)
def step_all(S, acts, weights, vary, obs, mask, rew, done, info, deck=-1):
    """모든 판을 한 행동씩 진행. 끝난 판은 바로 새 판으로 바꾼다.
    info: 끝난 판의 (승리, 스테이지, 달성 목표 수, 전체 목표 수, 남은 HP, 턴, 스텝)"""
    order = np.zeros(MAX_E, np.int32)
    dist = np.zeros((GS, GS), np.int32); dist2 = np.zeros((GS, GS), np.int32)
    thr = np.zeros((GS, GS), np.int32); buf = np.zeros((12, 2), np.int32)
    for n in range(len(acts)):
        pl, en, grid, nos = S.pl[n], S.en[n], S.grid[n], S.nospawn[n]
        hand, nh, draw, nd, disc, nc = S.hand[n], S.nh[n], S.draw[n], S.nd[n], S.disc[n], S.nc[n]
        queue, qn, marks, obj, obst, rules, goal = S.queue[n], S.qn[n], S.marks[n], S.obj[n], S.obst[n], S.rules[n], S.goal[n]
        a = acts[n]
        r = 0.0
        d = False
        fresh = a < 0
        if not fresh:
            hp0, ehp0, ne0 = pl[P_HP], total_enemy_hp(en), alive_count(en)
            hh0 = pl[P_HHP]; turn0 = pl[P_TURN]
            g0 = abs(pl[P_X] - goal[0]) + abs(pl[P_Y] - goal[1])
            pl[P_STEPS] += 1
            if not mask[n, a]: a = END_TURN
            if a == END_TURN:
                # 피해와 증원이 섞이지 않게 처치 수는 적별로 센다
                on0 = en[:, N_ORD].copy() + 1000 * en[:, N_ON]
                h0 = en[:, N_HP].copy()
                end_turn(pl, en, grid, nos, hand, nh, draw, nd, disc, nc, queue, qn, marks, rules, rules[7], order, dist, dist2, buf)
                for i in range(MAX_E):
                    if on0[i] >= 1000:
                        if en[i, N_ON] and en[i, N_ORD] == on0[i] - 1000 and en[i, N_AGE] > 1:
                            r += R_DMG * max(0, h0[i] - en[i, N_HP])
                        else:
                            r += R_DMG * h0[i] + R_KILL
            else:
                bfs(pl, en, grid, pl[P_X], pl[P_Y], dist, False)
                ends = CT[hand[a // NT], C_ENDT]
                play_card(pl, en, grid, hand, nh, draw, nd, disc, nc, rules, a // NT, a % NT, dist, buf)
                if ends and pl[P_HP] > 0:      # 쓰면 턴이 끝나는 카드 (false_surrender, nifty)
                    end_turn(pl, en, grid, nos, hand, nh, draw, nd, disc, nc, queue, qn, marks, rules, rules[7], order, dist, dist2, buf)
                if alive_count(en) < ne0:      # 쓰러뜨린 자리는 그 턴이 끝날 때 바로 채워진다 (실제 로그로 확인)
                    place_marks(pl, en, grid, nos, queue, qn, marks, rules[7])
                r += R_DMG * (ehp0 - total_enemy_hp(en)) + R_KILL * (ne0 - alive_count(en))
            r -= R_HURT * (hp0 - pl[P_HP]) + R_STEP + R_TURN * (pl[P_TURN] - turn0)
            isolate(pl, en, obj, obst, qn, marks)
            nm = 0
            for m in range(MAX_E): nm += marks[m, 0]
            clear = alive_count(en) == 0 and qn[0] >= qn[1] and nm == 0
            if pl[P_BOSS]:
                clear = True
                for i in range(MAX_E):
                    if en[i, N_ON] and ET[en[i, N_T], E_RANK] == 2: clear = False
            if ACT[pl[P_SCEN]] == 4 and not agent_alive(en): clear = True      # 마지막 전투도 요원이 쓰러지면 부하가 남아 있어도 끝난다 (v0.9.9 실제 기록 1번)
            if pl[P_DEAL]: clear = dealt(pl, en)
            won = clear and pl[P_HP] > 0
            lost = pl[P_HP] <= 0 or (hh0 > 0 and pl[P_HHP] <= 0)
            if lost: won = False
            trunc = pl[P_TURN] > MAX_TURNS or pl[P_STEPS] >= MAX_STEPS
            d = won or lost or trunc
            if obj[2] >= 0 and obst[2] == 0:      # Collect가 진행 중이면 목표에 가까워진 만큼
                r += R_GOAL * (g0 - abs(pl[P_X] - goal[0]) - abs(pl[P_Y] - goal[1]))
            r += R_OBJ * update_objectives(pl, obj, obst, goal, won, d)
            if won: r += R_WIN + R_HP * pl[P_HP] / pl[P_MHP]
            elif d: r += R_LOSS
            if d:
                c1, c2 = 0, 0
                for j in range(NO):
                    if obj[j] >= 0:
                        c2 += 1; c1 += obst[j] == 1
                info[n, 0] = won; info[n, 1] = pl[P_SCEN]; info[n, 2] = c1; info[n, 3] = c2
                info[n, 4] = pl[P_HP]; info[n, 5] = pl[P_TURN]; info[n, 6] = pl[P_STEPS]
        rew[n] = r; done[n] = d
        if d or fresh:
            u = np.random.random() * weights.sum(); sc = 0
            while sc < len(weights) - 1 and u >= weights[sc]:
                u -= weights[sc]; sc += 1
            reset_one(sc, vary, pl, en, grid, nos, hand, nh, draw, nd, disc, nc, queue, qn, marks, obj, obst, rules, goal,
                      order, dist, dist2, buf, deck)
        isolate(pl, en, obj, obst, qn, marks)
        fill_mask(pl, en, grid, hand, nh, rules, mask[n], dist)
        encode(pl, en, grid, hand, nh, nd, nc, marks, obj, obst, goal, mask[n], obs[n], thr, buf)


class VecSim:
    """n판을 한꺼번에 돌리는 환경. reset() -> obs, step(acts) -> obs, reward, done, info"""

    def __init__(self, n, seed=0, scenarios=None, vary=True, deck=-1):
        self.n, self.vary, self.deck = n, vary, deck      # deck: DECKS의 번호. -1이면 판마다 고른다
        self.S = new_state(n)
        self.weights = np.zeros(len(SCENARIOS))
        self.weights[list(scenarios) if scenarios is not None else slice(None)] = 1.0
        if scenarios is None:
            for a, w in enumerate(ACT_WEIGHT): self.weights[ACT == a] = w * np.sum(ACT == 0) / np.sum(ACT == a)
        self.obs = np.zeros((n, OBS_DIM), np.float32)
        self.mask = np.zeros((n, N_ACT), np.bool_)
        self.rew = np.zeros(n, np.float32)
        self.done = np.zeros(n, np.bool_)
        self.info = np.zeros((n, 7), np.int32)
        seed_numba(seed)

    def reset(self):
        return self.step(np.full(self.n, -1, np.int64))[0]

    def step(self, acts):
        step_all(self.S, np.asarray(acts, np.int64), self.weights, self.vary, self.obs, self.mask, self.rew, self.done, self.info, self.deck)
        return self.obs, self.rew, self.done, self.info


# ---------------------------------------------------------------- 화면 출력 (확인용)
def render(S, n=0):
    pl, en, grid = S.pl[n], S.en[n], S.grid[n]
    ys, xs = np.where(grid != WALL)
    rows = []
    for y in range(ys.max() + 1, ys.min() - 2, -1):
        row = ""
        for x in range(xs.min() - 1, xs.max() + 2):
            ch = "#.h~"[grid[y, x]]
            i = enemy_at(en, x, y)
            if pl[P_X] == x and pl[P_Y] == y: ch = "@"
            elif pl[P_HHP] > 0 and pl[P_HX] == x and pl[P_HY] == y: ch = "H"
            elif i >= 0: ch = "^>v<"[en[i, N_F]]
            row += ch + " "
        rows.append(row)
    rows.append(f"T{pl[P_TURN]} HP {pl[P_HP]} 방어 {pl[P_BLK]} 기력 {pl[P_EN]} 콤보 {pl[P_COMBO]} 손패 "
                + ", ".join(CARDS[c][0] for c in S.hand[n][:S.nh[n, 0]]))
    for e in en:
        if e[N_ON]:
            rows.append(f"  {ENEMIES[e[N_T]][0]} HP {e[N_HP]} 방어 {e[N_BLK]} 피해 {enemy_damage(e)} {'공격 예정' if e[N_ARMED] == 1 else ''}")
    return "\n".join(rows)


def describe(S, n, a):
    if a == END_TURN: return "턴 종료"
    return f"{CARDS[S.hand[n][a // NT]][0]} -> ({OFFS[a % NT][0]:+d}, {OFFS[a % NT][1]:+d})"
