import json
import urllib.request

BASE = "http://127.0.0.1:8765"

def call(path):
    with urllib.request.urlopen(BASE + path, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))

def main():
    print("========================================")
    print(" FITS v0.4 학습 보조 도구 (싱글플레이 전용)")
    print("========================================")
    while True:
        print("\n[h] 풀피 회복 | [w] 현재 전투 즉시 승리(다음 스테이지) | [r] 현재 전투 리셋 | [s] 상태 보기 | [q] 종료")
        cmd = input("> ").strip().lower()
        try:
            if cmd == "q":
                break
            elif cmd == "h":
                print("요청:", call("/dev/heal"))
            elif cmd == "w":
                print("요청:", call("/dev/win"))
            elif cmd == "r":
                print("요청:", call("/action/reset"))
            elif cmd == "s":
                st = call("/state")
                print(f"상태: {st.get('status')} | 맵: {st.get('level_id')} | 턴: {st.get('turn')} | 적: {st.get('enemy_count')}명")
                for e in st.get("entities", []):
                    if e.get("playable_type") == "PlayerControlled":
                        print(f"  플레이어 HP: {e['hp']}/{e['max_hp']} | 에너지: {e['energy']}/{e['max_energy']}")
        except Exception as ex:
            print(f"[오류] 게임이 켜져 있는지 확인하세요: {ex}")

if __name__ == "__main__":
    main()
