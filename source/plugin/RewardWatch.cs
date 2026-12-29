// 전투 뒤에 카드나 강화를 고르는 보상 화면을 읽고, AI가 계산한 추천을 돌려받아 보관한다. 고르는 것은 사용자가 한다.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using FITS.UI;

namespace FITS_RLBridge
{
    internal static class RewardWatch
    {
        private const int SearchEvery = 120, MaxErrors = 5;      // 프레임, 번
        private const long ClickGuardMs = 700;
        private static readonly object _gate = new();
        private static ScenarioRewardUISystem _system;
        private static string _key = "", _json = Closed, _advice = "";
        private static int _id, _adviceId = -1, _wait, _errors;
        private static long _lastOpen = -ClickGuardMs, _blockStart;
        private static int _blockedId = -1;
        private const string Closed = "{\"open\":false}";

        // 웹 요청을 받는 스레드에서 불린다. 게임 값은 만지지 않고, 주 스레드가 만들어 둔 글자만 주고받는다.
        internal static string Json { get { lock (_gate) return _json; } }

        internal static bool SetAdvice(int id, string text)
        {
            lock (_gate)
            {
                if (id != _id || _key == "") return false;
                _adviceId = id;
                _advice = text ?? "";
                return true;
            }
        }

        // 보상 화면이 떠 있거나 닫힌 지 얼마 안 되었는지. 이때 지도에서 눌린 클릭은 보상을 고른 클릭이다.
        // 보상 화면 하나에 한 번, 길어야 0.7초만 막는다. 화면이 닫힌 것을 놓쳐도 지도가 계속 막히지 않는다.
        internal static bool BlocksMapClick()
        {
            long now = Environment.TickCount64;
            if (now - _lastOpen >= ClickGuardMs) return false;
            if (_blockedId != _id) { _blockedId = _id; _blockStart = now; }
            return now - _blockStart < ClickGuardMs;
        }

        // 화면에 보여 줄 추천. 보상 화면이 닫혔거나 아직 계산이 끝나지 않았으면 빈 글자.
        internal static string Text { get { lock (_gate) return _key != "" && _adviceId == _id ? _advice : ""; } }

        // 게임의 주 스레드에서 프레임마다 한 번 불린다.
        internal static void Tick(bool fighting)
        {
            if (_errors >= MaxErrors) return;
            try
            {
                var options = fighting ? null : ReadOptions();
                if (options != null) _lastOpen = Environment.TickCount64;
                string key = options == null ? "" : string.Join(",", options.Select(o => $"{o["type"]}:{o["id"]}"));
                if (key == _key) return;
                string json = Closed;
                if (key != "") json = JsonSerializer.Serialize(Describe(options, _id + 1));
                lock (_gate)
                {
                    _key = key;
                    _json = json;
                    if (key != "") _id++;
                }
            }
            catch (Exception e)
            {
                _errors++;
                lock (_gate) { _key = ""; _json = Closed; }
                Plugin.Logger.LogWarning($"보상 화면을 읽지 못했습니다: {e}");
            }
        }

        // 지금 화면에 나와 있는 보상들을 왼쪽부터. 보상 화면이 아니면 null.
        private static List<Dictionary<string, object>> ReadOptions()
        {
            if (_system == null)
            {
                if (_wait-- > 0) return null;
                _wait = SearchEvery;
                _system = UnityEngine.Object.FindObjectOfType<ScenarioRewardUISystem>();
                if (_system == null) return null;
            }
            var screen = _system.scenarioRewardController;
            if (screen == null || !screen.isActiveAndEnabled) return null;
            var datas = screen.currentRewardDatas;
            var buttons = screen.rewardButtons;
            if (datas == null || buttons == null) return null;
            var found = new List<(float x, Dictionary<string, object> option)>();
            for (int i = 0; i < buttons.Length; i++)
            {
                var button = buttons[i];
                if (button == null || !button.gameObject.activeInHierarchy) continue;
                int index = button.dataIndex;
                if (index < 0 || index >= datas.Length) continue;
                var data = datas[index];
                if (data == null || string.IsNullOrEmpty(data.RewardID)) continue;
                found.Add((button.transform.position.x, new Dictionary<string, object> { ["type"] = data.Type.ToString(), ["id"] = data.RewardID }));
            }
            return found.Count == 0 ? null : found.OrderBy(f => f.x).Select(f => f.option).ToList();
        }

        // cards[i]로 읽으면 안 된다. 게임은 카드 한 장을 8바이트로 두는데 C# 쪽 구조체는 6바이트로 잡혀, 세 장에 한 장만 맞게 읽힌다 (v0.9.2 기록).
        private static unsafe int CardHash(Il2CppInterop.Runtime.InteropTypes.Arrays.Il2CppStructArray<FITS.Abilities.CardInstanceData> cards, int i)
            => *(int*)(cards.Pointer + 4 * IntPtr.Size + 8 * i);

        private static Dictionary<string, object> Describe(List<Dictionary<string, object>> options, int id)
        {
            var session = Plugin.SessionSys.CurrentSession;
            var deck = new List<string>();
            var cards = session.DeckCardInstances;
            for (int i = 0; cards != null && i < cards.Length; i++)
            {
                int hash = CardHash(cards, i);
                string name = hash == 0 ? null : Plugin.AbilitySystem?.GetAbilityForHashedId(hash)?.ID;
                if (!string.IsNullOrEmpty(name)) deck.Add(name);
            }
            var owned = new List<string>();
            var names = Plugin.SessionSys.GetAllEnhancements();
            for (int i = 0; names != null && i < names.Length; i++) owned.Add(names[i] ?? "");
            return new Dictionary<string, object>
            {
                ["open"] = true,
                ["id"] = id,
                ["options"] = options,
                ["deck"] = deck,
                ["enhancements"] = owned,
                ["hp"] = session.CurrentHealth,
                ["max_hp"] = session.MaxHealth,
                ["max_energy"] = session.MaxEnergy,
                ["max_combo"] = session.MaxCombo,
                ["level_id"] = Plugin.LastLevelId,
                ["mission"] = session.CurrentMissionIndex
            };
        }
    }
}
