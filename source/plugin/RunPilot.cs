// "끝까지 자동": 전투 밖의 화면(지도, 이벤트, 상점, 의무실, 강화, 제거, 보상)을 읽어 AI에 알려 주고, AI가 고른 단추를 대신 누른다.
// 무엇을 고를지는 파이썬(fits_run.py)이 정한다. 여기서는 게임의 단추가 부르는 함수만 부르므로, 값과 조건은 게임이 그대로 검사한다.
using System;
using System.Collections.Generic;
using System.Text.Json;
using FITS.Abilities;
using FITS.Board;
using FITS.Cameras;
using FITS.Events;
using FITS.Map;
using FITS.PopUps;
using FITS.Scenarios;
using FITS.UI;
using Il2CppInterop.Runtime;

namespace FITS_RLBridge
{
    internal static unsafe class RunPilot
    {
        private const int SearchEvery = 120, ReadEvery = 10, MaxErrors = 8, ArrayHead = 0x20;
        private const long AskedMs = 3000, SettleMs = 700, PressMs = 900, WinScreenMs = 2500, NoCameraMs = 6000, StuckMs = 20000;
        private const string Closed = "{\"on\":false}";
        // CardInstanceData 8바이트, UpgradeData 24바이트, RemoveData 12바이트. 다르면 게임이 바뀐 것이므로 읽지 않는다.
        private const int CardSize = 8, UpgradeSize = 24, RemoveSize = 12;

        private static readonly object _gate = new();
        private static string _json = Closed, _order, _result = "{}";
        // 누르기 전에 잠깐 보여 줄 말. {} 자리에는 화면에 적힌 카드나 능력의 이름이 들어간다.
        private static string _say = "", _name = "";
        private static int _sayMs;
        private static string _shown;          // 보여 주고 있는, 곧 누를 것
        private static long _showEnd;
        private static bool _scrolled;
        private static UISystem.State _shownOn;
        private static int _rev, _orderRev, _errors;
        private static long _asked = -AskedMs, _since, _pressed, _entered;
        private static volatile bool _on;
        private static int _frame, _valid, _wait;
        private static string _key = "", _mapKey = "";
        private static List<object> _nodes;

        private static UISystem _ui;
        private static MapSystem _map;
        private static MapNodeVisualsSystem _visuals;
        private static MapCameraSystem _camera;
        private static CameraSystem _view;
        private static ScenarioDataSystem _scenarios;
        private static EnhancementDataSystem _enhancements;
        private static PopUpSystem _popups;

        internal static bool On => _on;

        internal static void Toggle()
        {
            if (_on) { _on = false; AiRunner.Say("[자동 진행] 껐습니다. 전투는 AI가 계속합니다."); return; }
            _errors = 0;
            if (!AiRunner.On) AiRunner.Toggle();
            _on = AiRunner.On;
            if (_on) AiRunner.Say("[자동 진행] 켰습니다. 길, 이벤트, 상점, 보상을 AI가 고릅니다.");
        }

        // ------------------------------------------------------------------ 웹 요청 스레드. 게임 값은 만지지 않는다.
        internal static string Json { get { lock (_gate) { _asked = Environment.TickCount64; return _json; } } }

        internal static string Order(string rev, string what, string index, string say = "", string name = "", string ms = "0")
        {
            lock (_gate)
            {
                if (!int.TryParse(rev, out int r) || r != _rev) return "{\"ok\":false,\"error\":\"changed\"}";
                if (_order != null || _shown != null) return "{\"ok\":false,\"error\":\"busy\"}";
                _say = say;
                _name = name;
                _sayMs = int.TryParse(ms, out int t) ? Math.Clamp(t, 0, 5000) : 0;
                _order = $"{what}:{(int.TryParse(index, out int i) ? i : -1)}";
                _orderRev = r;
                return "{\"ok\":true}";
            }
        }

        internal static void Stop(string why)
        {
            if (!_on) return;
            _on = false;
            AiRunner.Say($"[자동 진행] 멈췄습니다. {why}");
        }

        // ------------------------------------------------------------------ 게임의 주 스레드
        // 판이 시작되었는지. 게임이 뜨는 동안에도 불리므로 이미 받아 둔 SessionSystem의 글자 하나만 읽는다.
        internal static bool InRun()
        {
            var sys = Plugin.SessionSys;
            if (sys == null || sys.Pointer == IntPtr.Zero) return false;
            bool valid = *(byte*)(sys.Pointer + 64 + 263) != 0;      // CurrentSession.Valid
            _valid = valid ? _valid + 1 : 0;
            return _valid > 120;
        }

        internal static void Tick(bool fighting)
        {
            if (_on && !AiRunner.On) _on = false;
            string order = null;
            bool asked;
            lock (_gate)
            {
                asked = Environment.TickCount64 - _asked < AskedMs;
                if (_order != null) { order = _order; _order = null; }
            }
            if (_shown != null && (!_on || _errors >= MaxErrors || fighting)) Hide();
            if (_errors >= MaxErrors || !_on && !asked) return;
            if (order == null && _shown == null && ++_frame % ReadEvery != 0) return;
            try
            {
                if (!Find()) return;
                if (order != null && _sayMs > 0 && _on && _orderRev == _rev && !Moving && !PopUp()) { Show(order); order = null; }
                if (_shown != null)
                {
                    order = Shown();
                    if (order == null) { if (++_frame % ReadEvery == 0) Read(fighting); return; }
                }
                if (order != null) Do(order);
                if (_on) PressThrough();
                Read(fighting);
                _errors = 0;      // 잇달아 실패할 때만 멈춘다
            }
            catch (Exception e)
            {
                _errors++;
                if (_shown != null) Hide();
                lock (_gate) { _json = Closed; if (order != null) _result = Result(order, false, e.GetType().Name); }
                Plugin.Logger.LogWarning($"RunPilot: {e}");
                if (_errors >= MaxErrors) Stop("게임 화면을 읽지 못했습니다. 여기부터는 직접 골라 주세요.");
            }
        }

        private static bool Find()
        {
            if (_ui != null) return true;
            if (_wait-- > 0) return false;
            _wait = SearchEvery / ReadEvery;
            _ui = Get<UISystem>();
            return _ui != null;
        }

        private static T Get<T>() where T : UnityEngine.Object => UnityEngine.Object.FindObjectOfType<T>();

        private static bool Moving => _ui.CurrentState != _ui._targetState || _ui.UITransitionSystem != null && _ui.UITransitionSystem.transitionState
            || _ui.CurrentState == UISystem.State.Map && !MapInView;

        // 지도 화면이 떠도 카메라는 3초쯤 더 움직인다. 그동안 칸을 고르면 게임(CameraSystem.MoveToBoard)이 전투로 옮겨 가라는 명령을 버려서,
        // 전투는 준비되었는데 화면은 지도에 멈춘다. 사람의 클릭도 카메라가 지도에 도착한 뒤에만 받으므로 똑같이 기다린다.
        private static bool MapInView
        {
            get
            {
                if (_view == null) _view = Get<CameraSystem>();
                return _view == null || _view.CurrentState == CameraSystem.State.Map && _view.TargetState == CameraSystem.State.Map;
            }
        }

        private static bool PopUp()
        {
            _popups ??= Get<PopUpSystem>();
            return _popups != null && _popups.IsPopUpActive();
        }

        // 고를 것이 없고 "계속"만 누르면 되는 화면을 넘긴다. 전투 결과 화면은 파이썬이 결과를 읽을 시간을 준다.
        private static void PressThrough()
        {
            long now = Environment.TickCount64;
            var state = _ui.CurrentState;
            if (Moving || PopUp()) return;
            if (now - _pressed < PressMs) return;
            if (now - _since < (state == UISystem.State.ScenarioComplete ? WinScreenMs : SettleMs)) return;
            switch (state)
            {
                case UISystem.State.Help: _ui.helpUISystem.helpUIController.Input_Next(); break;
                case UISystem.State.Cutscene: _ui.cutsceneUISystem.cutsceneUIController.Continue(); break;
                case UISystem.State.DeckChanged: _ui.deckChangedUISystem.deckChangedUIController.Cancel(); break;
                case UISystem.State.EnhancementsChanged: _ui.enhancementsChangedUISystem.EnhancementsChangedUIController.Cancel(); break;
                case UISystem.State.ScenarioComplete: _ui.scenarioCompleteUISystem.scenarioCompleteController.Continue(); break;
                case UISystem.State.SessionReward: _ui.sessionRewardUISystem.sessionRewardUIController.Continue(); break;
                default: return;
            }
            _pressed = now;
        }

        // ------------------------------------------------------------------ 읽기
        private static void Read(bool fighting)
        {
            var state = _ui.CurrentState;
            var d = new Dictionary<string, object> { ["screen"] = state.ToString() };
            bool moving = Moving, popup = PopUp();
            if (!fighting && !moving) Screen(state, d);
            string body = JsonSerializer.Serialize(d);
            long now = Environment.TickCount64;
            if (body != _key || moving) { _key = body; _since = now; }
            bool map = state == UISystem.State.Map;
            bool ready = _shown == null && !moving && !popup && !fighting && now - _since >= (map && _view == null ? NoCameraMs : SettleMs);
            // 칸을 골랐는데도 지도에 그대로 서 있으면 조용히 기다리지 않고 알린다
            if (!map || !MapInView) _entered = 0;
            else if (_on && _entered != 0 && now - _entered > StuckMs)
            {
                _entered = 0;
                Plugin.Logger.LogWarning($"RunPilot: still on the map after a node, fighting={fighting}, camera={_view?.CurrentState}/{_view?.TargetState}, last={_result}");
                Stop("칸을 골랐는데 게임이 지도에서 넘어가지 않습니다. 게임을 다시 켜서 이어 해 주세요.");
            }
            lock (_gate)
            {
                if (_since == now) _rev++;
                _json = $"{{\"on\":{(_on ? "true" : "false")},\"ready\":{(ready ? "true" : "false")},\"popup\":{(popup ? "true" : "false")},\"rev\":{_rev},\"last\":{_result},\"now\":{body}}}";
            }
        }

        private static void Screen(UISystem.State state, Dictionary<string, object> d)
        {
            switch (state)
            {
                case UISystem.State.Map: Run(d); break;
                case UISystem.State.Shop:
                {
                    Run(d);
                    var cards = new List<object>();
                    var buttons = _ui.shopUISystem.shopUIController.shopCardButtons;
                    for (int i = 0; buttons != null && i < buttons.Length; i++)
                    {
                        var b = buttons[i];
                        if (b == null || !b.gameObject.activeInHierarchy) continue;
                        cards.Add(new Dictionary<string, object> { ["i"] = i, ["id"] = CardName(b.abilityHashedId), ["cost"] = b.GetCost });
                    }
                    d["cards"] = cards;
                    d["remove_cost"] = ShopUISystem.GetRemoveCardCost();
                    d["can_remove"] = (int)ShopUISystem.CanRemoveCard() == 0;
                    break;
                }
                case UISystem.State.Medical:
                {
                    Run(d);
                    var c = _ui.medicalUISystem.medicalUIController;
                    d["slots"] = Slots(c);
                    d["heal_cost"] = c.GetHealthCost();
                    d["heal"] = c.GetHealAmount();
                    d["can_heal"] = c.CanHeal();
                    d["max_cost"] = c.GetMaxHealthCost();
                    d["max"] = c.GetMaxHealthAmount();
                    d["injury_cost"] = c.GetRemoveInjuryCost();
                    d["offers"] = Enhancements(c.enhancementButtons, true);
                    break;
                }
                case UISystem.State.Event:
                {
                    Run(d);
                    var c = _ui.eventUISystem.eventUIController;
                    d["result"] = c.ResultRoot != null && c.ResultRoot.activeInHierarchy;
                    var e = c.eventData;
                    d["id"] = e?.ID;
                    var list = new List<object>();
                    var buttons = c.buttons;
                    for (int i = 0; e?.Decisions != null && i < e.Decisions.Length && i < buttons.Length; i++)
                    {
                        if (buttons[i] == null || !buttons[i].gameObject.activeInHierarchy) continue;
                        var results = new List<object>();
                        var weighted = e.Decisions[i].Results;
                        for (int k = 0; weighted != null && k < weighted.Length; k++)
                        {
                            var parts = new List<object>();
                            var w = weighted[k];
                            for (int m = 0; w.Result != null && m < w.Result.Length; m++)
                                parts.Add(new object[] { (int)w.Result[m].ResultType, w.Result[m].Param, w.Result[m].StringParam ?? "" });
                            results.Add(new Dictionary<string, object> { ["w"] = w.Weight, ["r"] = parts });
                        }
                        list.Add(new Dictionary<string, object> { ["i"] = i, ["results"] = results });
                    }
                    d["decisions"] = list;
                    break;
                }
                case UISystem.State.CardUpgrade:
                {
                    Run(d);
                    var s = _ui.cardUpgradeUISystem;
                    d["focus"] = s.currentState == CardUpgradeUISystem.State.FocusCard;
                    d["turning"] = s.currentState != s.targetState;
                    var cards = new List<object>();
                    if (s.currentState == CardUpgradeUISystem.State.PickCard)
                    {
                        IntPtr data = Items(s.cardUpgradeUIPickerController.Pointer, 136, UpgradeSize, out int count);
                        for (int i = 0; i < count; i++)
                        {
                            byte* p = (byte*)data + i * UpgradeSize;
                            if (p[20] == 0) continue;
                            var from = Card(*(int*)p);
                            cards.Add(new Dictionary<string, object> { ["i"] = i, ["deck"] = *(int*)(p + 16), ["id"] = from?.ID, ["to"] = CardName(*(int*)(p + 8)), ["cost"] = from?.UpgradeCost ?? 0 });
                        }
                    }
                    d["cards"] = cards;
                    break;
                }
                case UISystem.State.CardRemove:
                {
                    Run(d);
                    d["back"] = _ui.cardRemoveUISystem.allowBack;
                    d["cost"] = ShopUISystem.GetRemoveCardCost();
                    var cards = new List<object>();
                    IntPtr data = Items(_ui.cardRemoveUISystem.cardRemoveUIPickerController.Pointer, 152, RemoveSize, out int count);
                    for (int i = 0; i < count; i++)
                    {
                        byte* p = (byte*)data + i * RemoveSize;
                        if (p[8] != 0) cards.Add(new Dictionary<string, object> { ["i"] = *(int*)(p + 4), ["id"] = CardName(*(int*)p) });
                    }
                    d["cards"] = cards;
                    break;
                }
                case UISystem.State.EnhancementRemove:
                    Run(d);
                    d["offers"] = Enhancements(_ui.enhancementRemoveUISystem.enhancementtRemoveUIPickerController.enhancementArray, false);
                    break;
                case UISystem.State.InjuryRemove:
                    Run(d);
                    d["offers"] = Enhancements(_ui.injuryRemoveUISystem.injurytRemoveUIPickerController.enhancementArray, false);
                    break;
                case UISystem.State.AddCard:
                {
                    Run(d);
                    var cards = new List<object>();
                    var buttons = _ui.addCardUISystem.addCardUIController.addCardButtons;
                    for (int i = 0; buttons != null && i < buttons.Length; i++)
                        if (buttons[i] != null && buttons[i].gameObject.activeInHierarchy)
                            cards.Add(new Dictionary<string, object> { ["i"] = i, ["id"] = CardName(buttons[i].abilityHashedId) });
                    d["cards"] = cards;
                    break;
                }
                case UISystem.State.ScenarioReward:
                {
                    Run(d);
                    var c = _ui.scenarioRewardUISystem.scenarioRewardController;
                    d["clash"] = c._clashPanelRoot != null && c._clashPanelRoot.activeInHierarchy;
                    d["clash_id"] = _ui.scenarioRewardUISystem._clashEnhancementIdToAdd ?? "";
                    d["skip"] = c.skipButton != null && c.skipButton.activeInHierarchy;
                    var list = new List<object>();
                    var datas = c.currentRewardDatas;
                    var buttons = c.rewardButtons;
                    for (int i = 0; datas != null && buttons != null && i < buttons.Length; i++)
                    {
                        var b = buttons[i];
                        if (b == null || !b.gameObject.activeInHierarchy || b.dataIndex < 0 || b.dataIndex >= datas.Length) continue;
                        var r = datas[b.dataIndex];
                        if (r == null || string.IsNullOrEmpty(r.RewardID)) continue;
                        bool card = r.Type == ScenarioRewardController.RewardData.RewardType.Card;
                        list.Add(new Dictionary<string, object> { ["i"] = b.dataIndex, ["type"] = r.Type.ToString(), ["id"] = r.RewardID, ["clash"] = card ? "" : Clash(r.RewardID) });
                    }
                    d["options"] = list;
                    break;
                }
                case UISystem.State.MissionSelect:
                {
                    var s = _ui.missionSelectUISystem;
                    d["missions"] = Missions();
                    var list = new List<object>();
                    var buttons = s.missionSelectController.buttons;
                    var gangs = s.GangArray;
                    for (int i = 0; buttons != null && gangs != null && i < buttons.Length && i < gangs.Length; i++)
                        if (buttons[i] != null && buttons[i].gameObject.activeInHierarchy)
                            list.Add(new Dictionary<string, object> { ["i"] = i, ["gang"] = gangs[i].ToString(), ["locked"] = buttons[i].missionLocked });
                    d["options"] = list;
                    break;
                }
            }
        }

        private static Ability Card(int hash) => hash == 0 ? null : Plugin.AbilitySystem?.GetAbilityForHashedId(hash);
        private static string CardName(int hash) => Card(hash)?.ID;

        // 객체 안 offset에 있는 배열의 첫 칸 주소와 칸 수. 칸 크기가 알던 것과 다르면 읽지 않는다.
        private static IntPtr Items(IntPtr owner, int offset, int size, out int count)
        {
            count = 0;
            IntPtr array = *(IntPtr*)(owner + offset);
            if (array == IntPtr.Zero) return IntPtr.Zero;
            int real = IL2CPP.il2cpp_array_element_size(IL2CPP.il2cpp_object_get_class(array));
            if (real != size) throw new InvalidOperationException($"array item {real}, expected {size}");
            count = (int)IL2CPP.il2cpp_array_length(array);
            return array + ArrayHead;
        }

        private static string Clash(string id)
        {
            if (!Plugin.SessionSys.HasClashingEnhancement(id, out int hash) || hash == 0) return "";
            _enhancements ??= Get<EnhancementDataSystem>();
            return _enhancements?.GetEnhancement(hash)?.ID ?? "";
        }

        private static List<object> Enhancements(Il2CppInterop.Runtime.InteropTypes.Arrays.Il2CppReferenceArray<EnhancementButton> buttons, bool price)
        {
            var list = new List<object>();
            for (int i = 0; buttons != null && i < buttons.Length; i++)
            {
                var b = buttons[i];
                if (b == null || !b.gameObject.activeInHierarchy) continue;
                string id = b.enhancementData?.ID;
                if (string.IsNullOrEmpty(id)) continue;
                var one = new Dictionary<string, object> { ["i"] = i, ["id"] = id };
                if (price) { one["cost"] = b.GetCost(); one["clash"] = Clash(id); }
                list.Add(one);
            }
            return list;
        }

        private static List<object> Missions()
        {
            var list = new List<object>();
            var missions = Plugin.SessionSys.CurrentSession.Missions;
            for (int i = 0; missions != null && i < missions.Length; i++)
            {
                var m = missions[i];
                list.Add(new Dictionary<string, object> { ["gang"] = m.PrimaryGang.ToString(), ["second"] = m.SecondaryGang.ToString(), ["done"] = m.Completed });
            }
            return list;
        }

        // 덱, 돈, 체력, 강화와 지도
        private static void Run(Dictionary<string, object> d)
        {
            var sys = Plugin.SessionSys;
            var s = sys.CurrentSession;
            var deck = new List<string>();
            IntPtr cards = Items(sys.Pointer, 64 + 24, CardSize, out int count);      // CurrentSession.DeckCardInstances
            var costs = new List<int>();
            for (int i = 0; i < count; i++)
            {
                var card = Card(*(int*)(cards + i * CardSize));
                if (card == null) continue;
                deck.Add(card.ID ?? "");
                costs.Add(card.UpgradeCost);
            }
            var owned = new List<string>();
            var names = sys.GetAllEnhancements();
            for (int i = 0; names != null && i < names.Length; i++) if (!string.IsNullOrEmpty(names[i])) owned.Add(names[i]);
            d["deck"] = deck;
            d["upgrade_costs"] = costs;
            d["enhancements"] = owned;
            d["max_enhancements"] = sys.GetMaxEnhancements;
            d["hp"] = s.CurrentHealth;
            d["max_hp"] = sys.GetPlayerMaxHealth();      // 강철 몸(steel_body)이 더해진 값
            d["max_energy"] = s.MaxEnergy;
            d["max_combo"] = s.MaxCombo;
            d["money"] = s.EncryptedCurrency?.GetValue() ?? s.Currency;
            d["discount"] = s.CurrentDiscount;
            d["upgrade_times"] = s.CurrentUpgradeMultiplier;
            d["free_upgrade"] = s.FreeUpgradeCount;
            d["free_remove"] = s.FreeCardRemoveCount;
            d["min_cards"] = s.MinimumCardsInDeck;
            d["here"] = s.LastNodeIndex;
            d["missions"] = Missions();
            d["mission"] = s.CurrentMissionIndex;
            _map ??= Get<MapSystem>();
            _visuals ??= Get<MapNodeVisualsSystem>();
            if (_map == null || _visuals == null || _map.IsGenerating) { d["nodes"] = null; return; }
            d["nodes"] = Nodes(s.CurrentMissionIndex, s.Missions);
            var states = new List<int>();
            var visuals = _visuals.MapNodes;
            for (int i = 0; visuals != null && i < visuals.Length && i < _nodes.Count; i++) states.Add(visuals[i] == null ? -1 : (int)visuals[i].GetState());
            d["states"] = states;
        }

        // 지도는 막마다 한 번만 읽는다. 상점의 물건, 의무실의 강화, 이벤트의 종류는 들어가기 전에는 보이지 않으므로 넘기지 않는다.
        private static List<object> Nodes(int mission, Il2CppInterop.Runtime.InteropTypes.Arrays.Il2CppReferenceArray<FITS.Session.SessionSystem.Session.MissionData> missions)
        {
            var nodes = _map.CurrentMapData.MapNodes;
            int count = nodes?.Length ?? 0;
            string key = $"{mission}/{count}/{(count > 0 ? nodes[0].ID : 0)}/{_map.CurrentMapData.Seed}";
            if (key == _mapKey && _nodes != null) return _nodes;
            _scenarios ??= Get<ScenarioDataSystem>();
            var collection = _scenarios != null && missions != null && mission >= 0 && mission < missions.Length
                ? _scenarios.GetScenarioCollection(missions[mission].ScenarioCollectionHashedID) : null;
            var list = new List<object>();
            for (int i = 0; i < count; i++)
            {
                var n = nodes[i];
                var one = new Dictionary<string, object> { ["i"] = i, ["type"] = n.Type.ToString(), ["level"] = n.Difficulty, ["column"] = n.Column, ["row"] = n.Row };
                var next = new List<int>();
                for (int k = 0; n.Next != null && k < n.Next.Length; k++) next.Add(n.Next[k]);
                one["next"] = next;
                if (n.Type == MapData.MapNode.NodeType.Scenario)
                {
                    try { Scenario(one, n.ContainsScenarioData ? n.GeneratedScenarioData : collection?.GetScenario(n.Difficulty, n.ScenarioLookupIndex)); }
                    catch (Exception e) { Plugin.Logger.LogWarning($"RunPilot scenario {i}: {e.Message}"); }
                }
                list.Add(one);
            }
            _mapKey = key;
            return _nodes = list;
        }

        private static void Scenario(Dictionary<string, object> one, ScenarioData s)
        {
            if (s == null) return;
            var levels = new List<string>();
            for (int k = 0; s.LevelEntries != null && k < s.LevelEntries.Length; k++) levels.Add(s.LevelEntries[k].LevelID ?? "");
            var enemies = new List<string>();
            for (int k = 0; s.EnemySpawns != null && k < s.EnemySpawns.Length; k++) enemies.Add(s.EnemySpawns[k].EntityID ?? "");
            for (int k = 0; s.RandomEnemies != null && k < s.RandomEnemies.Length; k++) enemies.Add(s.RandomEnemies[k].EntityID ?? "");
            var goals = new List<object>();
            for (int k = 0; s.Objectives != null && k < s.Objectives.Length; k++)
            {
                var o = s.Objectives[k];
                var rewards = new List<object>();
                for (int m = 0; o.Rewards != null && m < o.Rewards.Length; m++) rewards.Add(new object[] { o.Rewards[m].RewardType.ToString(), o.Rewards[m].Param });
                goals.Add(new Dictionary<string, object> { ["type"] = o.Type.ToString(), ["priority"] = o.Priority.ToString(), ["param"] = o.Param, ["rewards"] = rewards });
            }
            one["scenario"] = s.ID;
            one["levels"] = levels;
            one["enemies"] = enemies;
            one["goals"] = goals;
            one["money"] = s.CurrencyReward;
        }

        // ------------------------------------------------------------------ 누르기
        private static string Result(string order, bool ok, string why) => JsonSerializer.Serialize(new Dictionary<string, object> { ["order"] = order, ["ok"] = ok, ["why"] = why });

        private static void Do(string order)
        {
            string why = "";
            int cut = order.LastIndexOf(':');
            if (!_on) why = "off";
            else if (_orderRev != _rev || Moving || PopUp()) why = "changed";
            else why = Press(order[..cut], int.Parse(order[(cut + 1)..]));
            lock (_gate) _result = Result(order, why == "", why);
            _since = _pressed = Environment.TickCount64;
            _key = "";      // 같은 화면이 그대로 남아도 새로 확인하게 한다
        }

        private static string Press(string what, int i)
        {
            switch ($"{_ui.CurrentState}.{what}")
            {
                case "Map.node":
                    _camera ??= Get<MapCameraSystem>();
                    _map.HighlightNodeIndex(i);
                    var got = _map.SelectNode(i);
                    if ((int)got != 1) return got.ToString();
                    _camera?.ResetCamera(-1);
                    _entered = Environment.TickCount64;
                    return "";
                case "Shop.buy": _ui.shopUISystem.shopUIController.shopCardButtons[i].Selected(); return "";
                case "Shop.remove": _ui.shopUISystem.shopUIController.RemoveCardButtonPressed(); return "";
                case "Shop.upgrade": _ui.shopUISystem.shopUIController.UpgradeCards(); return "";
                case "Shop.leave": _ui.shopUISystem.shopUIController.Cancel(); return "";
                case "Medical.heal": _ui.medicalUISystem.medicalUIController.HealButtonPressed(); return "";
                case "Medical.max": _ui.medicalUISystem.medicalUIController.MaxHealthButtonPressed(); return "";
                case "Medical.injury": _ui.medicalUISystem.medicalUIController.RemoveInjuryButtonPressed(); return "";
                case "Medical.buy": _ui.medicalUISystem.medicalUIController.enhancementButtons[i].ButtonPressed(); return "";
                case "Medical.leave": _ui.medicalUISystem.medicalUIController.Cancel(); return "";
                case "Event.choose": _ui.eventUISystem.eventUIController.ButtonSelected(i); return "";
                case "Event.leave": _ui.eventUISystem.eventUIController.Continue(); return "";
                case "CardUpgrade.pick":
                {
                    IntPtr picker = _ui.cardUpgradeUISystem.cardUpgradeUIPickerController.Pointer;
                    IntPtr data = Items(picker, 136, UpgradeSize, out int count);
                    if (i < 0 || i >= count || ((byte*)data)[i * UpgradeSize + 20] == 0) return "no card";
                    // 고르는 화면은 프레임마다 마우스를 다시 읽어 Output을 덮어쓴다. 그래서 값만 적어 두면 사라진다.
                    // 카드를 눌렀을 때 게임(CardUpgradeUISystem.UpdateSystem)이 이어서 하는 일을 그대로 한다.
                    byte* card = (byte*)data + i * UpgradeSize;
                    Buffer.MemoryCopy(card, (byte*)picker + 172, UpgradeSize, UpgradeSize);      // Output.UpgradeDataToShow
                    _ui.cardUpgradeUISystem.cardUpgradeFocusUIController.SetupForUpgradeData(*(CardUpgradePickerUIController.UpgradeData*)card);
                    ((byte*)picker)[172 + 20] = 0;      // 이미 처리한 선택
                    _ui.cardUpgradeUISystem.SetState(CardUpgradeUISystem.State.FocusCard);
                    return "";
                }
                case "CardUpgrade.confirm": _ui.cardUpgradeUISystem.cardUpgradeFocusUIController.Upgrade(); return "";
                case "CardUpgrade.back": _ui.cardUpgradeUISystem.cardUpgradeFocusUIController.Back(); return "";
                case "CardUpgrade.leave": _ui.cardUpgradeUISystem.cardUpgradeUIPickerController.Cancel(); return "";
                case "CardRemove.pick":
                {
                    IntPtr picker = _ui.cardRemoveUISystem.cardRemoveUIPickerController.Pointer;
                    if (CardSlot(picker, i) < 0) return "no card";
                    *(int*)(picker + 176) = i;       // Output.CardDeckIndexToRemove
                    _ui.cardRemoveUISystem.RemoveCard();      // 값을 치르고, 덱에서 빼고, 화면을 닫는다
                    *(int*)(picker + 176) = -1;
                    return "";
                }
                case "CardRemove.leave": _ui.cardRemoveUISystem.cardRemoveUIPickerController.Cancel(); return "";
                case "EnhancementRemove.pick":
                {
                    var c = _ui.enhancementRemoveUISystem.enhancementtRemoveUIPickerController;
                    string id = c.enhancementArray[i].enhancementData?.ID;
                    if (string.IsNullOrEmpty(id)) return "no enhancement";
                    c.OnEnhancementSelected(id, i);
                    _ui.enhancementRemoveUISystem.RemoveEnhancement();
                    c.OnEnhancementSelected("", i);
                    return "";
                }
                case "InjuryRemove.pick":
                {
                    var c = _ui.injuryRemoveUISystem.injurytRemoveUIPickerController;
                    string id = c.enhancementArray[i].enhancementData?.ID;
                    if (string.IsNullOrEmpty(id)) return "no injury";
                    c.OnEnhancementSelected(id, i);
                    _ui.injuryRemoveUISystem.RemoveEnhancement();
                    c.OnEnhancementSelected("", i);
                    return "";
                }
                case "InjuryRemove.leave": _ui.injuryRemoveUISystem.injurytRemoveUIPickerController.Cancel(); return "";
                case "AddCard.pick": _ui.addCardUISystem.addCardUIController.addCardButtons[i].Selected(); return "";
                case "AddCard.leave": _ui.addCardUISystem.addCardUIController.Cancel(); return "";
                case "ScenarioReward.pick": _ui.scenarioRewardUISystem.SelectedReward(_ui.scenarioRewardUISystem.scenarioRewardController.currentRewardDatas[i]); return "";
                case "ScenarioReward.leave": _ui.scenarioRewardUISystem.scenarioRewardController.SkipButton(); return "";
                case "ScenarioReward.yes": _ui.scenarioRewardUISystem.scenarioRewardController.ConfirmClashButton(); return "";
                case "ScenarioReward.no": _ui.scenarioRewardUISystem.scenarioRewardController.CancelClashButton(); return "";
                case "MissionSelect.pick": _ui.missionSelectUISystem.missionSelectController.buttons[i].ButtonPressed(); return "";
            }
            return "unknown";
        }

        // 덱의 deck번째 카드가 제거 화면의 몇 번째 칸에 있는지
        private static int CardSlot(IntPtr picker, int deck)
        {
            IntPtr data = Items(picker, 152, RemoveSize, out int count);
            for (int k = 0; k < count; k++)
            {
                byte* p = (byte*)data + k * RemoveSize;
                if (p[8] != 0 && *(int*)(p + 4) == deck) return k;
            }
            return -1;
        }

        // 의무실의 능력 칸이 기록에 늘 비어 있어, 실제로 없는 것인지 못 읽는 것인지 가리기 위해 남기는 값
        private static List<object> Slots(MedicalUIController c)
        {
            var list = new List<object>();
            var node = _map?.CurrentMapData?.MapNodes;
            int here = Plugin.SessionSys.CurrentSession.LastNodeIndex;
            var sold = node != null && here >= 0 && here < node.Length ? node[here].MedicalEnhancementsLookupIndexes : null;
            for (int k = 0; sold != null && k < sold.Length; k++) list.Add(sold[k]);
            var buttons = c.enhancementButtons;
            for (int k = 0; buttons != null && k < buttons.Length; k++) list.Add(buttons[k] == null ? "none" : buttons[k].gameObject.activeSelf ? "on" : "off");
            return list;
        }

        // ------------------------------------------------------------------ 누르기 전에 무엇을 고르는지 보여 주기
        private static void Show(string order)
        {
            _shown = order;
            _shownOn = _ui.CurrentState;
            _showEnd = Environment.TickCount64 + _sayMs;
            _scrolled = false;
            string title = "";
            try { title = Title(Target(order)); } catch (Exception e) { Plugin.Logger.LogWarning($"RunPilot title {order}: {e.Message}"); }
            string text = _say.Replace("{}", string.IsNullOrWhiteSpace(title) ? _name : System.Text.RegularExpressions.Regex.Replace(title, "<[^>]*>|\\s+", m => m.Value[0] == '<' ? "" : " ").Trim());
            Overlay.Pick(text, _sayMs >= 1000);
        }

        private static void Hide()
        {
            _shown = null;
            Overlay.Pick(null);
        }

        // 보여 주는 시간이 끝나면 누를 것을, 아직이면 null을 돌려준다. 화면이 바뀌면 그만둔다.
        private static string Shown()
        {
            if (_ui.CurrentState != _shownOn) { Hide(); return null; }
            if (Environment.TickCount64 >= _showEnd) { string order = _shown; Hide(); return order; }
            try { Overlay.Frame(Around(Target(_shown))); }
            catch (Exception e)
            {
                Overlay.Frame(null);      // 테두리를 못 그려도 고르는 일은 그대로 한다
                if (!_scrolled) Plugin.Logger.LogWarning($"RunPilot frame {_shown}: {e}");
                _scrolled = true;
            }
            return null;
        }

        // 곧 누를 것의 게임 화면 속 물체. 없으면 null.
        private static UnityEngine.Component Target(string order)
        {
            int cut = order.LastIndexOf(':'), i = int.Parse(order[(cut + 1)..]);
            switch ($"{_ui.CurrentState}.{order[..cut]}")
            {
                case "Map.node": return _visuals.MapNodes[i];
                case "Shop.buy": return _ui.shopUISystem.shopUIController.shopCardButtons[i].Card;
                case "Shop.remove": return _ui.shopUISystem.shopUIController.removeCardButton;
                case "Medical.heal": return _ui.medicalUISystem.medicalUIController.healButton;
                case "Medical.max": return _ui.medicalUISystem.medicalUIController.maxHealthButton;
                case "Medical.injury": return _ui.medicalUISystem.medicalUIController.removeInjuryButton;
                case "Medical.buy": return _ui.medicalUISystem.medicalUIController.enhancementButtons[i];
                case "Event.choose": return _ui.eventUISystem.eventUIController.buttons[i];
                case "CardUpgrade.pick": return _ui.cardUpgradeUISystem.cardUpgradeUIPickerController.cardArray[i].UpgradeCardButton.Card;
                case "CardUpgrade.confirm": return _ui.cardUpgradeUISystem.cardUpgradeFocusUIController.upgradeCard;
                case "CardRemove.pick":
                {
                    var c = _ui.cardRemoveUISystem.cardRemoveUIPickerController;
                    int k = CardSlot(c.Pointer, i);
                    return k < 0 ? null : c.cardArray[k].Card;
                }
                case "EnhancementRemove.pick": return _ui.enhancementRemoveUISystem.enhancementtRemoveUIPickerController.enhancementArray[i];
                case "InjuryRemove.pick": return _ui.injuryRemoveUISystem.injurytRemoveUIPickerController.enhancementArray[i];
                case "AddCard.pick": return _ui.addCardUISystem.addCardUIController.addCardButtons[i].Card;
                case "ScenarioReward.pick":
                {
                    var buttons = _ui.scenarioRewardUISystem.scenarioRewardController.rewardButtons;
                    for (int k = 0; k < buttons.Length; k++)
                        if (buttons[k] != null && buttons[k].gameObject.activeInHierarchy && buttons[k].dataIndex == i) return buttons[k];
                    return null;
                }
                case "ScenarioReward.leave": return _ui.scenarioRewardUISystem.scenarioRewardController.skipButton?.transform;
                case "MissionSelect.pick": return _ui.missionSelectUISystem.missionSelectController.buttons[i];
            }
            return null;
        }

        // 게임 화면에 적힌 이름 (한글 패치가 있으면 한글)
        private static string Title(UnityEngine.Component c)
        {
            if (c == null) return "";
            var card = c.TryCast<Card>();
            if (card != null) return card.cardTitle?.text;
            var enhancement = c.TryCast<EnhancementButton>();
            if (enhancement != null) return enhancement.enhancementTitle?.text;
            var mission = c.TryCast<MissionSelectButton>();
            return mission != null ? mission.NameText?.text : "";
        }

        // 물체를 둘러싸는 화면 좌표의 네모 (왼쪽 아래가 0, 0)
        private static UnityEngine.Rect? Around(UnityEngine.Component c)
        {
            if (c == null || !c.gameObject.activeInHierarchy) return null;
            float k = UnityEngine.Screen.height / 1080f;
            if (c.TryCast<MapNode>() != null)
            {
                var camera = _view?.GameCamera ?? UnityEngine.Camera.main;
                if (camera == null) return null;
                var p = camera.WorldToScreenPoint(c.transform.position);
                return new UnityEngine.Rect(p.x - 95 * k, p.y - 80 * k, 190 * k, 160 * k);
            }
            var rect = c.TryCast<Card>()?.RectTransform ?? c.TryCast<EnhancementButton>()?.RectTransform ?? c.TryCast<MissionSelectButton>()?.extendedCollider ?? c.transform.TryCast<UnityEngine.RectTransform>();
            if (rect == null) return null;
            var parent = c.GetComponentInParent(Il2CppType.Of<UnityEngine.Canvas>())?.TryCast<UnityEngine.Canvas>()?.rootCanvas;
            var view = parent == null || parent.renderMode == UnityEngine.RenderMode.ScreenSpaceOverlay ? null : parent.worldCamera ?? UnityEngine.Camera.main;
            var r = rect.rect;
            float left = float.MaxValue, bottom = float.MaxValue, right = float.MinValue, top = float.MinValue;
            for (int n = 0; n < 4; n++)
            {
                var p = rect.TransformPoint(new UnityEngine.Vector3(r.x + ((n & 1) == 0 ? 0 : r.width), r.y + ((n & 2) == 0 ? 0 : r.height), 0));
                if (view != null) p = view.WorldToScreenPoint(p);
                left = Math.Min(left, p.x); right = Math.Max(right, p.x); bottom = Math.Min(bottom, p.y); top = Math.Max(top, p.y);
            }
            // 카드가 많아 화면 밖에 있으면 한 번 끌어온다
            if ((bottom + top) / 2 < 0 || (bottom + top) / 2 > UnityEngine.Screen.height)
            {
                if (!_scrolled) Scroll(rect);
                _scrolled = true;
                return null;
            }
            float w = Math.Max(right - left, 60 * k), h = Math.Max(top - bottom, 40 * k), pad = 8 * k;
            return new UnityEngine.Rect((left + right - w) / 2 - pad, (bottom + top - h) / 2 - pad, w + 2 * pad, h + 2 * pad);
        }

        private static void Scroll(UnityEngine.RectTransform card)
        {
            if (_ui.CurrentState == UISystem.State.CardUpgrade) _ui.cardUpgradeUISystem.cardUpgradeUIPickerController.ScrollReposition(card);
            else if (_ui.CurrentState == UISystem.State.CardRemove) _ui.cardRemoveUISystem.cardRemoveUIPickerController.ScrollReposition(card);
        }
    }
}
