using System;
using System.Reflection;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Net;
using System.Text;
using System.Text.Json;
using System.Threading;
using BepInEx;
using BepInEx.Logging;
using BepInEx.Unity.IL2CPP;
using FITS.Abilities;
using FITS.Actions;
using FITS.Board;
using FITS.Entities;
using FITS.Interaction;
using FITS.Session;
using FITS.UI;
using HarmonyLib;
using Il2CppInterop.Runtime.InteropTypes.Arrays;
using GameAction = FITS.Actions.Action;

namespace FITS_RLBridge
{
    internal class PendingCommand
    {
        public string Type;
        public int Slot;
        public int Tile;
        public int EntryId = -1;
        public int X;
        public int Y;
        public bool HasSecond;
        public int X2;
        public int Y2;
        public float Scale;
    }

    internal class HandCardInfo
    {
        public int EntryId;
        public int HandIndex;
        public int HashedId;
        public Ability Ability;
    }

    [BepInPlugin("com.fits.rlbridge", "FITS RL Bridge", "0.9.9")]
    public class Plugin : BasePlugin
    {
        internal static ManualLogSource Logger;
        private static volatile string _latestStateJson = "{\"status\":\"waiting_for_combat\"}";
        private static volatile string _lastCommandResult = "{\"ok\":true,\"message\":\"idle\"}";
        private static long _lastUpdateTick = 0;
        private static volatile float _targetTimeScale = 1f;

        internal static TileInteractionSystem TileSystem;
        internal static GameUISystem UISystem;
        internal static ScenarioCompleteUISystem ScenarioCompleteUI;
        internal static ScenarioFailedUISystem ScenarioFailedUI;
        internal static SessionSystem SessionSys;
        internal static volatile string LastOutcome = "none";
        internal static AbilityDataSystem AbilitySystem;
        internal static BoardSystem BoardSys;
        internal static string LastLevelId = "";
        private static List<Dictionary<string, object>> _lastObjectives = new();

        private static readonly ConcurrentQueue<PendingCommand> _commandQueue = new();
        private static HttpListener _listener;
        private static Thread _serverThread;

        public override void Load()
        {
            Logger = Log;
            Logger.LogInfo("FITS RL Bridge v0.9.9 loading...");

            var harmony = new Harmony("com.fits.rlbridge");
            harmony.PatchAll(typeof(BoardSystemPatch));
            harmony.PatchAll(typeof(TileSystemPatch));
            harmony.PatchAll(typeof(AbilitySystemPatch));
            harmony.PatchAll(typeof(GameUISystemPatch));
            harmony.PatchAll(typeof(ScenarioCompleteUISystemPatch));
            harmony.PatchAll(typeof(ScenarioFailedUISystemPatch));
            harmony.PatchAll(typeof(SessionSystemPatch));
            harmony.PatchAll(typeof(OutcomeHooksPatch));
            try { harmony.PatchAll(typeof(MapSelectPatch)); }
            catch (Exception ex) { Logger.LogWarning($"Map click guard unavailable: {ex.Message}"); }
            try { harmony.PatchAll(typeof(TileObjectiveVisualsPatch)); }
            catch (Exception ex) { Logger.LogWarning($"Collect objective fix unavailable: {ex.Message}"); }
            try { harmony.PatchAll(typeof(ObjectiveHooksPatch)); }
            catch (Exception ex) { Logger.LogWarning($"Objective hooks unavailable: {ex.Message}"); }

            StartHttpServer();
            Logger.LogInfo("FITS RL Bridge v0.9.9 ready on http://127.0.0.1:8765/");
        }

        private static void StartHttpServer()
        {
            try
            {
                _listener = new HttpListener();
                _listener.Prefixes.Add("http://127.0.0.1:8765/");
                _listener.Start();

                _serverThread = new Thread(ServerLoop) { IsBackground = true };
                _serverThread.Start();
            }
            catch (Exception ex)
            {
                Logger.LogError($"Failed to start HTTP server: {ex.Message}");
            }
        }

        private static void ServerLoop()
        {
            while (_listener != null && _listener.IsListening)
            {
                try
                {
                    var ctx = _listener.GetContext();
                    string path = ctx.Request.Url?.AbsolutePath?.ToLowerInvariant() ?? "/";
                    var q = ctx.Request.QueryString;
                    string responseBody;

                    if (path == "/speed")
                    {
                        if (float.TryParse(q["scale"], out float scale) && scale >= 0.1f && scale <= 20f)
                        {
                            _commandQueue.Enqueue(new PendingCommand { Type = "speed", Scale = scale });
                            responseBody = $"{{\"ok\":true,\"queued\":\"speed\",\"scale\":{scale}}}";
                        }
                        else
                        {
                            responseBody = "{\"ok\":false,\"error\":\"Use /speed?scale=1 to 20\"}";
                        }
                    }
                    else if (path == "/control")
                    {
                        // play_v3.py --follow asks here whether the in-game button is on.
                        if (q["ready"] == "1") AiRunner.Ready = true;
                        if (q["on"] == "0" && AiRunner.On) AiRunner.Off("AI가 꺼졌습니다.");
                        if (q["pilot"] == "0") RunPilot.Stop(q["why"] ?? "");
                        long age = Environment.TickCount64 - _lastUpdateTick;
                        responseBody = $"{{\"ok\":true,\"on\":{(AiRunner.On ? "true" : "false")},\"pilot\":{(RunPilot.On ? "true" : "false")},\"age_ms\":{age}}}";
                    }
                    else if (path == "/action/end_turn")
                    {
                        _commandQueue.Enqueue(new PendingCommand { Type = "end_turn" });
                        responseBody = "{\"ok\":true,\"queued\":\"end_turn\"}";
                    }
                    else if (path == "/action/next_turn")
                    {
                        _commandQueue.Enqueue(new PendingCommand { Type = "next_turn" });
                        responseBody = "{\"ok\":true,\"queued\":\"next_turn\"}";
                    }
                    else if (path == "/action/play" && q["entry"] != null)
                    {
                        // v3: the card is named by its entry id and the target by tile coordinates.
                        if (int.TryParse(q["entry"], out int entry) && int.TryParse(q["x"], out int x) && int.TryParse(q["y"], out int y) && entry >= 0)
                        {
                            _lastCommandResult = "{\"ok\":true,\"message\":\"queued\"}";
                            // Optional: where to throw, push or turn the enemy (see "targets2" in /state).
                            bool second = int.TryParse(q["x2"], out int x2) & int.TryParse(q["y2"], out int y2);
                            _commandQueue.Enqueue(new PendingCommand { Type = "play", EntryId = entry, X = x, Y = y, HasSecond = second, X2 = x2, Y2 = y2 });
                            responseBody = $"{{\"ok\":true,\"queued\":\"play\",\"entry\":{entry},\"x\":{x},\"y\":{y}}}";
                        }
                        else
                        {
                            responseBody = "{\"ok\":false,\"error\":\"Use /action/play?entry=ID&x=X&y=Y\"}";
                        }
                    }
                    else if (path == "/action/play")
                    {
                        int.TryParse(q["slot"], out int slot);
                        int.TryParse(q["tile"], out int tile);
                        _commandQueue.Enqueue(new PendingCommand { Type = "play", Slot = slot, Tile = tile });
                        responseBody = $"{{\"ok\":true,\"queued\":\"play\",\"slot\":{slot},\"tile\":{tile}}}";
                    }
                    else if (path == "/action/reset")
                    {
                        _commandQueue.Enqueue(new PendingCommand { Type = "reset" });
                        responseBody = "{\"ok\":true,\"queued\":\"reset\"}";
                    }
                    else if (path == "/dev/heal")
                    {
                        _commandQueue.Enqueue(new PendingCommand { Type = "heal" });
                        responseBody = "{\"ok\":true,\"queued\":\"heal\"}";
                    }
                    else if (path == "/dev/win")
                    {
                        _commandQueue.Enqueue(new PendingCommand { Type = "win" });
                        responseBody = "{\"ok\":true,\"queued\":\"win\"}";
                    }
                    else if (path == "/reward")
                    {
                        responseBody = RewardWatch.Json;      // the reward screen: offered cards, current deck
                    }
                    else if (path == "/reward/advice" && int.TryParse(q["id"], out int rewardId))
                    {
                        responseBody = RewardWatch.SetAdvice(rewardId, q["text"]) ? "{\"ok\":true}" : "{\"ok\":false,\"error\":\"closed\"}";
                    }
                    else if (path == "/pilot")
                    {
                        responseBody = RunPilot.Json;         // the screen outside fights: map, event, shop, ...
                    }
                    else if (path == "/pilot/act")
                    {
                        responseBody = RunPilot.Order(q["rev"], q["do"] ?? "", q["i"], q["text"] ?? "", q["name"] ?? "", q["ms"]);
                    }
                    else if (path == "/last_result")
                    {
                        responseBody = _lastCommandResult;
                    }
                    else
                    {
                        responseBody = _latestStateJson;
                    }

                    byte[] buf = Encoding.UTF8.GetBytes(responseBody);
                    ctx.Response.ContentType = "application/json; charset=utf-8";
                    ctx.Response.ContentLength64 = buf.Length;
                    ctx.Response.OutputStream.Write(buf, 0, buf.Length);
                    ctx.Response.OutputStream.Close();
                }
                catch
                {
                }
            }
        }

        private static List<HandCardInfo> ReadHandSafely(EntityAbilityData ea)
        {
            var list = new List<HandCardInfo>();
            if (ea == null || ea.Valid == 0 || AbilitySystem == null) return list;

            var seen = new HashSet<int>();
            int maxId = Math.Min(Math.Max(ea.HighestEntryId + 1, 30), 200);
            for (int cid = 0; cid <= maxId; cid++)
            {
                try
                {
                    var entry = ea.GetCardFromHand(cid);
                    if (entry.HashedID == 0 || !seen.Add(entry.ID)) continue;
                    var ab = AbilitySystem.GetAbilityForHashedId(entry.HashedID);
                    if (ab == null) continue;
                    list.Add(new HandCardInfo
                    {
                        EntryId = entry.ID,
                        HandIndex = entry.HandIndex,
                        HashedId = entry.HashedID,
                        Ability = ab
                    });
                }
                catch
                {
                }
            }

            list.Sort((a, b) => a.HandIndex.CompareTo(b.HandIndex));
            return list;
        }

        private static void ProcessCommands(BoardSystem boardSystem)
        {
            while (_commandQueue.TryDequeue(out var cmd))
            {
                try
                {
                    if (cmd.Type == "speed")
                    {
                        _targetTimeScale = cmd.Scale;
                        UnityEngine.Time.timeScale = _targetTimeScale;
                        _lastCommandResult = $"{{\"ok\":true,\"action\":\"speed\",\"scale\":{cmd.Scale}}}";
                        continue;
                    }

                    if (cmd.Type == "reset")
                    {
                        _pickCards = false;
                        _fightActive = false;
                        _boardGoneTick = 0;
                        _resetTick = Environment.TickCount64;
                        LastOutcome = "none";
                        try { ScenarioCompleteUI?.SetEnabled(false); } catch (Exception ex) { Logger.LogWarning($"Hide ScenarioCompleteUI warning: {ex.Message}"); }
                        try { ScenarioFailedUI?.SetEnabled(false); } catch (Exception ex) { Logger.LogWarning($"Hide ScenarioFailedUI warning: {ex.Message}"); }
                        if (SessionSys != null)
                        {
                            try
                            {
                                SessionSys.RestartBoard();
                                try { UISystem?.SetEnabled(true); } catch (Exception) { }
                                _lastCommandResult = "{\"ok\":true,\"action\":\"reset\",\"via\":\"SessionSystem.RestartBoard\"}";
                                continue;
                            }
                            catch (Exception ex)
                            {
                                Logger.LogWarning($"SessionSystem.RestartBoard warning: {ex.Message}");
                            }
                        }
                        try { UISystem?.SetEnabled(true); } catch (Exception) { }
                        if (boardSystem != null && boardSystem.CurrentBoard != null && boardSystem.CurrentBoard.Valid)
                        {
                            boardSystem.ReinitialiseCurrentBoard();
                            _lastCommandResult = "{\"ok\":true,\"action\":\"reset\",\"via\":\"ReinitialiseCurrentBoard\"}";
                        }
                        else
                        {
                            _lastCommandResult = "{\"ok\":false,\"error\":\"not_in_combat\"}";
                        }
                        continue;
                    }

                    var board = boardSystem?.CurrentBoard;
                    if (board == null || !board.Valid)
                    {
                        _lastCommandResult = "{\"ok\":false,\"error\":\"not_in_combat\"}";
                        continue;
                    }

                    if (cmd.Type == "win")
                    {
                        boardSystem.DebugCompleteBoard(true);
                        _lastCommandResult = "{\"ok\":true,\"action\":\"win\"}";
                        continue;
                    }

                    int playerIdx = board.GetPlayerEntityIndex();
                    var entities = board.Entities;
                    if (entities == null || playerIdx < 0 || playerIdx >= entities.Length)
                    {
                        _lastCommandResult = "{\"ok\":false,\"error\":\"player_not_found\"}";
                        continue;
                    }

                    if (cmd.Type == "heal")
                    {
                        var pe = entities[playerIdx];
                        pe.Health = pe.MaxHealth;
                        pe.Stun = 0;
                        pe.Bleeding = 0;
                        entities[playerIdx] = pe;
                        _lastCommandResult = $"{{\"ok\":true,\"action\":\"heal\",\"hp\":{pe.Health}}}";
                        continue;
                    }

                    var actionSys = TileSystem?.actionSystem;
                    if (actionSys == null)
                    {
                        _lastCommandResult = "{\"ok\":false,\"error\":\"action_system_unavailable\"}";
                        continue;
                    }

                    if (cmd.Type == "end_turn")
                    {
                        string via;
                        if (UISystem != null)
                        {
                            UISystem.Action_SkipTurn();
                            via = "Action_SkipTurn";
                        }
                        else
                        {
                            boardSystem.BeginNextTurn();
                            via = "BeginNextTurn";
                        }
                        _lastCommandResult = $"{{\"ok\":true,\"action\":\"end_turn\",\"via\":\"{via}\"}}";
                    }
                    else if (cmd.Type == "next_turn")
                    {
                        boardSystem.BeginNextTurn();
                        _lastCommandResult = "{\"ok\":true,\"action\":\"next_turn\",\"via\":\"BeginNextTurn\"}";
                    }
                    else if (cmd.Type == "play")
                    {
                        var ea = board.EntityAbilities != null && playerIdx < board.EntityAbilities.Length
                            ? board.EntityAbilities[playerIdx]
                            : null;

                        var hand = ReadHandSafely(ea);
                        bool byEntry = cmd.EntryId >= 0;
                        if (byEntry)
                        {
                            cmd.Slot = hand.FindIndex(c => c.EntryId == cmd.EntryId);
                            cmd.Tile = FindTile(board, cmd.X, cmd.Y);
                        }
                        if (cmd.Slot < 0 || cmd.Slot >= hand.Count)
                        {
                            _lastCommandResult = $"{{\"ok\":false,\"error\":\"invalid_slot\",\"slot\":{cmd.Slot},\"hand_count\":{hand.Count}}}";
                            continue;
                        }

                        var card = hand[cmd.Slot];
                        if (board.Tiles == null || cmd.Tile < 0 || cmd.Tile >= board.Tiles.Length)
                        {
                            _lastCommandResult = JsonSerializer.Serialize(new Dictionary<string, object>
                            {
                                ["ok"] = false,
                                ["error"] = "invalid_target",
                                ["reason"] = "tile_out_of_bounds",
                                ["card"] = card.Ability.ID ?? "",
                                ["tile"] = cmd.Tile
                            });
                            continue;
                        }
                        if (byEntry
                            ? !ReadLegalTiles(board, playerIdx, card.Ability, card.EntryId).Contains(cmd.Tile)
                            : !CanTarget(board, playerIdx, card.Ability, cmd.Tile))
                        {
                            _lastCommandResult = JsonSerializer.Serialize(new Dictionary<string, object>
                            {
                                ["ok"] = false,
                                ["error"] = "invalid_target",
                                ["reason"] = "not_in_ability_targets",
                                ["card"] = card.Ability.ID ?? "",
                                ["tile"] = cmd.Tile
                            });
                            continue;
                        }
                        if (!byEntry && IsMoveCard(card.Ability) && entities != null)
                        {
                            bool occupied = false;
                            for (int ei = 0; ei < entities.Length; ei++)
                            {
                                var ent = entities[ei];
                                if (ent.Valid != 0 && ent.Health > 0 && ent.TileIndex == cmd.Tile)
                                {
                                    occupied = true;
                                    break;
                                }
                            }
                            if (occupied)
                            {
                                _lastCommandResult = JsonSerializer.Serialize(new Dictionary<string, object>
                                {
                                    ["ok"] = false,
                                    ["error"] = "invalid_target",
                                    ["reason"] = "movement_onto_occupied_tile",
                                    ["card"] = card.Ability.ID ?? "",
                                    ["tile"] = cmd.Tile
                                });
                                continue;
                            }
                        }

                        var pBefore = entities[playerIdx];
                        int eCost = ReadEnergyCost(board, playerIdx, card.Ability, card.EntryId);
                        int cCost = ReadComboThreshold(board, playerIdx, card.Ability, card.EntryId);
                        if (pBefore.Energy < eCost || pBefore.Combo < cCost)
                        {
                            _lastCommandResult = JsonSerializer.Serialize(new Dictionary<string, object>
                            {
                                ["ok"] = false,
                                ["error"] = "insufficient_resource",
                                ["card"] = card.Ability.ID ?? "",
                                ["energy"] = pBefore.Energy,
                                ["cost"] = eCost
                            });
                            continue;
                        }

                        var targets = BuildInputs(board, playerIdx, card.Ability, cmd.Tile, cmd.HasSecond ? FindTile(board, cmd.X2, cmd.Y2) : -1);
                        if (targets == null)
                        {
                            _lastCommandResult = JsonSerializer.Serialize(new Dictionary<string, object>
                            {
                                ["ok"] = false,
                                ["error"] = "invalid_target",
                                ["reason"] = "second_target",
                                ["card"] = card.Ability.ID ?? "",
                                ["tile"] = cmd.Tile
                            });
                            continue;
                        }

                        // Same order as the game's own input handling: select, start, finish.
                        // StartAbility predicts the result on the board passed as simBoard and applies
                        // it to the live board when the actions finish, so simBoard must be a deep copy.
                        // Energy, combo and stats are handled by the game and must not be touched here.
                        bool selected = false;
                        try
                        {
                            boardSystem.SelectEntityAbilityFromID(playerIdx, card.EntryId);
                            selected = boardSystem.CurrentBoard.EntityAbilities[playerIdx].SelectedHandID == card.EntryId;
                        }
                        catch (Exception ex) { Logger.LogWarning($"Card select warning: {ex.Message}"); }

                        try
                        {
                            var simBoard = new BoardSystem.Board();
                            board.Clone(ref simBoard, false);
                            actionSys.StartAbility(playerIdx, card.Ability, targets, ref simBoard, null, false, default);
                        }
                        catch
                        {
                            boardSystem.SelectEntityAbilityFromID(playerIdx, -1);
                            throw;
                        }

                        _pickCards = true;
                        _picks = 0;
                        _playTick = Environment.TickCount64;

                        // Discards or exhausts the selected card and clears the selection.
                        bool discarded = selected;
                        try { boardSystem.EntityUsedSelectedAbility(playerIdx, card.Ability, false); }
                        catch (Exception ex)
                        {
                            discarded = false;
                            Logger.LogWarning($"EntityUsedSelectedAbility warning: {ex.Message}");
                        }

                        if (!selected)
                        {
                            Logger.LogWarning($"Card {card.Ability.ID} was not selected by the game, discarding it directly.");
                            try
                            {
                                if (Convert.ToInt32(card.Ability.ExhaustOnPlay) != 0)
                                    ea.RemoveCardFromHandForCardID(card.EntryId, false);
                                else
                                    ea.DiscardCardFromHandForCardID(playerIdx, card.EntryId, false, true);
                                discarded = true;
                            }
                            catch (Exception ex) { Logger.LogWarning($"Discard warning: {ex.Message}"); }
                        }

                        _lastCommandResult = JsonSerializer.Serialize(new Dictionary<string, object>
                        {
                            ["ok"] = true,
                            ["action"] = "play",
                            ["card"] = card.Ability.ID ?? "",
                            ["slot"] = cmd.Slot,
                            ["tile"] = cmd.Tile,
                            ["discarded"] = discarded,
                            ["energy_cost"] = eCost
                        });
                    }
                }
                catch (Exception ex)
                {
                    _lastCommandResult = JsonSerializer.Serialize(new Dictionary<string, object>
                    {
                        ["ok"] = false,
                        ["error"] = ex.Message
                    });
                    Logger.LogError($"Command error ({cmd.Type}): {ex}");
                }
            }
        }

        private static List<Dictionary<string, object>> ReadObjectivesSafely(BoardSystem.Board board)
        {
            var list = new List<Dictionary<string, object>>();
            if (board == null) return list;
            try
            {
                var objectives = board.Objectives;
                if (objectives == null) return list;
                for (int i = 0; i < objectives.Length; i++)
                {
                    var o = objectives[i];
                    if (o == null || !o.Valid) continue;
                    var item = new Dictionary<string, object>
                    {
                        ["type"] = o.ObjectiveType.ToString(),
                        ["priority"] = o.ObjectivePriority.ToString(),
                        ["state"] = o.ObjectiveState.ToString(),
                        ["param"] = o.Param
                    };
                    var tiles = board.Tiles;
                    if (o.ObjectiveType == ObjectiveData.ObjectiveTypeEnum.Collect
                        && tiles != null && o.ObjectiveTileIndex >= 0 && o.ObjectiveTileIndex < tiles.Length)
                    {
                        item["x"] = tiles[o.ObjectiveTileIndex].X;
                        item["y"] = tiles[o.ObjectiveTileIndex].Y;
                    }
                    list.Add(item);
                }
            }
            catch (Exception ex)
            {
                Logger.LogWarning($"ReadObjectives warning: {ex.Message}");
            }
            return list;
        }

        // The board is gone (not_in_combat) by the time the client sees the end of a
        // fight, so keep the last known objectives and report them in that state too.
        internal static void SnapshotObjectives(BoardSystem boardSystem)
        {
            try
            {
                var board = boardSystem?.CurrentBoard;
                if (board == null || !board.Valid) return;
                var objectives = ReadObjectivesSafely(board);
                if (objectives.Count > 0) _lastObjectives = objectives;
            }
            catch (Exception ex)
            {
                Logger.LogWarning($"SnapshotObjectives warning: {ex.Message}");
            }
        }

        internal static bool HasLivingPlayer(BoardSystem.Board board)
        {
            var entities = board.Entities;
            for (int i = 0; entities != null && i < entities.Length; i++)
            {
                var e = entities[i];
                if (e.Valid != 0 && e.PlayableType == EntityData.EntityPlayableType.PlayerControlled && e.Health > 0) return true;
            }
            return false;
        }

        internal static void ClearObjectives() => _lastObjectives = new List<Dictionary<string, object>>();

        private static bool IsMoveCard(Ability ability)
        {
            string id = (ability.ID ?? "").ToLowerInvariant();
            return ability.CardType.ToString().ToLowerInvariant().Contains("move")
                || id.Contains("move")
                || id.Contains("dash")
                || id.Contains("shift")
                || id.Contains("slip")
                || id.Contains("step");
        }

        // ActionsContainTargetIndex accepts any tile for environment attacks (wall_takedown).
        // The game itself only offers adjacent enemies that stand next to a wall or object.
        // Playing the card elsewhere wastes energy or throws in DirectionToTile.
        private static bool CanTarget(BoardSystem.Board board, int playerIdx, Ability ability, int tile)
        {
            if (!ability.ActionsContainTargetIndex(board, playerIdx, tile)) return false;
            var actions = ability.ActionDatas;
            if (actions == null) return true;
            for (int i = 0; i < actions.Length; i++)
            {
                var environment = actions[i]?.TryCast<UseEnvironmentActionData>();
                if (environment == null) continue;
                var valid = environment.GetTargetTilesForAllDirections(board, playerIdx, true);
                bool found = false;
                for (int k = 0; valid != null && k < valid.Length; k++) found |= valid[k] == tile;
                if (!found) return false;
            }
            return true;
        }

        // Enemy tiles this card can be played on, or null when it could not be checked.
        private static List<int> ReadEnemyTargets(BoardSystem.Board board, int playerIdx, Ability ability)
        {
            try
            {
                var targets = new List<int>();
                if (IsMoveCard(ability)) return targets; // enemy tiles are occupied
                var entities = board.Entities;
                for (int i = 0; i < entities.Length; i++)
                {
                    var e = entities[i];
                    if (e.Valid == 0 || e.Faction != EntityData.EntityFaction.Enemies || e.Health <= 0 || e.TileIndex < 0) continue;
                    if (CanTarget(board, playerIdx, ability, e.TileIndex)) targets.Add(e.TileIndex);
                }
                return targets;
            }
            catch
            {
                return null;
            }
        }

        // ---- State for simulator v3 (SPEC.md section 3) ------------------------------
        private static readonly string[] FacingNames = { "North", "East", "South", "West" };
        private static readonly HashSet<string> _warned = new();
        private static EntityDefinitionSystem _definitions;

        // A value that cannot be read must not break /state, so each one falls back on its
        // own and the reason is logged once.
        private static T Read<T>(string what, Func<T> read, T fallback)
        {
            try { return read(); }
            catch (Exception ex)
            {
                if (_warned.Add(what)) Logger.LogWarning($"v3 state: cannot read {what}: {ex.Message}");
                return fallback;
            }
        }

        private static int FindTile(BoardSystem.Board board, int x, int y)
        {
            var tiles = board.Tiles;
            for (int i = 0; tiles != null && i < tiles.Length; i++)
            {
                var t = tiles[i];
                if (t.X == x && t.Y == y) return i;
            }
            return -1;
        }

        private static List<int[]> ToCoordinates(BoardSystem.Board board, List<int> tileIndexes)
        {
            var list = new List<int[]>();
            var tiles = board.Tiles;
            foreach (int i in tileIndexes)
            {
                if (tiles == null || i < 0 || i >= tiles.Length) continue;
                var t = tiles[i];
                list.Add(new[] { t.X, t.Y });
            }
            return list;
        }

        // 0 wall, 1 floor, 2 half obstacle, 3 deadly fall; indexed y * width + x.
        private static int[] ReadTerrain(BoardSystem.Board board, int width, int height)
        {
            var grid = new int[width * height];
            var tiles = board.Tiles;
            var position = new int[tiles.Length];
            for (int i = 0; i < tiles.Length; i++)
            {
                var t = tiles[i];
                bool inside = t.X >= 0 && t.X < width && t.Y >= 0 && t.Y < height;
                position[i] = inside ? t.Y * width + t.X : -1;
                if (inside) grid[position[i]] = 1;
            }
            var seen = new HashSet<int>();
            var objects = board.Objects;
            for (int i = 0; objects != null && i < objects.Length; i++)
            {
                var o = objects[i];
                // The game uses the first valid object of a tile.
                if (o.Valid == 0 || o.TileIndex < 0 || o.TileIndex >= position.Length || !seen.Add(o.TileIndex)) continue;
                int p = position[o.TileIndex];
                if (p < 0) continue;
                switch (o.Type)
                {
                    case TileObjectData.ObjectType.Full: grid[p] = 0; break;
                    case TileObjectData.ObjectType.Half: grid[p] = 2; break;
                    case TileObjectData.ObjectType.Void:
                    case TileObjectData.ObjectType.HalfVoid: grid[p] = 3; break;
                    // A window only lets someone fall once it is about to break; until then it is a wall.
                    case TileObjectData.ObjectType.FullVoid: grid[p] = o.IsSmashable && o.ImpactCount <= 1 ? 3 : 0; break;
                }
            }
            return grid;
        }

        private static List<int> LivingEnemyTiles(BoardSystem.Board board)
        {
            var list = new List<int>();
            var entities = board.Entities;
            for (int i = 0; entities != null && i < entities.Length; i++)
            {
                var e = entities[i];
                if (e.Valid != 0 && e.Faction == EntityData.EntityFaction.Enemies && e.Health > 0 && e.TileIndex >= 0) list.Add(e.TileIndex);
            }
            return list;
        }

        private static void KeepOnly(List<int> tiles, Il2CppStructArray<int> allowed)
        {
            var set = new HashSet<int>();
            for (int i = 0; allowed != null && i < allowed.Length; i++) set.Add(allowed[i]);
            tiles.RemoveAll(t => !set.Contains(t));
        }

        private static List<int> AccessibleTiles(Action<Il2CppStructArray<int>> fill)
        {
            var buffer = new Il2CppStructArray<int>(100); // same size as the game uses
            for (int i = 0; i < buffer.Length; i++) buffer[i] = -1;
            fill(buffer);
            var list = new List<int>();
            for (int i = 0; i < buffer.Length; i++)
                if (buffer[i] >= 0 && !list.Contains(buffer[i])) list.Add(buffer[i]);
            return list;
        }

        // Every tile the card can be played on right now. ActionsContainTargetIndex only
        // checks attacks (it accepts any tile for movement, block and taunt), so each kind of
        // action is asked the way the game's own tile input asks it. Attacks are limited to
        // living enemies. Cards with an action that v3 does not know get no tiles.
        private static List<int> ReadLegalTiles(BoardSystem.Board board, int playerIdx, Ability ability, int entryId)
        {
            var none = new List<int>();
            if (ability.Unplayable != 0) return none;
            var usable = board.EntityCanUseAbility(playerIdx, ability, entryId);
            if (usable != BoardSystem.Board.CanUseResultEnum.Success && usable != BoardSystem.Board.CanUseResultEnum.SuccessFree) return none;

            List<int> tiles = null; // null: only the player's own tile so far
            var actions = ability.ActionDatas;
            for (int i = 0; actions != null && i < actions.Length; i++)
            {
                var action = actions[i];
                if (action == null) continue;
                switch (action.Type)
                {
                    case ActionType.None:
                    case ActionType.PlayAnimation:
                    case ActionType.ApplyStatusToSelf:
                    case ActionType.RemoveStatusFromSelf:
                        break;
                    case ActionType.Movement:
                        // Flash Kick, Rising Knee: the step after the hit is automatic, the player only picks
                        // the enemy. The game does not allow the card when that step is impossible.
                        if (tiles != null && action.RequiresInput == 0)
                        {
                            var hit = i > 0 ? actions[i - 1]?.TryCast<MeleeActionData>() : null;
                            if (hit == null) return none;
                            var step = action.Cast<MovementActionData>();
                            tiles.RemoveAll(t => AutomaticStep(board, playerIdx, ability, hit, step, t) < 0);
                            break;
                        }
                        if (tiles != null) return none;
                        var movement = action.Cast<MovementActionData>();
                        tiles = AccessibleTiles(b => movement.GetAccessibleTiles(board, playerIdx, ref b));
                        break;
                    case ActionType.MoveAroundEntity:
                        if (tiles != null) return none;
                        var around = action.Cast<MovementAroundEntityData>();
                        tiles = AccessibleTiles(b => around.GetAccessibleTiles(board, playerIdx, ref b));
                        break;
                    case ActionType.Melee:
                    case ActionType.RangedAttack:
                        tiles ??= LivingEnemyTiles(board);
                        tiles.RemoveAll(t => !action.IsTargetIndexPossibleAttack(board, playerIdx, t, ability.CardType, ability.Takedown == 1));
                        break;
                    case ActionType.UseEnvironment:
                        tiles ??= LivingEnemyTiles(board);
                        KeepOnly(tiles, action.Cast<UseEnvironmentActionData>().GetTargetTilesForAllDirections(board, playerIdx, true));
                        break;
                    case ActionType.ForceAttack:
                        tiles ??= LivingEnemyTiles(board);
                        KeepOnly(tiles, action.Cast<ForceAttackActionData>().GetTargetTiles(board, playerIdx));
                        break;
                    case ActionType.Throw:
                    case ActionType.PushInDirection:
                    case ActionType.Redirect:
                        tiles ??= LivingEnemyTiles(board);
                        tiles.RemoveAll(t => SecondTargets(board, playerIdx, ability, action, t).Count == 0);
                        break;
                    case ActionType.SwapPosition:
                        tiles ??= LivingEnemyTiles(board);
                        KeepOnly(tiles, action.Cast<SwapPositionActionData>().GetTargetTilesForAllDirection(board, playerIdx, true));
                        break;
                    case ActionType.SwapAndPush:
                        tiles ??= LivingEnemyTiles(board);
                        KeepOnly(tiles, action.Cast<SwapAndPushActionData>().GetTargetTilesForAllDirection(board, playerIdx, true));
                        break;
                    case ActionType.ForceMove:
                        tiles ??= LivingEnemyTiles(board);
                        var force = action.Cast<ForceMoveActionData>();
                        KeepOnly(tiles, force.GetTargetTiles(board, playerIdx));
                        tiles.RemoveAll(t => force.GetMovementTile(board, playerIdx, EntityOnTile(board, t)) < 0);
                        break;
                    case ActionType.ApplyEffectToOther:
                        var effect = action.Cast<ApplyEffectToOtherActionData>();
                        if (effect.TargetsAll) break; // hits everyone, nothing to pick
                        if (effect.TargetFaction != EntityData.EntityFaction.Enemies)
                        {
                            // Pep Talk: played on the player.
                            if (!effect.TargetsSelf || tiles != null) return none;
                            break;
                        }
                        tiles ??= LivingEnemyTiles(board);
                        KeepOnly(tiles, effect.GetAllPossibleTargetTiles(board, playerIdx));
                        break;
                    // Nothing to aim at. If the game asks to pick cards, PickPendingCards answers.
                    case ActionType.ModifyHand:
                    case ActionType.PickCards:
                    case ActionType.UpgradeCards:
                    case ActionType.MoveCards:
                    case ActionType.AddCards:
                    case ActionType.DamageAttackerTiles:
                        break;
                    default:
                        return none;
                }
            }
            return tiles ?? new List<int> { board.Entities[playerIdx].TileIndex };
        }

        private static int EntityOnTile(BoardSystem.Board board, int tile)
        {
            var entities = board.Entities;
            for (int i = 0; entities != null && i < entities.Length; i++)
                if (entities[i].Valid != 0 && entities[i].Health > 0 && entities[i].TileIndex == tile) return i;
            return -1;
        }

        // A copy of the board on which the player looks at the tile, as the game does before it
        // asks an action what happens there.
        private static BoardSystem.Board LookAt(BoardSystem.Board board, int playerIdx, int tile)
        {
            var copy = new BoardSystem.Board();
            board.Clone(ref copy, false);
            var entities = copy.Entities;
            var player = entities[playerIdx];
            player.Facing = BoardSys.GetFacingFromTileIndex(copy, player.TileIndex, tile);
            entities[playerIdx] = player;
            return copy;
        }

        // Where the enemy on the tile can be thrown to, pushed to or turned towards. The game
        // asks the player for this after the enemy has been picked.
        private static List<int> SecondTargets(BoardSystem.Board board, int playerIdx, Ability ability, ActionData action, int tile)
        {
            var list = new List<int>();
            int target = EntityOnTile(board, tile);
            if (target < 0) return list;
            if (action.Type == ActionType.Throw)
            {
                var data = action.Cast<ThrowActionData>();
                var single = new List<int> { tile };
                KeepOnly(single, data.GetThroweeTilesForAllDirection(board, playerIdx, true, ability.CardType));
                if (single.Count == 0) return list;
                var ends = data.GetThroweeFinalTiles(LookAt(board, playerIdx, tile), playerIdx, target, ability.CardType);
                for (int i = 0; ends != null && i < ends.Length; i++)
                {
                    var end = ends[i];
                    if (end != null && end.Valid == 1 && end.TileIndex >= 0 && !list.Contains(end.TileIndex)) list.Add(end.TileIndex);
                }
                return list;
            }

            Il2CppStructArray<int> first, second;
            if (action.Type == ActionType.PushInDirection)
            {
                var data = action.Cast<PushInDirectionActionData>();
                first = data.GetPusheeTilesForAllDirection(board, playerIdx, true);
                second = data.GetInputTiles(LookAt(board, playerIdx, tile), playerIdx, target);
            }
            else
            {
                var data = action.Cast<RedirectActionData>();
                first = data.GetTargetTilesForAllDirection(board, playerIdx, true);
                second = data.GetTargetTilesForTurnee(board, playerIdx, target);
            }
            var picked = new List<int> { tile };
            KeepOnly(picked, first);
            for (int i = 0; picked.Count > 0 && second != null && i < second.Length; i++)
                if (second[i] >= 0 && !list.Contains(second[i])) list.Add(second[i]);
            return list;
        }

        // The tile the player steps to by itself after hitting the enemy, or -1 when there is none.
        // The game applies the hit to a copy of the board first (Rising Knee pushes the enemy and
        // takes its place), so the same is done here with the game's own function.
        private static int AutomaticStep(BoardSystem.Board board, int playerIdx, Ability ability, MeleeActionData hit, MovementActionData step, int tile)
        {
            var copy = new BoardSystem.Board();
            board.Clone(ref copy, false);
            var input = new TileInteractionSystem.InputState
            {
                TileIndex_0 = tile,
                TileIndex_1 = -1,
                TileIndex_2 = -1,
                TileIndex_3 = -1,
                TileIndex_4 = -1,
                AlternateInputTileIndex = -1,
                ActiveTileIndex = -1,
                PlayerIndex = playerIdx,
                IsInteracting = false
            };
            int slot = 0;
            TileSystem.Player_DisplayMeleeAction(ref copy, playerIdx, hit, ref slot, ref input, ability.Takedown == 1);
            int end = step.GetBestTargetIndex(copy, playerIdx);
            return end == copy.Entities[playerIdx].TileIndex ? -1 : end;
        }

        // How many input tiles ActionSystem.StartActionArray reads for an action.
        private static int InputCount(ActionType type)
        {
            switch (type)
            {
                case ActionType.None:
                    return 0;
                case ActionType.Throw:
                case ActionType.Redirect:
                case ActionType.UseThrowable:
                case ActionType.PushInDirection:
                    return 2;
                default:
                    return 1;
            }
        }

        // The game reads the targets of a card one action after another. Actions without a target
        // ignore their tile, so every place gets the chosen tile except the second place of a
        // throw, push or turn and an automatic step. Null when the second target is not allowed.
        private static Il2CppStructArray<int> BuildInputs(BoardSystem.Board board, int playerIdx, Ability ability, int tile, int second)
        {
            var inputs = new List<int>();
            var actions = ability.ActionDatas;
            for (int i = 0; actions != null && i < actions.Length; i++)
            {
                var action = actions[i];
                if (action == null) continue;
                int count = InputCount(action.Type);
                if (count == 2 && action.Type != ActionType.UseThrowable)
                {
                    var allowed = SecondTargets(board, playerIdx, ability, action, tile);
                    if (allowed.Count == 0 || (second >= 0 && !allowed.Contains(second))) return null;
                    inputs.Add(tile);
                    inputs.Add(second >= 0 ? second : allowed[0]);
                    continue;
                }
                if (action.Type == ActionType.Movement && action.RequiresInput == 0 && i > 0)
                {
                    var hit = actions[i - 1]?.TryCast<MeleeActionData>();
                    inputs.Add(hit == null ? tile : AutomaticStep(board, playerIdx, ability, hit, action.Cast<MovementActionData>(), tile));
                    continue;
                }
                for (int k = 0; k < count; k++) inputs.Add(tile);
            }
            while (inputs.Count < 5) inputs.Add(-1); // same size as the game uses
            var array = new Il2CppStructArray<int>(inputs.Count);
            for (int i = 0; i < inputs.Count; i++) array[i] = inputs[i];
            return array;
        }

        // Second targets of every enemy the card can be used on, for cards that need one.
        private static List<Dictionary<string, object>> ReadSecondTargets(BoardSystem.Board board, int playerIdx, Ability ability, List<int> tiles)
        {
            var actions = ability.ActionDatas;
            for (int i = 0; actions != null && i < actions.Length; i++)
            {
                var action = actions[i];
                if (action == null || action.Type == ActionType.UseThrowable || InputCount(action.Type) != 2) continue;
                var list = new List<Dictionary<string, object>>();
                foreach (int tile in tiles)
                    list.Add(new Dictionary<string, object>
                    {
                        ["target"] = ToCoordinates(board, new List<int> { tile })[0],
                        ["to"] = ToCoordinates(board, SecondTargets(board, playerIdx, ability, action, tile))
                    });
                return list;
            }
            return null;
        }

        // ---- Card picking windows ----------------------------------------------------
        // Some cards stop the game until the player picks cards (Clarity, Foresight...). The
        // window hands the picked id to every running action, so the same is done here with a
        // random card. Only for cards played through the bridge, never for the player's own.
        private const long PickIntervalMs = 100;
        private const long PickGraceMs = 1500;
        private static readonly System.Random _random = new();
        private static readonly ActionType[] PickerTypes =
            { ActionType.PickCards, ActionType.UpgradeCards, ActionType.MoveCards, ActionType.AddCards, ActionType.ModifyHand };
        private static bool _pickCards;
        private static long _lastPickTick;
        private static long _playTick;
        private static int _picks;

        private static Il2CppStructArray<int> PickerCandidates(GameAction action)
        {
            switch (action.Type)
            {
                case ActionType.PickCards: return action.Cast<Action_PickCards>().currentData.IDs;
                case ActionType.UpgradeCards: return action.Cast<Action_UpgradeCards>().currentData.IDs;
                case ActionType.MoveCards: return action.Cast<Action_MoveCards>().currentData.IDs;
                case ActionType.AddCards: return action.Cast<Action_AddCards>().currentData.LookupIndexes;
                default: return action.Cast<Action_ModifyHand>().currentData.IDs;
            }
        }

        private static void PickPendingCards()
        {
            if (!_pickCards) return;
            var system = TileSystem?.actionSystem;
            long now = Environment.TickCount64;
            if (system == null || now - _lastPickTick < PickIntervalMs) return;
            try
            {
                if (!system.IsAnyActionActive())
                {
                    // The actions of the card may start a little after it was played.
                    if (now - _playTick > PickGraceMs) _pickCards = false;
                    return;
                }
                if (!system.IsPickerActionTypeActive()) return;
                foreach (var type in PickerTypes)
                {
                    var action = system.GetActionOfType(type);
                    if (action == null || !action.RequiresPicker) continue;
                    var ids = PickerCandidates(action);
                    var list = new List<int>();
                    for (int i = 0; ids != null && i < ids.Length; i++) if (ids[i] >= 0) list.Add(ids[i]);
                    if (list.Count == 0) return;
                    int id = list[_random.Next(list.Count)];
                    _lastPickTick = now;
                    _picks++;
                    action.CardSelected(id);
                    Logger.LogInfo($"Picked card {id} of {list.Count} for {type}");
                    // Leave the window to the person if the picks have no effect.
                    if (_picks >= 30)
                    {
                        _pickCards = false;
                        Logger.LogWarning($"Card window of {type} does not close, pick the card by hand");
                    }
                    return;
                }
            }
            catch (Exception ex)
            {
                _pickCards = false;
                Logger.LogWarning($"Card window: {ex}");
            }
        }

        private static string ReadDefinitionId(int lookupIndex)
        {
            if (_definitions == null) _definitions = UnityEngine.Object.FindObjectOfType<EntityDefinitionSystem>();
            return _definitions?.GetEntityDefinitionForLookupIndex(lookupIndex)?.ID ?? "";
        }

        // What an enemy is going to do, from the ability it has selected (as shown above its head).
        private static readonly HashSet<string> SupportSpawnCards = new() { "ai_ninja_master_spawn_duplicate", "ai_gangster_backup" };

        private static void AddIntent(Dictionary<string, object> item, BoardSystem.Board board, EntityData e)
        {
            var ea = Read("enemy abilities", () => board.EntityAbilities[e.Index], null);
            item["definition_id"] = Read("definition_id", () => ReadDefinitionId(e.DefinitionLookupIndex), "");
            // IsolateEntity objective (the informant): this enemy has to be the last one standing.
            item["isolate_target"] = Read("isolate_target", () => e.IsIsolateTarget, false);
            var ability = Read("enemy card", () =>
            {
                if (ea == null || ea.SelectedHandID < 0 || AbilitySystem == null) return null;
                var entry = ea.GetCardFromHand(ea.SelectedHandID);
                return entry.HashedID == 0 ? null : AbilitySystem.GetAbilityForHashedId(entry.HashedID);
            }, null);
            // An enemy that was forced to attack early (taunt) loses its attack phase for this turn.
            bool canStillAttack = Read("attack phase", () => board.TurnStateData.HasPhaseForEntity(e.Index, TurnStateData.EntityPhaseType.Attack), true);
            bool summons = ability != null && Read("summon", () => ability.HasAction(ActionType.SpawnEnemy), false);
            item["selected_card"] = ability?.ID ?? "";
            int? damage = ability == null ? null : Read<int?>("damage", () =>
            {
                int amount = ability.GetAbilityDamageData(e.Index).damageAmount;
                return amount > 0 ? amount : null;
            }, null);
            // Cards that heal, drain combo or call help instead of attacking; the boss summon stays "summon".
            bool supports = ability != null && Read("support", () => SupportSpawnCards.Contains(ability.ID)
                || (damage == null && ability.HasAction(ActionType.ApplyEffectToOther)), false);
            item["intent"] = summons && !supports ? "summon" : !canStillAttack ? "done" : supports ? "support" : "attack";
            item["attack_active"] = canStillAttack && Read("attack_active", () => ea != null && ea.TurnEndAttackActive != 0, false);
            item["damage"] = damage;
            item["damage_per_turn"] = Read("damage_per_turn", () => StatusAmount(board, e.Index, EntityStatusData.StatusTypeEnum.DamageEveryTurn), 0);
            item["vulnerable"] = Read("vulnerable", () => StatusAmount(board, e.Index, EntityStatusData.StatusTypeEnum.ModifyDamageRecieved), 0);
            item["statuses"] = Read("enemy statuses", () => ReadStatuses(board, e.Index), new List<Dictionary<string, object>>());
            // The game attacks automatically while the enemy has this status and uses it up.
            item["auto_attacks_left"] = Read("auto_attacks_left", () =>
                board.HasStatusOfType(e.Index, EntityStatusData.StatusTypeEnum.AutoAttack)
                && !board.HasStatusOfType(e.Index, EntityStatusData.StatusTypeEnum.PreventAutoAttack) ? 1 : 0, 0);
        }

        // What a delayed effect (Palm Strike...) will give the entity on its next turn.
        private static int DelayedAmount(BoardSystem.Board board, int entityIndex, AbilityEffectType type)
        {
            int n = 0;
            var effects = board.EntityDelayedEffects;
            for (int i = 0; effects != null && i < effects.Length; i++)
            {
                var delayed = effects[i];
                if (delayed == null || !delayed.Valid || delayed.EntityIndex != entityIndex || delayed.Effect == null) continue;
                if (delayed.Effect.Type == type) n += delayed.Effect.GetParam(0) * Math.Max(1, delayed.Multiplier);
            }
            return n;
        }

        // Sum of the first value of every status of this type on the entity.
        private static int StatusAmount(BoardSystem.Board board, int entityIndex, EntityStatusData.StatusTypeEnum type)
        {
            int n = 0;
            var statuses = board.EntityStatuses;
            for (int i = 0; statuses != null && i < statuses.Length; i++)
            {
                var status = statuses[i];
                if (status == null || status.Valid == 0 || status.EntityIndex != entityIndex || status.Type != type) continue;
                var parameters = status.Params;
                if (parameters != null && parameters.Length > 0 && parameters[0] != null) n += parameters[0].Value;
            }
            return n;
        }

        private static List<Dictionary<string, object>> ReadStatuses(BoardSystem.Board board, int entityIndex)
        {
            var list = new List<Dictionary<string, object>>();
            var statuses = board.EntityStatuses;
            for (int i = 0; statuses != null && i < statuses.Length; i++)
            {
                var status = statuses[i];
                if (status == null || status.Valid == 0 || status.EntityIndex != entityIndex) continue;
                var parameters = status.Params;
                list.Add(new Dictionary<string, object>
                {
                    ["type"] = status.Type.ToString(),
                    ["id"] = status.StatusID ?? "",
                    ["turns"] = status.TurnsRemaining,
                    ["uses"] = status.UsesRemaining,
                    ["value"] = parameters != null && parameters.Length > 0 && parameters[0] != null ? parameters[0].Value : 0
                });
            }
            return list;
        }

        private static void AddV3State(Dictionary<string, object> state, BoardSystem.Board board, int playerIdx, int width, int height)
        {
            var ea = Read("player abilities", () => board.EntityAbilities[playerIdx], null);
            state["tiles"] = Read("tiles", () => ReadTerrain(board, width, height), null);
            state["draw_count"] = Read("draw_count", () => ea.GetDrawPileSize(), 0);
            state["discard_count"] = Read("discard_count", () => ea.GetDiscardPileSize(), 0);
            state["counter_count"] = Read("counter_count", () =>
            {
                int n = 0;
                var statuses = board.EntityStatuses;
                for (int i = 0; statuses != null && i < statuses.Length; i++)
                {
                    var status = statuses[i];
                    if (status != null && status.Valid != 0 && status.EntityIndex == playerIdx && status.Type == EntityStatusData.StatusTypeEnum.Counter) n++;
                }
                return n;
            }, 0);
            state["statuses"] = Read("statuses", () => ReadStatuses(board, playerIdx), new List<Dictionary<string, object>>());
            // Only logged, so that unusual combo or damage values can be explained later.
            state["enhancements"] = Read("enhancements", () =>
            {
                var names = new List<string>();
                var owned = SessionSys?.GetAllEnhancements();
                for (int i = 0; owned != null && i < owned.Length; i++) names.Add(owned[i] ?? "");
                return names;
            }, new List<string>());
            state["energy_next"] = Read("energy_next", () => DelayedAmount(board, playerIdx, AbilityEffectType.ModifyMomentum), 0);
            state["damage_mod_next"] = Read("damage_mod_next", () => DelayedAmount(board, playerIdx, AbilityEffectType.ModifyDamage), 0);
            state["spawn_markers"] = Read("spawn_markers", () =>
            {
                var list = new List<int>();
                var points = board.EnemySpawnPoints;
                for (int i = 0; points != null && i < points.Length; i++)
                {
                    var point = points[i];
                    if (point.Valid) list.Add(point.TileIndex);
                }
                // The game can keep a valid-looking entry on tile 0, a wall where nobody ever arrives.
                var terrain = ReadTerrain(board, width, height);
                return ToCoordinates(board, list).FindAll(p => terrain[p[1] * width + p[0]] == 1);
            }, new List<int[]>());
            state["damage_mod"] = Read("damage_mod", () => board.Entities[playerIdx].DamageModifier, 0);
            state["damage_taken"] = Read("damage_taken", () => board.Entities[playerIdx].TotalDamageTaken, 0);
            // The objectives count these statistics; board.Stats.EnemiesKilledByEnemies stays 0.
            state["infight_kills"] = Read("infight_kills", () => StatValue(board, GroundShatter.Stats.StatsEnum.EnemiesKilledByEnemies), 0);
            state["void_kills"] = Read("void_kills", () => StatValue(board, GroundShatter.Stats.StatsEnum.EnemiesKilledByVoid), 0);
        }

        private static int StatValue(BoardSystem.Board board, GroundShatter.Stats.StatsEnum wanted)
        {
            var stats = board.StatsRecord.StatArray;
            for (int i = 0; stats != null && i < stats.Length; i++)
            {
                var stat = stats[i];
                if (stat.Stat == wanted) return stat.Value;
            }
            return 0;
        }

        // ---- Fight result tracking -------------------------------------------------
        // The board disappears as soon as a fight ends and the next one can start right
        // away, so every frame we remember the last valid board and publish the result of
        // the finished fight (last_fight) under its own id.
        private const long ResultGraceMs = 1500;
        private static bool _fightActive;
        private static int _fightId;
        private static int _fightTurn;
        private static int _fightPlayerHp;
        private static int _fightEnemies;
        private static int _fightEnemyHp;
        private static int _fightHostageHp;
        private static bool _baseCompleted;
        private static bool _baseFailed;
        private static bool _sawCompleted;
        private static bool _sawFailed;
        private static long _boardGoneTick;
        private static long _resetTick;
        private static Dictionary<string, object> _lastFight;

        private static void ReadFlags(BoardSystem boardSystem)
        {
            bool completed = boardSystem.hasCompletedBoard;
            bool failed = boardSystem.hasFailedBoard;
            if (completed && !_baseCompleted) _sawCompleted = true;
            if (failed && !_baseFailed) _sawFailed = true;
            // A flag left over from an earlier fight counts again once it was lowered.
            if (!completed) _baseCompleted = false;
            if (!failed) _baseFailed = false;
        }

        private static void FinishFight()
        {
            string outcome, source;
            if (_sawFailed) { outcome = "loss"; source = "board_flag"; }
            else if (_sawCompleted) { outcome = "win"; source = "board_flag"; }
            else if (LastOutcome != "none") { outcome = LastOutcome; source = "session_event"; }
            else if (_fightPlayerHp <= 0) { outcome = "loss"; source = "last_board"; }
            else if (_fightEnemies == 0) { outcome = "win"; source = "last_board"; }
            else { outcome = "unknown"; source = "none"; }

            _fightActive = false;
            _boardGoneTick = 0;
            _lastFight = new Dictionary<string, object>
            {
                ["id"] = _fightId,
                ["outcome"] = outcome,
                ["source"] = source,
                ["turn"] = _fightTurn,
                ["player_hp"] = _fightPlayerHp,
                ["enemies"] = _fightEnemies,
                ["enemy_hp"] = _fightEnemyHp,
                ["hostage_hp"] = _fightHostageHp,
                ["objectives"] = _lastObjectives
            };
            Logger.LogInfo($"Fight {_fightId} finished: {outcome} ({source}), turn {_fightTurn}, player HP {_fightPlayerHp}, enemies {_fightEnemies}");
        }

        private static void TrackFight(BoardSystem boardSystem)
        {
            try
            {
                if (boardSystem == null) return;
                var board = boardSystem.CurrentBoard;
                if (board == null || !board.Valid)
                {
                    if (!_fightActive) return;
                    ReadFlags(boardSystem);
                    // The game clears hasCompletedBoard in the same frame it wins, but the board
                    // stays marked as Completed (this is not set when a fight is lost).
                    if (board != null && board.CurrentBoardState == BoardSystem.Board.BoardState.Completed) _sawCompleted = true;
                    long now = Environment.TickCount64;
                    if (_boardGoneTick == 0) _boardGoneTick = now;
                    bool decided = _sawFailed || _sawCompleted || LastOutcome != "none"
                        || _fightPlayerHp <= 0 || _fightEnemies == 0;
                    if (decided || now - _boardGoneTick >= ResultGraceMs) FinishFight();
                    return;
                }

                var turnData = board.TurnStateData;
                int turn = turnData != null ? turnData.TurnCounter : 0;
                if (_fightActive && (turn < _fightTurn || _boardGoneTick != 0)) FinishFight();
                if (turn < 1) return;

                var entities = board.Entities;
                if (entities == null) return;
                int playerIdx = board.GetPlayerEntityIndex();
                bool playerFound = playerIdx >= 0 && playerIdx < entities.Length && entities[playerIdx].Valid != 0;
                int playerHp = playerFound ? entities[playerIdx].Health : 0;
                int enemies = 0, enemyHp = 0, hostageHp = -1;
                for (int i = 0; i < entities.Length; i++)
                {
                    var e = entities[i];
                    if (e.Valid == 0) continue;
                    if (e.Faction == EntityData.EntityFaction.Enemies && e.Health > 0)
                    {
                        enemies++;
                        enemyHp += e.Health;
                    }
                    else if (e.PlayableType == EntityData.EntityPlayableType.Partner)
                    {
                        hostageHp = Math.Max(hostageHp, e.Health);
                    }
                }

                if (!_fightActive)
                {
                    if (playerHp <= 0 || enemies == 0) return;
                    // The old board stays up for a moment after a restart request.
                    if (Environment.TickCount64 - _resetTick < 700) return;
                    _fightActive = true;
                    LastLevelId = board.LevelID ?? "";
                    _fightId++;
                    _fightTurn = turn;
                    _baseCompleted = boardSystem.hasCompletedBoard;
                    _baseFailed = boardSystem.hasFailedBoard;
                    _sawCompleted = false;
                    _sawFailed = false;
                    LastOutcome = "none";
                }

                ReadFlags(boardSystem);
                if (!playerFound && enemies == 0) return; // board is being torn down
                _fightTurn = turn;
                _fightPlayerHp = Math.Max(0, playerHp);
                _fightEnemies = enemies;
                _fightEnemyHp = enemyHp;
                _fightHostageHp = hostageHp;
            }
            catch (Exception ex)
            {
                Logger.LogWarning($"TrackFight warning: {ex.Message}");
            }
        }

        // Costs after status effects and card modifiers, as shown on the card in the game.
        private static int ReadEnergyCost(BoardSystem.Board board, int playerIdx, Ability ability, int entryId)
        {
            try { return board.GetAdjustedCardEnergyCost(playerIdx, ability, entryId, out _); }
            catch { return ability.EnergyCost; }
        }

        private static int ReadComboThreshold(BoardSystem.Board board, int playerIdx, Ability ability, int entryId)
        {
            try { return board.GetAdjustedComboThreshold(playerIdx, ability, entryId, out _); }
            catch { return ability.ComboThreshhold; }
        }

        private static bool IsBusy()
        {
            try { return TileSystem?.actionSystem != null && TileSystem.actionSystem.IsAnyActionActive(); }
            catch { return false; }
        }

        internal static bool InFight => _fightActive;

        // 배속은 전투 중에만 건다. 보상 화면과 지도까지 빨라지면 클릭 한 번이 다음 화면까지 이어져 두 번 눌린다.
        internal static void HoldSpeed()
        {
            if (_targetTimeScale <= 1.01f) return;
            bool fast = Math.Abs(UnityEngine.Time.timeScale - _targetTimeScale) <= 0.05f;
            if (_fightActive && !fast) UnityEngine.Time.timeScale = _targetTimeScale;
            else if (!_fightActive && fast) UnityEngine.Time.timeScale = 1f;
        }

        internal static void OnBoardUpdate(BoardSystem boardSystem)
        {
            HoldSpeed();

            BoardSys = boardSystem;
            TrackFight(boardSystem);
            ProcessCommands(boardSystem);
            PickPendingCards();

            long now = Environment.TickCount64;
            if (now - _lastUpdateTick < 100) return;
            _lastUpdateTick = now;

            try
            {
                if (boardSystem == null) return;
                var board = boardSystem.CurrentBoard;
                if (board == null || !board.Valid)
                {
                    _latestStateJson = JsonSerializer.Serialize(new Dictionary<string, object>
                    {
                        ["status"] = "not_in_combat",
                        ["outcome"] = LastOutcome,
                        ["fight_id"] = _fightActive ? _fightId : 0,
                        ["last_fight"] = _lastFight,
                        ["objectives"] = _lastObjectives
                    });
                    return;
                }

                var bData = board.BoardData;
                var turnData = board.TurnStateData;
                var tiles = board.Tiles;
                var entities = board.Entities;
                int playerIdx = board.GetPlayerEntityIndex();

                var entityList = new List<Dictionary<string, object>>();
                if (entities != null)
                {
                    for (int i = 0; i < entities.Length; i++)
                    {
                        var e = entities[i];
                        if (e.Valid == 0) continue;

                        int tx = -1, ty = -1;
                        if (tiles != null && e.TileIndex >= 0 && e.TileIndex < tiles.Length)
                        {
                            tx = tiles[e.TileIndex].X;
                            ty = tiles[e.TileIndex].Y;
                        }

                        var item = new Dictionary<string, object>
                        {
                            ["index"] = e.Index,
                            ["faction"] = e.Faction.ToString(),
                            ["playable_type"] = e.PlayableType.ToString(),
                            ["tile_index"] = e.TileIndex,
                            ["x"] = tx,
                            ["y"] = ty,
                            ["facing"] = e.Facing >= 0 && e.Facing < 4 ? FacingNames[e.Facing] : e.Facing.ToString(),
                            ["hp"] = e.Health,
                            ["max_hp"] = e.MaxHealth,
                            ["block"] = e.Block,
                            ["energy"] = e.Energy,
                            ["max_energy"] = e.MaxEnergy,
                            ["combo"] = e.Combo,
                            ["max_combo"] = e.MaxCombo,
                            ["stun"] = e.Stun,
                            ["downed"] = e.Downed,
                            ["bleeding"] = e.Bleeding
                        };
                        if (i != playerIdx && e.Faction == EntityData.EntityFaction.Enemies) AddIntent(item, board, e);
                        entityList.Add(item);
                    }
                }

                bool isPlayerTurn = TileSystem != null && TileSystem.IsPlayerTurn();
                var handList = new List<Dictionary<string, object>>();
                if (board.EntityAbilities != null && playerIdx >= 0 && playerIdx < board.EntityAbilities.Length)
                {
                    var ea = board.EntityAbilities[playerIdx];
                    var cards = ReadHandSafely(ea);
                    for (int i = 0; i < cards.Count; i++)
                    {
                        var c = cards[i];
                        var legal = isPlayerTurn
                            ? Read($"targets of {c.Ability.ID}", () => ReadLegalTiles(board, playerIdx, c.Ability, c.EntryId), new List<int>())
                            : new List<int>();
                        handList.Add(new Dictionary<string, object>
                        {
                            ["slot"] = i,
                            ["entry_id"] = c.EntryId,
                            ["hand_index"] = c.HandIndex,
                            ["hashed_id"] = c.HashedId,
                            ["name"] = c.Ability.ID ?? $"hash_{c.HashedId}",
                            ["energy_cost"] = ReadEnergyCost(board, playerIdx, c.Ability, c.EntryId),
                            ["combo_cost"] = ReadComboThreshold(board, playerIdx, c.Ability, c.EntryId),
                            ["card_type"] = c.Ability.CardType.ToString(),
                            ["unplayable"] = c.Ability.Unplayable != 0,
                            ["targets"] = isPlayerTurn ? ReadEnemyTargets(board, playerIdx, c.Ability) : null,
                            ["targets_xy"] = ToCoordinates(board, legal),
                            ["targets2"] = Read($"second targets of {c.Ability.ID}", () => ReadSecondTargets(board, playerIdx, c.Ability, legal), null)
                        });
                    }
                }


                // Once the fight has been decided, only accept resolved objectives, so a
                // board that is already being rebuilt cannot overwrite the final result.
                var liveObjectives = ReadObjectivesSafely(board);
                if (liveObjectives.Count > 0
                    && (LastOutcome == "none" || liveObjectives.Exists(o => (string)o["state"] != "Active")))
                {
                    _lastObjectives = liveObjectives;
                }

                var state = new Dictionary<string, object>
                {
                    ["status"] = "in_combat",
                    ["outcome"] = LastOutcome,
                    ["fight_id"] = _fightActive ? _fightId : 0,
                    ["last_fight"] = _lastFight,
                    ["busy"] = IsBusy(),
                    ["is_player_turn"] = isPlayerTurn,
                    ["board_id"] = board.ID,
                    ["seed"] = board.Seed,
                    ["level_id"] = board.LevelID ?? "",
                    ["board_state"] = board.CurrentBoardState.ToString(),
                    ["width"] = bData.Width,
                    ["height"] = bData.Height,
                    ["turn"] = turnData != null ? turnData.TurnCounter : 0,
                    ["phase"] = turnData != null ? turnData.PhaseCounter : 0,
                    ["player_entity_index"] = playerIdx,
                    ["enemy_count"] = board.GetEnemyCount(),
                    ["time_scale"] = UnityEngine.Time.timeScale,
                    ["entities"] = entityList,
                    ["hand"] = handList,
                    ["objectives"] = _lastObjectives
                };
                AddV3State(state, board, playerIdx, bData.Width, bData.Height);

                _latestStateJson = JsonSerializer.Serialize(state, new JsonSerializerOptions { WriteIndented = true });
            }
            catch (Exception ex)
            {
                _latestStateJson = JsonSerializer.Serialize(new Dictionary<string, object>
                {
                    ["status"] = "error",
                    ["message"] = ex.Message
                });
            }
        }
    }

    [HarmonyPatch(typeof(BoardSystem), nameof(BoardSystem.UpdateSystem))]
    public static class BoardSystemPatch
    {
        [HarmonyPostfix]
        public static void Postfix(BoardSystem __instance)
        {
            Plugin.OnBoardUpdate(__instance);
            Overlay.Tick(Plugin.InFight);
        }
    }

    [HarmonyPatch(typeof(TileInteractionSystem), nameof(TileInteractionSystem.UpdateSystem))]
    public static class TileSystemPatch
    {
        [HarmonyPostfix]
        public static void Postfix(TileInteractionSystem __instance) => Plugin.TileSystem = __instance;
    }

    [HarmonyPatch(typeof(AbilityDataSystem), nameof(AbilityDataSystem.GetAbilityForHashedId))]
    public static class AbilitySystemPatch
    {
        [HarmonyPostfix]
        public static void Postfix(AbilityDataSystem __instance)
        {
            if (Plugin.AbilitySystem == null)
                Plugin.AbilitySystem = __instance;
        }
    }

    [HarmonyPatch(typeof(GameUISystem), nameof(GameUISystem.UpdateSystem))]
    public static class GameUISystemPatch
    {
        [HarmonyPostfix]
        public static void Postfix(GameUISystem __instance) => Plugin.UISystem = __instance;
    }

    [HarmonyPatch(typeof(ScenarioCompleteUISystem), nameof(ScenarioCompleteUISystem.UpdateSystem))]
    public static class ScenarioCompleteUISystemPatch
    {
        [HarmonyPostfix]
        public static void Postfix(ScenarioCompleteUISystem __instance) => Plugin.ScenarioCompleteUI = __instance;
    }

    [HarmonyPatch(typeof(SessionSystem), nameof(SessionSystem.UpdateSystem))]
    public static class SessionSystemPatch
    {
        [HarmonyPostfix]
        public static void Postfix(SessionSystem __instance)
        {
            Plugin.SessionSys = __instance;
            Plugin.HoldSpeed();
            Overlay.Tick(Plugin.InFight);
        }
    }

    // 보상을 고른 클릭이 바로 뒤에 나타난 지도의 스테이지까지 고르지 않게 한다.
    [HarmonyPatch(typeof(FITS.Map.MapSystem), nameof(FITS.Map.MapSystem.SelectNode))]
    public static class MapSelectPatch
    {
        [HarmonyPrefix]
        public static bool Prefix(ref FITS.Map.MapSystem.SelectEnumResult __result)
        {
            if (RunPilot.On || !RewardWatch.BlocksMapClick()) return true;
            __result = FITS.Map.MapSystem.SelectEnumResult.Failed;
            return false;
        }
    }

    [HarmonyPatch(typeof(ScenarioFailedUISystem), nameof(ScenarioFailedUISystem.UpdateSystem))]
    public static class ScenarioFailedUISystemPatch
    {
        [HarmonyPostfix]
        public static void Postfix(ScenarioFailedUISystem __instance) => Plugin.ScenarioFailedUI = __instance;
    }

    public static class OutcomeHooksPatch
    {
        [HarmonyPatch(typeof(SessionSystem), nameof(SessionSystem.CompleteScenario))]
        [HarmonyPostfix]
        public static void OnCompleteScenario() => Plugin.LastOutcome = "win";

        [HarmonyPatch(typeof(SessionSystem), nameof(SessionSystem.FailSession))]
        [HarmonyPostfix]
        public static void OnFailSession() => Plugin.LastOutcome = "loss";

        [HarmonyPatch(typeof(ScenarioFailedUISystem), nameof(ScenarioFailedUISystem.Setup))]
        [HarmonyPostfix]
        public static void OnScenarioFailedSetup() => Plugin.LastOutcome = "loss";

        [HarmonyPatch(typeof(SessionSystem), nameof(SessionSystem.RestartBoard))]
        [HarmonyPostfix]
        public static void OnRestartBoard()
        {
            Plugin.LastOutcome = "none";
            Plugin.ClearObjectives();
        }
    }

    // This system re-evaluates the Collect objective every frame, and the game fails any
    // objective while the player has no health. After RestartBoard the player is created a
    // little later than the board, so Collect was failed before the fight had even started.
    [HarmonyPatch(typeof(TileObjectiveVisualsSystem), nameof(TileObjectiveVisualsSystem.UpdateSystem))]
    public static class TileObjectiveVisualsPatch
    {
        [HarmonyPrefix]
        public static bool Prefix()
        {
            try
            {
                var board = Plugin.BoardSys?.CurrentBoard;
                return board == null || !board.Valid || Plugin.HasLivingPlayer(board);
            }
            catch
            {
                return true;
            }
        }
    }

    public static class ObjectiveHooksPatch
    {
        [HarmonyPatch(typeof(BoardSystem), nameof(BoardSystem.ValidateObjectivesForBoardCompletion))]
        [HarmonyPostfix]
        public static void OnObjectivesValidated(BoardSystem __instance) => Plugin.SnapshotObjectives(__instance);

        [HarmonyPatch(typeof(SessionSystem), nameof(SessionSystem.CompleteScenario))]
        [HarmonyPrefix]
        public static void BeforeCompleteScenario() => Plugin.SnapshotObjectives(Plugin.BoardSys);

        [HarmonyPatch(typeof(SessionSystem), nameof(SessionSystem.FailSession))]
        [HarmonyPrefix]
        public static void BeforeFailSession() => Plugin.SnapshotObjectives(Plugin.BoardSys);
    }
}
