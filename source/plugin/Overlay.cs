// 게임 화면 오른쪽의 "AI 켜기"와 "기록 보기" 버튼, 기록 창.
// 마우스와 키보드는 윈도우에서 직접 읽으므로, 게임의 입력 방식과 상관없이 동작한다.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
using Il2CppInterop.Runtime;
using UnityEngine;
using UnityEngine.UI;

namespace FITS_RLBridge
{
    internal static class Overlay
    {
        private const int KeyAi = 0x77, KeyLog = 0x78, KeyPilot = 0x76, MouseLeft = 0x01;      // F8, F9, F7
        private const float ButtonW = 168, ButtonH = 40, Gap = 8, Right = 14, Top = 262;      // 1080p 기준 크기
        private const float LogW = 620, LogH = 300;
        private const int LogRows = 13, LogColumns = 74;
        private const float AdviceW = 330, AdviceH = 190;

        // 유니티 값(Color 등)을 정적 필드의 초깃값으로 만들면 안 된다. 이 클래스를 처음 건드린 것이 다른 스레드면
        // 그 스레드에서 게임 함수가 불려 게임이 멈출 수 있다. 유니티는 Tick(게임의 주 스레드)에서만 쓴다.
        private static Color _red, _gray, _orange, _dark;

        private static GameObject _root, _logPanel, _advicePanel;
        private static Image _aiBack, _pilotBack;
        private static Text _aiText, _logButtonText, _pilotText, _logText, _adviceText;
        private static Rect _aiRect, _logRect, _pilotRect;
        private static int _width, _height, _revision = -1, _errors, _shade = -1, _pilotShade = -1;
        private static bool _showLog, _failedShown;
        private static readonly Dictionary<int, bool> _held = new();
        private static readonly uint _pid = (uint)Environment.ProcessId;
        private static int _ticks, _frame = -1;
        private static bool _off, _started;

        internal static void Tick(bool fighting)
        {
            // 두 곳에서 불리므로 한 프레임에 한 번만 한다. 게임이 뜨는 동안에는 아무것도 하지 않고, 판이 시작된 뒤(지도나 첫 전투)에 버튼을 만든다.
            int frame = Time.frameCount;
            if (frame == _frame) return;
            _frame = frame;
            if (!_started && !fighting && !RunPilot.InRun()) return;
            _started = true;
            if (++_ticks == 1) _off = StartGuard.LastStartFailed();
            if (_ticks == 60 && !_off) StartGuard.Begin();
            if (_ticks == 150 && !_off) StartGuard.End();
            if (_errors < 5 && !_off && _ticks >= 60)
            {
                try
                {
                    if (_root == null || _width != Screen.width || _height != Screen.height) Build();
                    Refresh();
                }
                catch (Exception e)
                {
                    _errors++;
                    Plugin.Logger.LogWarning($"Overlay: {e}");
                    if (_errors == 5) Plugin.Logger.LogError("화면 버튼을 만들지 못했습니다. F8 키로 AI를 켜고 끌 수 있습니다.");
                }
            }
            if (!_off && _ticks >= 60) { RewardWatch.Tick(fighting); RunPilot.Tick(fighting); }
            try { ReadInput(); }
            catch (Exception e) { if (_held.TryAdd(-1, true)) Plugin.Logger.LogWarning($"Overlay input: {e}"); }
        }

        // ------------------------------------------------------------------ 화면
        private static void Build()
        {
            if (_root != null) UnityEngine.Object.Destroy(_root);
            _red = new Color(0.68f, 0.13f, 0.14f, 0.95f);
            _gray = new Color(0.35f, 0.35f, 0.35f, 0.95f);
            _orange = new Color(0.72f, 0.45f, 0.08f, 0.95f);
            _dark = new Color(0.05f, 0.05f, 0.05f, 0.82f);
            _width = Screen.width;
            _height = Screen.height;
            float k = Math.Clamp(Math.Min(_height / 1080f, _width / 1600f), 0.5f, 3f);
            _root = new GameObject("FITS_RL_Overlay");
            UnityEngine.Object.DontDestroyOnLoad(_root);
            var canvas = Add<Canvas>(_root);
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            canvas.sortingOrder = 30000;
            Add<GraphicRaycaster>(_root);      // 버튼 아래에 있는 게임 버튼이 함께 눌리지 않게 한다

            var font = Font.CreateDynamicFontFromOSFont("Malgun Gothic", 32);
            font.hideFlags = HideFlags.DontUnloadUnusedAsset;

            // 왼쪽 아래가 (0, 0)인 화면 좌표
            float x = _width - (Right + ButtonW) * k, y = _height - (Top + ButtonH) * k;
            _aiRect = new Rect(x, y, ButtonW * k, ButtonH * k);
            _aiBack = Box("AI", _aiRect, _gray, true);
            _aiText = Label(_aiBack.gameObject, font, 18 * k, TextAnchor.MiddleCenter, 0);
            y -= (ButtonH + Gap) * k;
            _logRect = new Rect(x, y, ButtonW * k, ButtonH * k);
            _logButtonText = Label(Box("Log", _logRect, _gray, true).gameObject, font, 18 * k, TextAnchor.MiddleCenter, 0);
            y -= (ButtonH + Gap) * k;
            _pilotRect = new Rect(x, y, ButtonW * k, ButtonH * k);
            _pilotBack = Box("Pilot", _pilotRect, _gray, true);
            _pilotText = Label(_pilotBack.gameObject, font, 18 * k, TextAnchor.MiddleCenter, 0);

            var panel = Box("Panel", new Rect(x - (Gap + LogW) * k, _aiRect.y + _aiRect.height - LogH * k, LogW * k, LogH * k), _dark, false);
            _logPanel = panel.gameObject;
            _logText = Label(_logPanel, font, 15 * k, TextAnchor.LowerLeft, 10 * k);
            y -= (AdviceH + Gap) * k;
            _advicePanel = Box("Advice", new Rect(_width - (Right + AdviceW) * k, y, AdviceW * k, AdviceH * k), _dark, false).gameObject;
            _adviceText = Label(_advicePanel, font, 20 * k, TextAnchor.UpperLeft, 12 * k);
            _revision = _shade = _pilotShade = -1;
            Plugin.Logger.LogInfo($"화면 버튼 준비됨 ({_width}x{_height})");
        }

        private static T Add<T>(GameObject go) where T : Component => go.AddComponent(Il2CppType.Of<T>()).Cast<T>();

        private static Image Box(string name, Rect r, Color color, bool blocksClicks)
        {
            var go = new GameObject(name);
            var t = Add<RectTransform>(go);
            t.SetParent(_root.transform, false);
            t.anchorMin = t.anchorMax = t.pivot = Vector2.zero;
            t.anchoredPosition = new Vector2(r.x, r.y);
            t.sizeDelta = new Vector2(r.width, r.height);
            var image = Add<Image>(go);
            image.color = color;
            image.raycastTarget = blocksClicks;
            return image;
        }

        private static Text Label(GameObject parent, Font font, float size, TextAnchor anchor, float margin)
        {
            var go = new GameObject("Text");
            var t = Add<RectTransform>(go);
            t.SetParent(parent.transform, false);
            t.anchorMin = Vector2.zero;
            t.anchorMax = Vector2.one;
            t.offsetMin = new Vector2(margin, margin);
            t.offsetMax = new Vector2(-margin, -margin);
            var text = Add<Text>(go);
            text.font = font;
            text.fontSize = Math.Max(8, (int)Math.Round(size));
            text.alignment = anchor;
            text.color = Color.white;
            text.supportRichText = false;
            text.raycastTarget = false;
            text.horizontalOverflow = HorizontalWrapMode.Overflow;
            text.verticalOverflow = VerticalWrapMode.Overflow;
            text.text = "";
            return text;
        }

        private static void Set(Text label, string text) { if (label.text != text) label.text = text; }

        private static void Refresh()
        {
            bool on = AiRunner.On, ready = AiRunner.Ready;
            if (AiRunner.Failed && !_failedShown) _showLog = true;      // 왜 멈췄는지 바로 보이게 한다
            _failedShown = AiRunner.Failed;
            Set(_aiText, !on ? "AI 켜기 (F8)" : ready ? "AI 끄기 (F8)" : "AI 준비 중 (F8)");
            int shade = !on ? 0 : ready ? 1 : 2;
            if (_shade != shade) _aiBack.color = shade == 0 ? _gray : shade == 1 ? _red : _orange;
            _shade = shade;
            int pilot = RunPilot.On ? 1 : 0;
            Set(_pilotText, pilot == 1 ? "자동 진행 끄기 (F7)" : "끝까지 자동 (F7)");
            if (_pilotShade != pilot) _pilotBack.color = pilot == 1 ? _red : _gray;
            _pilotShade = pilot;
            Set(_logButtonText, _showLog ? "기록 숨기기 (F9)" : "기록 보기 (F9)");
            if (_logPanel.activeSelf != _showLog) _logPanel.SetActive(_showLog);
            string advice = RewardWatch.Text;
            if (_advicePanel.activeSelf != (advice != "")) _advicePanel.SetActive(advice != "");
            Set(_adviceText, advice);
            if (_showLog && _revision != AiRunner.Revision)
            {
                _revision = AiRunner.Revision;
                Set(_logText, Wrap(AiRunner.Last(LogRows), LogColumns, LogRows));
            }
        }

        // 한글은 두 칸으로 세어 줄을 나누고, 마지막 rows줄만 남긴다.
        internal static string Wrap(List<string> lines, int columns, int rows)
        {
            var result = new List<string>();
            foreach (var line in lines)
            {
                var sb = new StringBuilder();
                int used = 0;
                foreach (char c in line)
                {
                    int w = c < 0x1100 ? 1 : 2;
                    if (used + w > columns) { result.Add(sb.ToString()); sb.Clear(); sb.Append("    "); used = 4; }
                    sb.Append(c);
                    used += w;
                }
                result.Add(sb.ToString());
            }
            if (result.Count > rows) result.RemoveRange(0, result.Count - rows);
            return string.Join("\n", result);
        }

        // ------------------------------------------------------------------ 입력
        private static void ReadInput()
        {
            bool ai = Pressed(KeyAi), log = Pressed(KeyLog), pilot = Pressed(KeyPilot), click = Pressed(MouseLeft);
            if (!ai && !log && !pilot && !click) return;
            var window = GetForegroundWindow();
            GetWindowThreadProcessId(window, out uint pid);
            if (pid != _pid) return;
            if (click && _root != null && Cursor(window, out var p))
            {
                ai |= Inside(_aiRect, p);
                log |= Inside(_logRect, p);
                pilot |= Inside(_pilotRect, p);
            }
            if (ai) AiRunner.Toggle();
            if (pilot) RunPilot.Toggle();
            if (log) _showLog = !_showLog;
        }

        private static bool Inside(Rect r, Vector2 p) => p.x >= r.x && p.x < r.x + r.width && p.y >= r.y && p.y < r.y + r.height;

        // 프레임 사이에 짧게 눌렀다 뗀 것도 놓치지 않는다 (맨 아래 비트는 지난번 확인 뒤에 눌린 적이 있다는 뜻).
        private static bool Pressed(int key)
        {
            short s = GetAsyncKeyState(key);
            bool down = (s & 0x8000) != 0, was = _held.TryGetValue(key, out var h) && h;
            _held[key] = down;
            return !was && (down || (s & 1) != 0);
        }

        private static bool Cursor(IntPtr window, out Vector2 p)
        {
            p = default;
            if (!GetCursorPos(out var c) || !ScreenToClient(window, ref c) || !GetClientRect(window, out var r) || r.Right <= 0 || r.Bottom <= 0) return false;
            p = new Vector2(c.X * (float)_width / r.Right, (r.Bottom - c.Y) * (float)_height / r.Bottom);
            return true;
        }

        [StructLayout(LayoutKind.Sequential)] private struct Point { public int X, Y; }
        [StructLayout(LayoutKind.Sequential)] private struct Bounds { public int Left, Top, Right, Bottom; }
        [DllImport("user32.dll")] private static extern short GetAsyncKeyState(int key);
        [DllImport("user32.dll")] private static extern IntPtr GetForegroundWindow();
        [DllImport("user32.dll")] private static extern uint GetWindowThreadProcessId(IntPtr window, out uint pid);
        [DllImport("user32.dll")] private static extern bool GetCursorPos(out Point p);
        [DllImport("user32.dll")] private static extern bool ScreenToClient(IntPtr window, ref Point p);
        [DllImport("user32.dll")] private static extern bool GetClientRect(IntPtr window, out Bounds r);
    }
}
