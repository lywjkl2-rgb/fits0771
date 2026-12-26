// AI 프로그램(play_v3.py)을 창 없이 켜고, 화면에 나오던 기록을 모아 둔다.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;

namespace FITS_RLBridge
{
    internal static class AiRunner
    {
        private const int MaxLines = 200, MaxRestarts = 2;
        private static readonly object _gate = new();
        private static readonly LinkedList<string> _lines = new();
        private static Process _process;
        private static int _restarts;
        internal static volatile bool On, Ready, Failed;
        internal static volatile int Revision;      // 기록이 바뀔 때마다 늘어난다
        internal static string AppDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "FITS", "FITS_RLBridge");

        internal static void Toggle()
        {
            if (On) { Off("AI를 껐습니다. 하던 행동까지만 하고 멈춥니다."); return; }
            lock (_gate)
            {
                On = true;
                Failed = false;
                _restarts = 0;
                bool alive = _process != null && !_process.HasExited;
                Say(alive ? "AI를 켰습니다." : "AI를 켭니다. 처음에는 준비하는 데 1~2분 걸릴 수 있습니다.");
                if (!alive) Start();
            }
        }

        internal static void Off(string why)
        {
            On = false;
            Say(why);
        }

        internal static void Say(string line)
        {
            if (string.IsNullOrWhiteSpace(line)) return;
            lock (_lines)
            {
                _lines.AddLast(line.TrimEnd());
                while (_lines.Count > MaxLines) _lines.RemoveFirst();
            }
            Revision++;
        }

        internal static List<string> Last(int count)
        {
            lock (_lines) return _lines.Skip(Math.Max(0, _lines.Count - count)).ToList();
        }

        private static void Start()
        {
            Ready = false;
            string script = Path.Combine(AppDir, "play_v3.py");
            if (!File.Exists(script)) { Fail($"AI 파일이 없습니다: {script}"); return; }
            Exception last = null;
            foreach (var python in Pythons())
            {
                try
                {
                    var info = new ProcessStartInfo(python)
                    {
                        WorkingDirectory = AppDir,
                        UseShellExecute = false,
                        CreateNoWindow = true,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        StandardOutputEncoding = Encoding.UTF8,
                        StandardErrorEncoding = Encoding.UTF8
                    };
                    info.ArgumentList.Add("-u");
                    info.ArgumentList.Add("play_v3.py");
                    info.ArgumentList.Add("--follow");
                    info.Environment["PYTHONUTF8"] = "1";
                    info.Environment["PYTHONIOENCODING"] = "utf-8";
                    var process = new Process { StartInfo = info };
                    process.OutputDataReceived += (_, e) => Say(e.Data);
                    process.ErrorDataReceived += (_, e) => Say(e.Data);
                    process.Start();
                    process.BeginOutputReadLine();
                    process.BeginErrorReadLine();
                    _process = process;
                    new Thread(() => Watch(process)) { IsBackground = true }.Start();
                    return;
                }
                catch (Exception e) { last = e; }
            }
            Fail($"파이썬을 실행하지 못했습니다: {last?.Message}");
        }

        private static IEnumerable<string> Pythons()
        {
            yield return "python";
            string root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", "Python");
            if (!Directory.Exists(root)) yield break;
            foreach (var dir in Directory.GetDirectories(root, "Python3*").OrderByDescending(d => d))
                yield return Path.Combine(dir, "python.exe");
        }

        private static void Watch(Process process)
        {
            process.WaitForExit();
            int code = process.ExitCode;
            lock (_gate)
            {
                if (_process != process) return;
                _process = null;
                bool wasReady = Ready;
                Ready = false;
                if (!On) return;
                if (wasReady && _restarts < MaxRestarts)
                {
                    _restarts++;
                    Say($"AI 프로그램이 갑자기 꺼져서 다시 켭니다. (코드 {code})");
                    Start();
                    return;
                }
                Fail($"AI 프로그램이 꺼졌습니다. (코드 {code})");
            }
        }

        private static void Fail(string why)
        {
            Failed = true;
            Off(why);
        }
    }
}
