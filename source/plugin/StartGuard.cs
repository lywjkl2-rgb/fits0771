using System;
using System.IO;
using BepInEx;

namespace FITS_RLBridge
{
    // 화면 버튼을 만들다가 게임이 멈추면 표시 파일이 남는다. 그러면 다음 실행부터 이 버전에서는 버튼을 만들지 않아 게임이 켜진다.
    internal static class StartGuard
    {
        private const string Version = "0.9.9";
        private static string Mark => Path.Combine(Paths.BepInExRootPath, "cache", "fits_overlay_starting.txt");

        internal static bool LastStartFailed()
        {
            try
            {
                if (!File.Exists(Mark)) return false;
                if (File.ReadAllText(Mark) != Version) { File.Delete(Mark); return false; }      // 새 버전에서는 다시 만들어 본다
                Plugin.Logger.LogWarning("지난번에 화면 버튼을 만들다가 멈춰서 만들지 않습니다. F8 키로 AI를 켜고 끌 수 있습니다.");
                return true;
            }
            catch { return false; }
        }

        internal static void Begin()
        {
            try { Directory.CreateDirectory(Path.GetDirectoryName(Mark)); File.WriteAllText(Mark, Version); } catch { }
        }

        internal static void End()
        {
            try { File.Delete(Mark); } catch { }
        }
    }
}
