@chcp 65001 >nul & python -X utf8 -x "%~f0" & echo. & pause & exit /b
# FITS 업데이트: 이 파일을 두 번 누르면 새 버전을 찾아 설치한다. (첫 줄만 배치 명령이고 나머지는 파이썬이다)
import hashlib, json, os, re, shutil, subprocess, sys, tempfile, time, urllib.request, zipfile

# 새 버전을 알려 주는 파일(latest.json)의 주소. 비어 있으면 이 PC의 폴더에서만 찾는다.
# latest.json: {"FITS_RLBridge": {"version": "0.8.6", "url": "https://...zip", "sha256": "..."}}
LATEST_URL = "https://raw.githubusercontent.com/lywjkl2-rgb/fits0771/main/latest.json"

GAME = r"C:\Program Files (x86)\Steam\steamapps\common\Fights in Tight Spaces"
FITS = os.path.join(os.path.expanduser("~"), "Desktop", "FITS")
NAMES = ("FITS_RLBridge", "FITS_Korean")
MANIFEST = "fits_package.json"
NUMBA = "numba==0.68.1"


def number(version):
    return tuple(int(x) for x in version.split("."))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def game_running():
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq FightsInTightSpaces.exe"], capture_output=True).stdout
    except OSError:
        return False
    return b"fightsintightspaces" in out.lower()


def wait_for_game():
    while game_running():
        answer = input("게임이 켜져 있습니다. 게임을 끄고 Enter를 눌러 주세요. (멈춰서 안 꺼지면 k를 누르고 Enter: 강제로 끕니다) ")
        if answer.strip().lower() in ("k", "ㅏ"):
            subprocess.run(["taskkill", "/F", "/IM", "FightsInTightSpaces.exe"], capture_output=True)
            time.sleep(2)


def read_package(path):
    """(이름, 버전, [(설치할 곳, 내용)]). 하나라도 이상하면 예외를 낸다."""
    with zipfile.ZipFile(path) as z:
        found = [n for n in z.namelist() if n.split("/")[-1] == MANIFEST and n.count("/") <= 1]
        if not found:
            raise ValueError("설치 정보가 없습니다")
        root = found[0][:-len(MANIFEST)]
        info = json.loads(z.read(found[0]).decode("utf-8"))
        name, version = info["name"], info["version"]
        number(version)
        if name not in NAMES:
            raise ValueError(f"모르는 묶음입니다: {name}")
        files = []
        for item in info["files"]:
            data = z.read(root + item["from"])
            if digest(data) != item["sha256"]:
                raise ValueError(f"{item['from']}이(가) 손상되었습니다")
            files.append((target(name, item["to"]), data))
    return name, version, files


def target(name, to):
    parts = to.split("/")
    if any(p in ("", ".", "..") or "\\" in p or ":" in p for p in parts):
        raise ValueError(f"잘못된 경로입니다: {to}")
    if parts[0] == "app" and len(parts) > 1:
        return os.path.join(FITS, name, *parts[1:])
    if parts[0] == "game" and len(parts) > 2 and parts[1] == "plugins":
        return os.path.join(GAME, "BepInEx", *parts[1:])
    raise ValueError(f"잘못된 경로입니다: {to}")


def install(files):
    """모두 바꾸거나, 중간에 실패하면 모두 되돌린다."""
    keep = tempfile.mkdtemp(prefix="fits_old_")
    done = []
    try:
        for i, (path, data) in enumerate(files):
            backup = None
            if os.path.exists(path):
                backup = os.path.join(keep, str(i))
                shutil.copyfile(path, backup)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            done.append((path, backup))
            with open(path + ".new", "wb") as f:
                f.write(data)
            os.replace(path + ".new", path)
    except BaseException:
        for path, backup in reversed(done):
            try:
                if os.path.exists(path + ".new"):
                    os.remove(path + ".new")
                if backup:
                    shutil.copyfile(backup, path)
                elif os.path.isfile(path):
                    os.remove(path)
            except OSError:
                pass
        raise
    finally:
        shutil.rmtree(keep, ignore_errors=True)


def installed_file():
    return os.path.join(GAME, "BepInEx", "config", "fits_installed.json")


def read_installed():
    try:
        with open(installed_file(), encoding="utf-8-sig") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def local_packages():
    best = {}
    for folder in (os.path.join(FITS, "versions"), os.path.join(os.path.expanduser("~"), "Downloads")):
        for file in os.listdir(folder) if os.path.isdir(folder) else []:
            m = re.match(r"(FITS_[A-Za-z]+)_v(\d+(?:\.\d+)+).*\.zip$", file)
            if not m or m[1] not in NAMES:
                continue
            path = os.path.join(folder, file)
            try:
                with zipfile.ZipFile(path) as z:
                    if not any(n.split("/")[-1] == MANIFEST for n in z.namelist()):
                        continue
            except (OSError, zipfile.BadZipFile):
                continue
            if m[1] not in best or number(m[2]) > number(best[m[1]][0]):
                best[m[1]] = (m[2], path)
    return best


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "FITS-update"}), timeout=60) as r:
        return r.read()


def online_packages(have):
    """지금 있는 것보다 새로운 버전을 versions 폴더에 내려받는다."""
    latest = json.loads(get(LATEST_URL).decode("utf-8-sig"))
    result = {}
    for name in NAMES:
        info = latest.get(name)
        if not info or number(info["version"]) <= number(have.get(name, "0")):
            continue
        if not info["url"].startswith("https://"):
            raise ValueError("주소가 https가 아닙니다")
        print(f"{name} v{info['version']} 내려받는 중...")
        data = get(info["url"])
        if digest(data) != info["sha256"]:
            raise ValueError("내려받은 파일이 손상되었습니다")
        folder = os.path.join(FITS, "versions")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{name}_v{info['version']}.zip")
        with open(path, "wb") as f:
            f.write(data)
        result[name] = (info["version"], path)
    return result


def clean_up():
    """게임이 멈춘 v0.8.3과 v0.8.4가 남긴 것을 정리한다. 게임을 켤 때 뜨던 BepInEx 검은 창도 끈다."""
    old = os.path.join(GAME, "BepInEx", "patchers", "FITS_Updater.dll")
    if os.path.exists(old):
        os.remove(old)
        print("게임을 켤 때 설치하던 프로그램을 지웠습니다.")
    config = os.path.join(GAME, "BepInEx", "config", "BepInEx.cfg")
    if os.path.exists(config):
        with open(config, encoding="utf-8", newline="") as f:
            text = f.read()
        new = re.sub(r"(\[Logging\.Console\][^\[]*?\n[ \t]*Enabled[ \t]*=[ \t]*)true", r"\g<1>false", text, count=1, flags=re.I)
        if new != text:
            with open(config, "w", encoding="utf-8", newline="") as f:
                f.write(new)
            print("게임과 함께 뜨던 BepInEx 검은 창을 껐습니다. (기록 파일은 그대로 남습니다)")


def has_numba():
    return subprocess.run([sys.executable, "-c", "import numba"], capture_output=True).returncode == 0


def prepare_ai(changed):
    """AI가 빠르게 계산하는 데 쓰는 numba를 설치하고, 새로 설치한 것이 있으면 AI가 돌아가는지 시험한다."""
    app = os.path.join(FITS, "FITS_RLBridge")
    if not os.path.exists(os.path.join(app, "fits_check.py")):
        return
    if not has_numba():
        print("AI가 빠르게 계산하는 데 필요한 numba를 설치하는 중... (몇 분 걸릴 수 있습니다)")
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-input", "--disable-pip-version-check",
                        "--only-binary=:all:", NUMBA])
        if has_numba():
            print("  설치했습니다.")
            changed = True
        else:
            print("  [알림] numba를 설치하지 못했습니다. AI는 움직이지만 승률이 조금 낮습니다. 이 화면을 캡처해서 보내 주세요.")
    if changed:
        print("AI가 돌아가는지 시험하는 중... (처음에는 1~3분 걸립니다. 창을 닫지 마세요)")
        test = subprocess.run([sys.executable, "-X", "utf8", "fits_check.py"], cwd=app, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        lines = test.stdout.decode("utf-8", "replace").strip().splitlines()
        print("  " + "\n  ".join(lines[-1:] if test.returncode == 0 else lines[-12:]))
        if test.returncode:
            print("  [문제] AI가 돌아가지 않습니다. 이 화면을 캡처해서 보내 주세요.")


def main():
    if not os.path.isdir(os.path.join(GAME, "BepInEx", "core")):
        raise ValueError(f"게임 폴더에서 BepInEx를 찾지 못했습니다: {GAME}")
    have = read_installed()
    packages = local_packages()
    if LATEST_URL:
        print("새 버전을 확인하는 중...")
        try:
            for name, found in online_packages(have).items():
                if name not in packages or number(found[0]) > number(packages[name][0]):
                    packages[name] = found
        except (OSError, ValueError, KeyError) as error:
            print(f"[알림] 인터넷에서 확인하지 못해 이 PC에 있는 파일만 봅니다: {error}")
    wait_for_game()
    clean_up()
    changed = False
    for name, (version, path) in packages.items():
        if number(version) <= number(have.get(name, "0")):
            continue
        print(f"{name} v{version} 설치하는 중...")
        real_name, real_version, files = read_package(path)
        if (real_name, real_version) != (name, version):
            raise ValueError("파일 이름과 내용의 버전이 다릅니다")
        install(files)
        have[name] = version
        with open(installed_file(), "w", encoding="utf-8") as f:
            json.dump(have, f)
        print(f"  설치했습니다. (파일 {len(files)}개)")
        changed = True
    prepare_ai(changed)
    print()
    print("끝났습니다. 이제 게임을 켜세요." if changed else "이미 최신 버전입니다.")
    for name in NAMES:
        if name in have:
            print(f"  {name} v{have[name]}")


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print()
        print(f"[오류] 설치하지 못했습니다. 이 창을 캡처해서 알려 주세요: {type(error).__name__}: {error}")
