"""묶음과 업데이트 bat을 만든다: python pack.py <버전> <zip 이름> <bat 이름> [latest.json 주소]"""
import hashlib, json, os, sys, zipfile
W=os.path.dirname(os.path.abspath(__file__)); version,out,bat=sys.argv[1:4]; url=sys.argv[4] if len(sys.argv)>4 else ""
code=open(f"{W}/update.py",encoding="utf-8").read().replace('LATEST_URL = ""',f'LATEST_URL = "{url}"')
first='@chcp 65001 >nul & python -X utf8 -x "%~f0" & echo. & pause & exit /b\n'
open(bat,"wb").write((first+code).replace("\n","\r\n").encode("utf-8"))
files={"game/plugins/FITS_RLBridge.dll":f"{W}/plugin/bin/Release/net6.0/FITS_RLBridge.dll"}
for n in sorted(os.listdir(f"{W}/app")):
    if os.path.isfile(f"{W}/app/{n}"): files["app/"+n]=f"{W}/app/{n}"
root=f"FITS_RLBridge_v{version}/"
manifest=dict(name="FITS_RLBridge",version=version,files=[{"from":k,"to":k,"sha256":hashlib.sha256(open(v,"rb").read()).hexdigest()} for k,v in files.items()])
with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
    z.writestr(root+"fits_package.json",json.dumps(manifest,indent=1))
    for k,v in files.items(): z.write(v,root+k)
    for v in ["pack.py","update.py"]+["plugin/"+n for n in sorted(os.listdir(f"{W}/plugin")) if n.endswith((".cs",".csproj"))]: z.write(f"{W}/{v}",root+"source/"+v)
