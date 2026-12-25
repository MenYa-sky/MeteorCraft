"""从统一来源说明准备固定资源；已匹配的文件不重复下载。"""
from meteor_align.i18n import tr
from pathlib import Path
import json,hashlib,urllib.request,sys
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()
def main():
    text=(ROOT/'docs/development/第三方来源与资源清单.md').read_text(encoding='utf-8');data=json.loads(text.split('<!-- RESOURCE_MANIFEST -->')[1].split('```json')[1].split('```')[0])
    for item in data:
        target=(ROOT/item['path']).resolve()
        if not target.is_relative_to((ROOT/'resources').resolve()):raise ValueError(tr('资源路径越界'))
        if target.is_file() and digest(target)==item['sha256']:print(tr('已就绪：')+item['path']);continue
        target.parent.mkdir(parents=True,exist_ok=True);part=target.with_suffix(target.suffix+'.partial')
        print(tr('下载：')+item['path'],flush=True)
        error=None
        for url in [item['url'],*item.get('mirrors',[])]:  # every source must still match the pinned SHA-256
            try:
                with urllib.request.urlopen(url,timeout=60) as response,part.open('wb') as f:
                    while block:=response.read(1024**2):f.write(block)
                if digest(part)==item['sha256']:break
                error=ValueError(tr('资源校验未通过，保留 partial 文件供检查，不采用'))
            except OSError as e:error=e
            print(url,'-',error,flush=True)
        else:raise error
        part.replace(target)
if __name__=='__main__':main()
