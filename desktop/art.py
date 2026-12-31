"""Icons and workspace labels shared with V2.1."""
import re
from functools import lru_cache
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon, QPainter, QPixmap
from PyQt6.QtSvg import QSvgRenderer
from device import ROOT
from theme import themed_icon

DESIGN=ROOT/'design'
template=(DESIGN/'src/template.html').read_text(encoding='utf-8')
glyphs=dict(re.findall(r"(\w+):'([^']+)'",template.split('const glyph={')[1].split('};')[0]))
PAGES=['素材','全景拼接','Hα 叠加','流星合成','检查与导出']
MODES=[['单张预览','素材网格'],['全景预览','原片'],['Hα 原图','原底图','星云信号','合成效果'],
       ['原图与选区','双画布','合成预览'],['底图','流星层','完整合成','范围检查']]


@lru_cache(maxsize=256)
def _render_icon(name,size,color):
    name=name.split(' ')[0]
    path=glyphs.get(name,glyphs['fit'])
    stroke=1.48 if size>=25 else 1.65
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{path}" fill="none" stroke="{color}" stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    pm=QPixmap(size*2,size*2)
    pm.fill(Qt.GlobalColor.transparent)
    p=QPainter(pm)
    QSvgRenderer(svg.encode()).render(p)
    p.end()
    pm.setDevicePixelRatio(2)
    return QIcon(pm)


def icon(name,size=16,color='#d3d5d9',*,adaptive=True):
    if adaptive:
        return themed_icon(_render_icon,name,size,color)
    return _render_icon(name,size,color)
