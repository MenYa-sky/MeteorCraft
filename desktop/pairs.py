"""Manual pair picking and review in the active V2.1 session."""
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QDialog,QDialogButtonBox,QLabel,QVBoxLayout,QScrollArea
from processing import changed


def snap(source,point):
    """Find a nearby compact unsaturated source in a small original-pixel patch."""
    import numpy as np
    import sep
    x,y=point
    l,t=max(0,int(x)-36),max(0,int(y)-36)
    patch=source.raw_region((l,t,min(source.width,int(x)+37),min(source.height,int(y)+37)))
    raw=patch if patch.ndim==2 else patch[...,0 if source.raster.gray else 1]
    sky=raw.astype(np.float32)
    if source.bits==8:sky/=257
    sky-=np.median(sky)
    noise=np.median(np.abs(sky))*1.4826
    objects=sep.extract(sky,max(1,5*noise),minarea=3)
    best,chosen=24.,point
    for obj in objects:
        if obj['b']<=.4 or obj['a']>min(1.8*obj['b'],6) or obj['flag']&2:continue
        u,v=obj['x'],obj['y']
        if source.raster.alpha and not patch[round(v),round(u),-1]:continue
        distance=((l+u-x)**2+(t+v-y)**2)**.5
        if distance<=best:best,chosen=distance,[float(l+u),float(t+v)]
    return chosen


def review(host,result):
    from tiles import TiffSource
    from PyQt6.QtGui import QColorSpace
    from processing import verify
    data=result['_relative']
    alignment=data['alignment']
    photo=next(p for p in host.doc['photos'] if p['id']==data['uid'])
    base=host.doc['ha'] or host.doc['base']
    dialog=QDialog(host)
    dialog.setWindowTitle('人工星点配对 · 检查叠合')
    layout=QVBoxLayout(dialog)
    pixels=TiffSource(data['path']).overview
    pixmap=QPixmap.fromImage(pixels.convertedToColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb)))
    image=QLabel()
    image.setPixmap(pixmap)
    image.setAlignment(Qt.AlignmentFlag.AlignCenter)
    area=QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(image)
    layout.addWidget(area,1)
    label=QLabel(f"手工平面映射   ·   {len(photo['pairs'])} 对   ·   P95 {alignment['p95']:.2f} px")
    layout.addWidget(label)
    layout.addWidget(QLabel('绿色为流星原片，洋红为共同底图。重合的星点接近白色。'))
    metrics=alignment.get('metrics',{})
    if 'leave_one_out_max_px' in metrics:
        layout.addWidget(QLabel(f"留一最大误差 {metrics['leave_one_out_max_px']:.2f} px   ·   请核对重叠区星点"))
        label.setToolTip('  '.join(f'{i+1}  {v:.2f} px' for i,v in enumerate(metrics.get('residuals_px',[]))))
    buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText('确认采用人工映射')
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.resize(min(host.width()-40,pixmap.width()+60),min(host.height()-60,pixmap.height()+145))
    accept=dialog.exec()
    dialog.deleteLater()
    if not accept:return False
    verify(photo)
    verify(base)
    if base['stamp']!=alignment['target']:raise ValueError('共同底图已改变')
    row=next(p for p in result['photos'] if p['id']==data['uid'])
    for p in result['photos']:
        if p.get('alignment',{}).get('anchor_id')==row['id']:p.pop('alignment',None)
    row['alignment']=alignment
    row.pop('problem',None)
    for c in row['candidates']:c.pop('projection',None)
    changed(result,'meteor')
    result.pop('_relative')
    return True
