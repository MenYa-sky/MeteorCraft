"""Read-only real image tiles, independent camera transforms and source-space selections."""
from localization import tr
import math
from pathlib import Path
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QPainterPath,QPolygonF
from tiles import TileLoader
from processing import adopted
import meteor_edit
from viewport import Viewport,pen


def sample_inside(info,x,y,width,height):
    # Each layer may include holes. Keep all contours on one odd-even path.
    path=QPainterPath()
    for contour in info.get('outlines',()):
        if len(contour)<3:continue
        path.addPolygon(QPolygonF([QPointF(min(width-1,max(0,u))+.5,min(height-1,max(0,v))+.5)
                                    for u,v in contour]))
        path.closeSubpath()
    if path.isEmpty() and info.get('bbox'):
        l,t,r,b=info['bbox']
        if l<r and t<b:path.addRect(l,t,r-l,b-t)
    return path.contains(QPointF(x+.5,y+.5))


def projected(points,matrix):
    result=[]
    for x,y in points:
        a,b,c=(row[0]*x+row[1]*y+row[2] for row in matrix)
        if abs(c)<1e-10 or not math.isfinite(a/c+b/c):return []
        result.append((a/c,b/c))
    return result


class ProcessingView(Viewport):
    def __init__(self,host):
        super().__init__(host)
        self.images={'file':None}
        self.requested=None
        second=TileLoader(self)
        second.changed.connect(self.update)
        second.switched.connect(lambda:self.reset('result'))
        self.loaders={'file':self.loader,'result':second}
        self.compare=TileLoader(self)
        self.compare.changed.connect(self.update)
        self.compare_path=None
        second.switched.connect(lambda:self.host.scope.update())
        self.overlay=None
        self.composition=None
        self.keep_camera=None
        from pano_view import PanoramaInteraction
        self.panorama=PanoramaInteraction(self)
        self.base_detail=PanoramaInteraction(self,adopted=True)
        self.compare_detail=PanoramaInteraction(self,adopted=True,comparison=True)

    def file_ready(self):
        keep=self.keep_camera
        self.keep_camera=None
        super().file_ready()
        if keep and self.loader.source and not self.file_path:
            z,dx,dy,width=keep
            self.cams['file']=[z*width/self.loader.source.width,dx,dy]

    def clear_document(self):
        self.keep_camera=None
        self.panorama.bind(None)
        self.base_detail.bind(None)
        self.compare_detail.bind(None)
        self.images={'file':None}
        self.requested=self.compare_path=None
        for loader in (*self.loaders.values(),self.compare):loader.reset()
        self.cams.clear()
        self.clear_gesture()

    def compare_image(self,base,sky):
        h=self.host
        comparing=h.wipe or h.blink.isActive() or h.holding
        path=sky if h.mask else base if comparing and h.page>=2 and h.view[h.page]!=4 else None
        if path!=self.compare_path or (path and not self.compare.source and not self.compare.loading):
            self.compare_path=path
            if path and path not in [str(p) for p in self.images.values()]:
                self.compare.open(Path(path))
            else:self.compare.reset()
        self.compare_detail.sync()

    def set_images(self,paths,order,stamp):
        images=dict(zip(('file','result'),[Path(p) if p else None for p in paths]))
        refresh=stamp!=self.requested
        if images==self.images and not refresh:
            # New import batches and sorting can change neighbours without
            # changing the active image. Do not decode that image again.
            if tuple(order)!=self.loader.neighbours.order:
                self.loader.neighbours.configure(tuple(order),False)
                self.update()
            return
        self.requested=stamp
        if refresh or self.images.get('file')!=images.get('file') or self.host.tool!='manual':
            self.clear_gesture()
        for key,loader in self.loaders.items():
            path=images.get(key)
            if self.images.get(key)==path and not (key=='file' and refresh):continue
            if key=='file':
                h=self.host
                self.keep_camera=None
                if (h.page==2 and h.view[2] in (2,3) and path and loader.source and
                        self.cams[key][0] and not self.file_path):
                    self.keep_camera=(*self.cams[key],loader.source.width)
            if not path:loader.reset()
            else:loader.open(path,order if key=='file' else ())
        self.images=images
        self.update()

    def keys(self):return ['file'] if self.file_path else list(self.images)

    def zoom_native(self):
        if not self.file_path:
            detail = self.base_detail if self.host.page >= 2 else self.panorama
            if detail.zoom_native():
                return True
        return False

    def mouseDoubleClickEvent(self, event):
        key = self.key_at(event.position())
        if not self.file_path and key == self.keys()[-1] and not self.cams[key][0] and not self.host.tool:
            if self.zoom_native():
                return
        super().mouseDoubleClickEvent(event)

    def content_bounds(self,key):
        draft=self.panorama.visible_proxy(key)
        if draft:
            return draft["content"]
        return super().content_bounds(key)

    def dimensions(self,key):
        draft=self.panorama.visible_proxy(key)
        if draft:
            return tuple(draft["size"])
        src=self.loaders[key].source
        return (src.width,src.height) if src else (1600,900)

    def projected_tracks(self,p,c):
        if c.get('projection'):return c['projection']['outlines']
        matrix=p.get('alignment',{}).get('matrix')
        return [meteor_edit.placed(projected(c['polygon'],matrix),c.get('landing',(0,0)))] if matrix else []

    def focus_points(self,key):
        h=self.host
        if h.page==4 and h.view[4]==3:
            rows=h.tracks_for_output()
            if not 0<=h.currentIssue<len(rows):return []
            photo,candidate=rows[h.currentIssue]
        elif h.page==3 and h.view[3]<3 and h.current and h.candidate<len(h.current['candidates']):
            photo=h.current
            candidate=photo['candidates'][h.candidate]
            if key=='file' and h.view[3]!=2:return candidate['polygon']
        else:return []
        return [pt for line in self.projected_tracks(photo,candidate) for pt in line]

    def locate(self,key):
        if key not in self.keys():key=self.keys()[-1]
        pts=self.focus_points(key)
        if not pts:self.host.notice('没有可定位的选区，请先完成定位');return
        self.center(key,pts)
        self.update()

    def center(self,key,pts):
        w,h=self.dimensions(key)
        xx,yy=zip(*pts)
        z=min(5.,self.width()/len(self.keys())*.55/max(1,max(xx)-min(xx)),
              self.height()*.6/max(1,max(yy)-min(yy)))
        self.cams[key]=[z,(w-1-min(xx)-max(xx))*z/2,(h-1-min(yy)-max(yy))*z/2]

    def fit_width(self,width):
        # Keep the checkerboard visible beside a fitted panorama, including live drafts.
        if self.host.page==1 and self.host.view[1]==0 and not self.file_path:
            return width-2*min(24.,width*.05)
        return width

    def geometry_for(self,key):
        h=self.host
        automatic=(h.page==3 and h.follow and h.view[3]<2) or (h.page==4 and h.view[4]==3)
        if (not self.file_path and automatic and key=='file'
                and not self.cams[key][0] and self.loader.source and not self.loader.loading):
            pts=self.focus_points(key)
            if pts:self.center(key,pts)
        return super().geometry_for(key)

    def shutdown(self):
        import real_alpha
        real_alpha.reset(self.host)
        self.panorama.close()
        self.base_detail.close()
        self.compare_detail.close()
        self.compare.close()
        self.loaders['result'].close()
        super().shutdown()

    def mousePressEvent(self,e):
        h=self.host
        if self.file_path:return super().mousePressEvent(e)
        if h.task:return
        if h.tool=='sample' and e.button()==Qt.MouseButton.RightButton:
            if h.current and h.current.get('samples'):h.edit(h.current,'samples',h.current['samples'][:-1],'ha_draft')
            return
        if e.button()==Qt.MouseButton.RightButton:
            if h.tool=='pairs':h.remove_pair();return
            if self.points:self.points.pop();self.update()
            return
        if e.button() not in (Qt.MouseButton.LeftButton,Qt.MouseButton.MiddleButton):return
        key=self.key_at(e.position())
        x,y,z,dx,dy,*_=self.geometry_for(key)
        if e.button()==Qt.MouseButton.MiddleButton or (h.tool=='pairs' and e.modifiers()&Qt.KeyboardModifier.ControlModifier):
            self.drag=('pan',key,e.position(),dx,dy,z)
            return
        if meteor_edit.press(self,e,key):return
        if h.wipe and key==self.keys()[-1]:
            self.drag=('split',key)
            self.mouseMoveEvent(e)
            return
        if h.tool in ('pairs','matte','region','sample') or (h.page==1 and h.view[1]==0 and e.modifiers()&Qt.KeyboardModifier.ShiftModifier):
            if h.page==1 and self.panorama.changing:
                h.notice('请先确认构图或撤销调整')
                return
            loader=self.loaders[key]
            src=loader.source
            if h.task or not src or loader.loading or loader.problem or src.path!=self.images[key]:return
            try:src.check()
            except (OSError,ValueError):h.notice('画面已变化，请重新导入');return
            a,b=self.image_point(key,e.position())
            if not 0<=a<src.width or not 0<=b<src.height:return
            point=[min(src.width-1,max(0,a-.5)),min(src.height-1,max(0,b-.5))]
            if h.tool=='region':
                self.drag=('area',key,point)
            elif h.tool=='sample':
                from ha_live import layer_info
                if not h.current:return
                base=h.doc['base']
                w,ht=base['width'],base['height']
                u,v=int(a*w/src.width),int(b*ht/src.height)
                if not sample_inside(layer_info(h,h.current),u,v,w,ht):
                    h.notice('在覆盖范围内点击空天背景')
                    return
                samples=h.current.get('samples',[])
                if not any((int(i+.5),int(j+.5))==(u,v) for i,j in samples):
                    h.edit(h.current,'samples',samples+[[u,v]],'ha_draft')
            elif h.tool=='pairs':
                snap_enabled = h.snap_pairs and not e.modifiers()&Qt.KeyboardModifier.AltModifier
                native = bool(snap_enabled and h.page==2 and key=='result'
                              and (h.doc['base'] or {}).get('origin')=='pano')
                if snap_enabled and not native:
                    from pairs import snap
                    try:point=snap(src,point)
                    except (OSError,ValueError,RuntimeError):h.notice('未能吸附，使用点击位置')
                if key!='file' or self.source_valid():
                    if native:h.pair(key,point,native=True)
                    else:h.pair(key,point)
            elif h.tool=='matte':
                if key!='result':h.notice('请在右侧遮罩上绘制');return
                self.stroke=[point]
                self.drag=('matte',key)
                self.update()
            else:h.detail_at(a/src.width,b/src.height)
            return
        if self.host.tool=='manual':
            src=self.loader.source
            if key!='file' or not self.source_valid():return
            a,b=self.image_point(key,e.position())
            if 0<=a<src.width and 0<=b<src.height:
                point=[min(src.width-1,max(0,a-.5)),min(src.height-1,max(0,b-.5))]
                if len(self.points)>2 and math.dist(self.points[0],point)*z<9:self.finish_poly()
                else:self.points.append(point);self.update()
            return
        self.drag=('pan',key,e.position(),dx,dy,z)

    def mouseMoveEvent(self,e):
        if not self.file_path and meteor_edit.move(self,e):return
        if self.drag and self.drag[0]=='split':
            left,width=self.geometry_for(self.drag[1])[-2:]
            self.host.split=max(0,min(1,(e.position().x()-left)/width))
            self.update()
            return
        if self.drag and self.drag[0]=='area':
            _,key,(x,y)=self.drag
            w,h=self.dimensions(key)
            a,b=self.image_point(key,e.position())
            l,r=sorted((round(x),max(0,min(w,round(a)))))
            t,b=sorted((round(y),max(0,min(h,round(b)))))
            self.region=[l,t,r,b]
            self.update()
            return
        if self.drag and self.drag[0]=='matte':
            pos=e.position()
            a,b=self.image_point('result',pos)
            w,h=self.dimensions('result')
            if self.key_at(pos)=='result' and 0<=a<w and 0<=b<h:
                self.stroke.append([max(0,a-.5),max(0,b-.5)])
                self.update()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self,e):
        if self.file_path:return super().mouseReleaseEvent(e)
        if meteor_edit.release(self,e):return
        if self.drag and self.drag[0]=='area':
            self.mouseMoveEvent(e)
            l,t,r,b=self.region
            h=self.host
            if r>l and b>t:h.edit(h.doc,'region',self.region,'ha_draft')
            h.stop_tools()
            h.refresh()
            return
        if self.drag and self.drag[0]=='matte' and self.stroke:
            h=self.host
            h.submit('sky',strokes=[dict(sky=h.sky_brush,width=h.brush_width,points=self.stroke)])
            self.stroke=[]
        self.drag=None

    def finish_poly(self):
        if self.source_valid():self.host.manual(self.points)

    def source_valid(self):
        src=self.loader.source
        if not src or self.loader.loading or self.loader.problem:return False
        try:src.check()
        except (ValueError,OSError):self.host.notice('原片已变化，请重新导入');return False
        return list(src.uid)==self.requested

    def paint_view(self,p,key,dpr):
        if self.file_path:return super().paint_view(p,key,dpr)
        h=self.host
        if h.page==1 and self.composition is not None:
            image=self.composition
            scale=min(self.fit_width(self.width())/image.width(),self.height()/image.height())
            w,t=image.width()*scale,image.height()*scale
            p.drawImage(QRectF((self.width()-w)/2,(self.height()-t)/2,w,t),image)
            self.badge(p,10,8,'正在拼接 · 临时预览')
            return
        if self.panorama.paint_proxy(p,key,dpr):return
        x,y,z,dx,dy,left,width=self.geometry_for(key)
        loader=self.loaders[key]
        src=loader.source
        if key==self.keys()[-1]:h.zoom_label.setText(tr(f'{round(z*100*dpr)}%' if src else '适应'))
        if not src or not self.images[key]:
            message=loader.problem or ('读取中…' if loader.loading else h.placeholder(key))
            self.badge(p,left+width/2,self.height()/2,message,center=True)
            return
        bounds=(left*dpr,0,(left+width)*dpr,self.height()*dpr)
        dest=tuple(v*dpr for v in (x,y,z*src.width,z*src.height))
        loader.paint(self.gpu,dest,bounds)
        detail=self.base_detail if h.page>=2 else self.panorama
        detail.paint_native(p,key,dpr)
        if (h.wipe or h.mask or h.holding) and key==self.keys()[-1] and self.compare_path:
            other=next((self.loaders[k] for k,v in self.images.items() if str(v)==self.compare_path),self.compare)
            if other.source and str(other.source.path)==self.compare_path and not other.loading and not other.problem:
                limit=left+width*(h.split if h.wipe else 1)
                other.paint(self.gpu,dest,(left*dpr,0,limit*dpr,self.height()*dpr))
                self.compare_detail.paint_native(p,key,dpr,clip_right=limit)
                if h.wipe:
                    p.setPen(pen('#eee',1.5))
                    p.drawLine(QPointF(limit,0),QPointF(limit,self.height()))
        p.save()
        p.setClipRect(QRectF(left,0,width,self.height()))
        if h.gridLines:
            p.setPen(pen('#88ffffff'))
            for k in (1/3,2/3):
                a,b=src.width*z,src.height*z
                p.drawLine(QPointF(x+a*k,y),QPointF(x+a*k,y+b))
                p.drawLine(QPointF(x,y+b*k),QPointF(x+a,y+b*k))
        if loader.problem or loader.loading:
            self.badge(p,left+12,self.height()-38,loader.problem or '正在换片，暂时保留上一帧','#f4ba75')
        elif key=='file' and self.requested and self.requested!=list(src.uid):
            self.badge(p,left+12,self.height()-38,'原片已变化，请重新导入','#f4ba75')
        elif h.page==1 and h.view[1]==0 and h.doc['pano'] and str(src.path)==h.doc['pano']['path']:
            if h.bearing:
                p.setPen(pen('#a4b7c9ed'))
                for angle,points in h.doc['pano'].get('angle_guides',[]):
                    line=QPolygonF([QPointF(x+z*(a+.5),y+z*(b+.5)) for a,b in points])
                    p.drawPolyline(line)
                    p.drawText(line[len(line)//2]+QPointF(4,-4),f'{angle}°')
                self.badge(p,left+10,self.height()-38,'拼接坐标系  ·  相对方位与高度')
            focus=h.pano_hover if h.pano_hover>=0 else h.pano_pin
            if h.frames or focus>=0:
                rows=getattr(self.panorama,'seams',None) or h.doc['pano'].get('footprints',[])
                if self.panorama.changing:
                    note='确认构图后更新接缝范围'
                elif not rows or any(r.get('coverage')!='seam-v1' for r in rows):
                    note='暂无接缝归属数据'
                else:
                    note='主接缝归属 · 边缘为多片融合'
                    p.save()
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    for i,item in enumerate(rows):
                        if focus>=0 and i!=focus:continue
                        if focus==i and not item['pixels']:note='当前构图中此片无主归属区域'
                        p.setPen(pen(('#7adfcc','#ffb185','#91b4fe')[i%3],1.5))
                        for contour in item['outlines']:
                            p.drawPolygon(QPolygonF([QPointF(x+z*(a+.5),y+z*(b+.5)) for a,b in contour]))
                    p.restore()
                self.badge(p,left+10,self.height()-(68 if h.bearing else 38),note)
        elif h.page==2 and h.view[2] in (1,3):
            p.setPen(pen('#ffb45a',1.5))
            import real_alpha
            base=h.doc.get('base')
            zx=z*src.width/base['width'] if base else z
            zy=z*src.height/base['height'] if base else z
            area=self.region or h.doc.get('region')
            if area:
                l,t,r,b=area
                p.drawRect(QRectF(x+l*zx,y+t*zy,(r-l)*zx,(b-t)*zy))
            for a,b in (h.current or {}).get('samples',[]):p.drawEllipse(QPointF(x+(a+.5)*zx,y+(b+.5)*zy),5,5)
            if h.showArea and h.current:
                for outline in real_alpha.layer_info(h,h.current).get('outlines',[]):
                    p.drawPolygon(QPolygonF([QPointF(x+zx*(a+.5),y+zy*(b+.5)) for a,b in outline]))
        elif h.page in (2,3) and h.view[h.page]==4 and h.current:
            pairs=h.current.get('pairs',[])
            points=[pair['source' if key=='file' else 'target'] for pair in pairs]
            if key=='file' and h.pair_start is not None:points.append(h.pair_start)
            for index,(a,b) in enumerate(points,1):
                pt=QPointF(x+z*(a+.5),y+z*(b+.5))
                p.setPen(pen('#ffe488' if index>len(pairs) else '#69ead9',1.5))
                p.drawEllipse(pt,6,6)
                p.drawText(pt+QPointF(8,-5),str(index))
        elif h.page==3 and h.view[3]==3 and key=='result' and self.stroke:
            ink=pen('#ffffff' if h.sky_brush else '#000000',max(1,h.brush_width*z))
            ink.setCapStyle(Qt.PenCapStyle.RoundCap)
            ink.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(ink)
            p.drawPolyline(QPolygonF([QPointF(x+z*(a+.5),y+z*(b+.5)) for a,b in self.stroke]))
        elif h.page==4 and h.view[4]==3:
            for i,(photo,candidate) in enumerate(h.tracks_for_output()):
                p.setPen(pen('#ff7658' if i==h.currentIssue else '#f1cc86',2 if i==h.currentIssue else 1))
                for line in self.projected_tracks(photo,candidate):
                    p.drawPolygon(QPolygonF([QPointF(x+z*(a+.5),y+z*(b+.5)) for a,b in line]))
        elif h.page==3 and h.view[3]!=3 and h.current and (h.mark or self.points):
            raw=key=='file' and h.view[3]!=2
            mapping=h.current.get('alignment',{}).get('matrix')
            def line(points,color,closed=True,active=False):
                poly=QPolygonF([QPointF(x+z*(a+.5),y+z*(b+.5)) for a,b in points])
                ink=pen('#ff735e' if active else color,2 if active else 1)
                if active:ink.setStyle(Qt.PenStyle.DashLine)
                p.setPen(ink)
                if closed:p.drawPolygon(poly)
                else:p.drawPolyline(poly)
            for index,c in enumerate(h.current['candidates'] if h.mark else ()):
                if raw and not h.rawMarks:continue
                if not raw and c.get('projection'):
                    if c['state']!=2:
                        for outline in c['projection']['outlines']:
                            line(outline,'#5be4b0' if c['state']==1 else '#ffd380',active=index==h.candidate)
                    continue
                if not raw and (not mapping or c['state']!=1):continue
                points=c['polygon'] if raw else self.projected_tracks(h.current,c)[0]
                line(points,('#ffd380','#5be4b0','#e36b5f')[c['state']],active=index==h.candidate)
            if raw and h.current.get("calibration_sky_region"):
                line(h.current["calibration_sky_region"]["polygon_px"],'#65d5ec')
            if raw and self.points:line(self.points,'#ff8265',False,True)
        if h.page==3:meteor_edit.paint(self,p,key)
        text=f'{src.path.name}   ·   {src.width} × {src.height}   ·   {src.bits} 位   ·   {src.profile_label}'
        if not loader.loading and not loader.problem:
            if h.page==0 and h.current:
                from processing import ROLES
                from real_source import selected_asset
                item=selected_asset(h)
                if item:text=src.path.name+'   ·   '+ROLES[item['role']]
            elif h.page==2 and h.view[2]<4:
                from art import MODES
                text=(Path(h.current['path']).name+'   ·   ' if h.current else '')+MODES[2][h.view[2]]
                import real_alpha
                reason=real_alpha.failures(h).get((h.current or {}).get('id'))
                if reason:
                    short=reason.split(' · ',1)[-1]
                    self.badge(p,left+10,self.height()-38,p.fontMetrics().elidedText(
                        tr(short),Qt.TextElideMode.ElideRight,int(width)-40),'#efb96b')
                if h.view[2] in (2,3):
                    if failed:=real_alpha.failures(h):
                        text+='  ·  配准失败，未采用' if len(failed)>=sum(p["enabled"] for p in h.rows) else '  ·  仅成功片预览，未采用'
                    elif real_alpha.preview_data(h):text+='  ·  预览'
                    elif h.view[2]==3 and not h.doc['ha']:text='底图  ·  尚未融合 Hα'
            elif h.page==3 and h.view[3]<3:
                text=f'{round(z*100*dpr)}%   ·   '+(src.path.name if key=='file' and h.view[3]<2 else '合成预览')
            elif h.page==4:
                from output_preview import caption
                text=caption(h)
        if h.page==1 and not loader.loading and not loader.problem:
            preview=h.doc['pano']
            base=h.doc['base']
            if preview and str(src.path)==preview['path']:
                text='拼接预览'
                self.badge(p,left+width-10,8,'已采用' if adopted(h.doc) else '待采用',
                           '#65d5ac' if adopted(h.doc) else '#efb96b',right=True)
                self.badge(p,left+width-92,8,f'{src.bits} 位概览',right=True)
        self.badge(p,left+10,8,p.fontMetrics().elidedText(tr(text),Qt.TextElideMode.ElideMiddle,int(width)-38))
        p.restore()
