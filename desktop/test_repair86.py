"""Regressions for history boundaries and verified task checkpoints."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import os
import numpy as np

import background_classification
import material_classification
import processing
import task_center
from source_checkpoint import Signals


class Repair(TestCase):
    def test_clear_sky_contours_and_holes(self):
        from processing_view import sample_inside
        layer=dict(outlines=[[(1,1),(9,1),(9,9),(1,9)],[(4,4),(6,4),(6,6),(4,6)]])
        self.assertTrue(sample_inside(layer,2,2,12,12))
        self.assertFalse(sample_inside(layer,5,5,12,12))
        self.assertFalse(sample_inside(layer,10,8,12,12))
        self.assertFalse(sample_inside({},2,2,12,12))
        self.assertTrue(sample_inside(dict(bbox=(1,1,4,4)),3,2,12,12))

    def test_fit_source_threads_and_interrupted_read(self):
        from concurrent.futures import ThreadPoolExecutor
        from pano_preview import FramedSource
        calls=[]
        def render(folder,box,cancelled,budget):
            calls.append(box)
            if len(calls)==1:raise InterruptedError()
            return np.arange(48,dtype=np.uint16).reshape(3,4,4)
        source=FramedSource(NS(size=(4,3),render=render))
        def read(box):
            return source.render(self.root,box,lambda:False,None)
        with self.assertRaises(InterruptedError):
            read((0,0,1,1))
        self.assertIsNone(source.image)
        with ThreadPoolExecutor(2) as pool:
            a,b=pool.map(read,[(0,0,2,3),(2,0,4,3)])
        self.assertEqual(calls,[(0,0,4,3)]*2)
        self.assertFalse(a.flags.writeable or b.flags.writeable)
        np.testing.assert_array_equal(np.concatenate([a,b],axis=1).ravel(),np.arange(48))

    def setUp(self):
        cache=TemporaryDirectory(dir=os.environ.get('METEORCRAFT_TEST_CACHE_ROOT'))
        self.addCleanup(cache.cleanup)
        self.root=Path(cache.name)
        self.src=self.root/'frame.tif'
        self.src.write_bytes(b'stamp')
        self.row=dict(id='1',path=str(self.src),stamp=processing.stamp(self.src),role='pano',
                      enabled=True,classification_pending=True,content_role='unclassified')

    def test_no_follow_import_parent_and_drag(self):
        import intake,drop_import,stat
        original=Path.lstat
        root=self.root
        def lstat(p):
            if p==root:return NS(st_mode=stat.S_IFDIR,st_file_attributes=0x400)
            return original(p)
        with patch.object(Path,'lstat',lstat):
            with self.assertRaisesRegex(ValueError,'目录联接'):
                intake.header(self.src,'pano')
        with patch.object(Path,'is_junction',lambda p:p==root):
            self.assertEqual(drop_import.collect_tiffs([self.src]),[])

    def test_slow_foreground_read_defers_thumbnail_until_idle(self):
        import thumbnails
        from unittest.mock import Mock
        loader=NS(loading=True)
        host=NS(canvas=NS(loaders={'file':loader}))
        widget=NS(window=lambda:host)
        target=NS(visible=lambda:True,parent=lambda:widget)
        from threading import Event
        cache=NS(pending={'photo':[target]},active=set(),retry=Mock(),pool=Mock(),notify=Mock(),closing=Event())
        cache.retry.isActive.return_value=False
        with patch.object(thumbnails.sip,'isdeleted',return_value=False):
            thumbnails._Cache.pump(cache)
            cache.retry.start.assert_called_once()
            cache.pool.submit.assert_not_called()
            loader.loading=False
            thumbnails._Cache.pump(cache)
            cache.pool.submit.assert_called_once_with(thumbnails.decode,'photo',cache.closing.is_set)
            cache.closing.set()
            cache.active.clear()
            thumbnails._Cache.pump(cache)
            cache.pool.submit.assert_called_once()

    def test_zone_maps_only_shared_with_matching_solve_and_dimensions(self):
        from pano_preview import ZoneMaps
        def mapper(*args):
            return NS(mm=object(),alts=object(),fov=args[5])
        make=ZoneMaps(mapper)
        zones,rotation=object(),object()
        def request(size=9,r=rotation,z=zones,fov=1):
            return make([NS(shape=(size,10,3))],r,{},'local',(10,10),fov,z)
        a,b=request(),request(fov=2)
        self.assertIsNot(a,b)
        self.assertIs(a.mm,b.mm)
        self.assertIs(a.alts,b.alts)
        self.assertEqual(b.fov,2)
        self.assertIsNot(a.mm,request(z=None).mm)
        self.assertIsNot(a.mm,request(r=object()).mm)
        self.assertIsNot(request().mm,request(size=8).mm)
        self.assertIsNot(request().mm,request(z=object()).mm)

    def test_import_report_project_roundtrip(self):
        doc=processing.fresh()
        doc['import_summary']='新增 2 · 共用 1 · 重复 1 · 失败 0'
        path=processing.save(doc,path=self.root/'report.mcproj')
        self.assertEqual(processing.restore(path)['import_summary'],doc['import_summary'])
        with self.assertRaises(ValueError):
            processing.validate(dict(doc,import_summary={}))

    def test_unidentified_same_name_is_not_a_relink(self):
        import project_transfer
        self.assertFalse(project_transfer._matches_source(self.src,{}, {},processing))
        self.assertTrue(project_transfer._matches_source(self.src,{'image_signature':processing.stamp(self.src)}, {},processing))

    def test_empty_checkpoint_does_not_offer_resume(self):
        import project_resume as resume
        path=self.root/'checkpoint.json'
        processing.write_json(path,{})
        self.assertFalse(resume.has_progress(self.root))
        processing.write_json(path,{'layer.tif':'digest'})
        self.assertTrue(resume.has_progress(self.root))

    def test_required_export_sources_respect_layer_and_selection(self):
        from project_resume import required_photos
        track=dict(self.row,id='2',role='meteor',offline='离线',candidates=[{'state':1}])
        extra=dict(self.row,id='3',offline='离线')
        doc=dict(photos=[self.row,track,extra],base={'adopted_pano':{'sources':['1']}},
                 output={'include':['base']})
        self.assertEqual(list(required_photos(doc)),[self.row])
        doc['output']['include'].append('layerOnly')
        self.assertEqual(list(required_photos(doc)),[self.row,track])
        track['candidates'][0]['state']=0
        self.assertEqual(list(required_photos(doc)),[self.row])

    def test_terrain_must_be_identifiable(self):
        import ha_registration
        d=dict(use_sky=True,sky=dict(confirmed=True,tiff={'path':'sky'}))
        self.assertIsNone(ha_registration.mask_row(d))
        d['sky']['source']='导入遮罩'
        self.assertEqual(ha_registration.mask_row(d),d['sky']['tiff'])
        d['sky']['terrain']=dict(path='land')
        self.assertEqual(ha_registration.mask_row(d),d['sky']['terrain'])

    def test_generation_reenables_shader(self):
        from pano_view import PanoramaInteraction
        calls=[]
        gpu=NS(resets=1,dims=(80,40),panorama=lambda *a,**kw:calls.append(a))
        src=NS(uid=(1,),framing_encoding=None,overview=object(),check=lambda:None)
        canvas=NS(gpu=gpu,badge=lambda *a:None,loader=NS(source=src,loading=False,problem=None),geometry_for=lambda k:(0,0,1))
        obj=NS(visible_proxy=lambda _:True,canvas=canvas,proxy_image=None,record=dict(stamp=[1]),
               proxy=dict(spec={},native=(80,40),size=(80,40),wrap=False,revision=1),gpu_failed=True,gpu_frames=0,
               gpu_generation=(id(gpu),1),host=NS(frames=False,pano_pin=-1,pano_hover=-1,gridLines=False,zoom_label=NS(setText=lambda _:None)))
        self.assertFalse(PanoramaInteraction.paint_proxy(obj,None,'file',1))
        gpu.resets+=1
        PanoramaInteraction.paint_proxy(obj,None,'file',1)
        self.assertFalse(obj.gpu_failed)
        self.assertEqual(len(calls),1)

    def test_history_manual_decision_and_shared_source(self):
        doc=processing.fresh()
        doc['photos']=[deepcopy(self.row),dict(self.row,id='2',role='meteor')]
        before=deepcopy(doc)
        future=deepcopy(doc)
        future['photos'][0]['astrometry']={'changed':True}
        material_classification.confirm(doc,doc['photos'][0],'mixed')
        host=NS(doc=doc,undo_stack=[before],redo_stack=[future])
        result=dict(id='1',stamp=self.row['stamp'],fields=dict(content_role='sky'))
        background_classification.propagate(host,self.row,result)
        self.assertEqual([p['content_role'] for p in doc['photos']],['mixed']*2)
        self.assertEqual([p['content_role'] for p in before['photos']],['sky']*2)
        self.assertEqual(future['photos'][0]['content_role'],'unclassified')
        self.assertFalse(any('classification_pending' in p for p in before['photos']))

    def test_skip_retains_layer(self):
        from workbench import ProcessingWindow
        current=dict(ha={'path':'adopted'},fusion=True)
        host=NS(task=None,doc=deepcopy(current),go=lambda page:self.assertEqual(page,3))
        ProcessingWindow.skip(host)
        self.assertEqual(host.doc,current)

    def test_explicit_restore_after_disabled_fusion(self):
        import ha_live
        doc=processing.fresh()
        doc.update(ha={'path':'adopted'},fusion=False,merge={'path':'merged'})
        checkpoints=[]
        host=NS(doc=doc,task=None,go=lambda page:self.assertEqual(page,3),
                checkpoint=lambda:checkpoints.append(deepcopy(doc)))
        for answer in ('No','Yes'):
            with patch.object(ha_live.QMessageBox,'question',
                              return_value=getattr(ha_live.QMessageBox.StandardButton,answer)):
                ha_live.adopt(host)
            self.assertEqual(bool(doc['ha']),answer=='No')
            self.assertEqual(bool(doc['merge']),answer=='No')
        self.assertEqual(len(checkpoints),1)
        self.assertEqual(checkpoints[0]['ha']['path'],'adopted')

    def test_task_scope_rename_vs_copy(self):
        def guard(ino):
            return NS(baseline=((3,ino,5,8),bytes(32)))
        host=NS(last_save=None,task_scope='a'*32)
        with patch.object(task_center,'RECORDS',self.root):
            self.assertFalse(task_center.saved(host,self.src,guard(10)))
            self.assertEqual(host.task_scope,task_center.project_scope(self.root/'moved',guard(10)))
            self.assertNotEqual(host.task_scope,task_center.project_scope(self.root/'copy',guard(11)))
            self.assertNotEqual(task_center.project_scope(),task_center.project_scope())

    def test_dual_detail_keeps_complete_viewport(self):
        from high_detail import plan
        for area in ((1,2,2020,1019),(100,10,1011,1903)):
            l,t,r,b=area
            a,z=plan(area,[],2048,dual=True)
            self.assertEqual(plan(area,[a],2048,dual=True),(a,z))
            self.assertEqual(sum((x-u)*(y-v) for u,v,x,y in (a,z)),(r-l)*(b-t))
            self.assertEqual(plan(area,[],2048),(area,))

    def test_framed_view_keeps_partitions_and_respects_job_limit(self):
        from pano_view import PanoramaInteraction
        requests=[]
        boxes=[(0,0,960,760),(960,0,1920,760)]
        view=NS(lens=None,active=None,stalled=True,pending={},tiles={},failed=set(),level=1,
                record={'frame_origin':{'width':2048}},levels=[1],detail_jobs=2,
                composite=None,meteors=None,external_record=None,
                _detail_boxes=lambda:boxes,_request=lambda *args:requests.append(args))
        PanoramaInteraction._detail(view)
        self.assertEqual(requests,[])
        view.stalled=None
        PanoramaInteraction._detail(view)
        self.assertEqual(requests[-1],('tiles','tile',dict(boxes=list(map(list,boxes)),level=1)))
        for field,value in [('detail_jobs',1),('composite',True),('meteors',True),('external_record',True)]:
            old=getattr(view,field)
            setattr(view,field,value)
            PanoramaInteraction._detail(view)
            self.assertEqual(requests[-1][0],'tile')
            setattr(view,field,old)

    def test_cached_samples_only_when_verified(self):
        ctx=NS(job=self.root,write_json=processing.write_json,space=lambda required:None)
        cache=Signals(ctx,self.root,{'settings':'v1'})
        key=cache.key('m',1)
        a=np.ones((4,7),np.float32)
        pixels=np.ones((4,7,3),np.float32)
        cache.save(key,[(np.s_[2:6,1:8],pixels,a,pixels,a>0)])
        saved=cache.load(key,(8,6))
        self.assertTrue(np.array_equal(saved[0][1],pixels))
        self.assertIsNone(cache.load(key,(7,6)))
        self.assertNotEqual(key,Signals(ctx,self.root,{'settings':'v2'}).key('m',1))
        (self.root/(key+'.bin')).write_bytes(b'damaged')
        self.assertIsNone(cache.load(key,(8,6),sphere=False))

    def test_partial_sphere_is_not_a_checkpoint(self):
        ctx=NS(job=self.root,check=lambda:None,write_json=processing.write_json,space=lambda required:None)
        cache=Signals(ctx,self.root,{})
        def chunks(*args):
            yield np.s_[0:1,0:1], np.ones((1,1),np.float32), np.zeros((1,1,3),np.float32)
            raise InterruptedError()
        with self.assertRaises(InterruptedError):
            list(cache.sphere(chunks)([],self.src,{},None,None,True,(1,1),None))
        self.assertFalse(list(self.root.glob('roi-*')))
