"""Regression checks for the 1.4 project state boundary and safe rebinding."""

from pathlib import Path
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import tifffile

import ha_registration
import processing
from processing import fresh, save, stamp, verify
from project_geometry import digest, _rebind_geometry
from project_package import ProjectLock
import project_session


class Projects(unittest.TestCase):
    def setUp(self):
        self.root=Path(os.environ['PROJECT82_TEST_ROOT'])/uuid4().hex
        self.store=self.root/'processing'
        self.runs=self.store/'runs'/'example'
        self.runs.mkdir(parents=True)
        self.patches=patch.multiple(processing,STORE=self.store,PROJECTS=self.store/'projects')
        self.patches.start()
        self.addCleanup(self.patches.stop)
        self.source=self.root/'original.tif'
        self.target=self.root/'portable.mcproj'
        tifffile.imwrite(self.source,np.arange(144,dtype=np.uint16).reshape(12,12))
        self.thumb=self.runs/'thumb.png'
        self.thumb.write_bytes(b'preview')
        self.photo=self.row(self.source)
        self.doc=fresh()
        self.doc['photos']=[self.photo]

    def row(self,path,role='meteor'):
        return dict(path=str(path),stamp=stamp(path),id=role,role=role,enabled=True,
                    thumb=str(self.thumb),width=12,height=12,bits=16,orientation=1,icc='',
                    channels=1,feather=12,expansion=0,separation=50,candidates=[])

    def test_save_open_after_removing_local_run(self):
        for i,state in enumerate((0,1,2)):
            self.photo['candidates'].append(dict(id=f'm-{i}',state=state,edited=True,
                                                 polygon=[[1,1],[5,1],[5,5]]))
        base=self.row(self.source,'base')
        self.doc['photos'].append(base)
        self.doc['base']=dict(base,origin='external')
        mask=self.root/'external-ha-mask.tif'
        tifffile.imwrite(mask,np.full((12,12),200,dtype=np.uint8))
        self.doc['ha_mask']=dict(self.row(mask,'ha'),bits=8,target=base['stamp'])
        self.doc['output']['width']=1234
        source_digest=digest(self.source)
        with ProjectLock(self.target) as guard:save(self.doc,path=self.target,guard=guard)
        signature=digest(self.target)
        self.runs.rename(self.root/'old-runs')
        loaded=processing.restore(self.target)
        self.assertEqual(loaded['photos'][0]['candidates'],self.photo['candidates'])
        self.assertEqual(loaded['ha_mask']['target'],loaded['base']['stamp'])
        self.assertEqual(digest(loaded['ha_mask']['path']),digest(mask))
        self.assertEqual(loaded['output']['width'],1234)
        self.assertEqual(loaded['photos'][0]['sha256'],source_digest)
        self.assertEqual(Path(loaded['photos'][0]['path']),self.source)
        self.assertEqual(digest(self.source),source_digest)
        self.assertEqual(digest(self.target),signature)

    def test_corrupt_package_and_atomic_save_failure(self):
        with ProjectLock(self.target) as guard:save(self.doc,path=self.target,guard=guard)
        old=digest(self.target)
        self.photo['thumb']=str(self.runs/'missing')
        with ProjectLock(self.target) as guard:
            with self.assertRaises(OSError):save(self.doc,path=self.target,guard=guard)
        self.assertEqual(digest(self.target),old)
        bad=self.target.with_stem('corrupt')
        with ZipFile(self.target) as source, ZipFile(bad,'x') as out:
            for name in source.namelist():
                data=source.read(name)
                out.writestr(name,b'other!!' if name.endswith('.png') else data)
        with self.assertRaises(ValueError):processing.restore(bad)

    def test_lock_release(self):
        with ProjectLock(self.target):
            with self.assertRaisesRegex(ValueError,'另一个窗口'):ProjectLock(self.target)
        with ProjectLock(self.target):
            self.assertTrue(self.target.parent.is_dir())

    def test_exact_relink_preserves_reviews_and_ha_keys(self):
        new=self.root/'renamed-by-user.tif'
        new.write_bytes(self.source.read_bytes())
        self.photo['candidates']=[dict(id='candidate',polygon=[[1,1],[5,1],[5,5]],state=1,landing=[2,3])]
        base=self.row(self.source,'base')
        ha=self.row(self.source,'ha')
        self.doc['photos'] += [base,ha]
        self.doc['base']=dict(base,origin='external')
        target=self.runs/'ha.tif'
        target.write_bytes(new.read_bytes())
        self.doc['ha']=dict(self.row(target),emission=str(target),info={'ha':dict(p95=0.,ratio=1.,model={'kind':'identity'})})
        self.doc['ha']['info']['ha']['model_key']=ha_registration.model_key(self.doc,ha)
        self.doc['ha']['draft_key']=ha_registration.draft_key(self.doc)
        pairs=[dict(source=[1,1],target=[1,1])]
        self.photo.update(pairs=pairs,alignment=dict(method='relative',manual=True,source=self.photo['stamp'],
                          target=self.doc['ha']['stamp'],matrix=np.eye(3).tolist(),p95=0.,pairs=pairs))
        self.assertTrue(project_session.relink_file(self.doc,self.photo,new))
        moved=self.doc['photos'][0]
        self.assertEqual(moved['alignment']['source'],stamp(new))
        self.assertEqual(moved['pairs'],pairs)
        self.assertEqual(moved['candidates'][0]['landing'],[2,3])
        self.assertTrue(ha_registration.adopted_current(self.doc))
        self.assertEqual(self.doc['ha']['info']['ha']['model_key'],ha_registration.model_key(self.doc,self.doc['photos'][2]))
        self.assertEqual(self.doc['base']['stamp'],stamp(new))
        with ProjectLock(self.target) as guard:save(self.doc,path=self.target,guard=guard)
        reopened=processing.restore(self.target)
        self.assertTrue(ha_registration.adopted_current(reopened))

    def test_new_geometry_preserves_old_until_confirmed(self):
        base=self.row(self.source,'base')
        self.doc['base']=dict(base,origin='external')
        self.photo['candidates']=[dict(id='track',polygon=[[2,2],[8,2],[8,6]],state=1,landing=[3.,2.])]
        changed=self.root/'different.tif'
        tifffile.imwrite(changed,np.zeros((12,12),dtype=np.uint16))
        new=dict(self.row(changed,'base'),origin='external')
        ctx=SimpleNamespace(verify=verify)
        with self.assertRaisesRegex(ValueError,'已保留原底图'):
            processing.replace_base(self.doc,new,ctx=ctx)
        self.assertEqual(self.doc['base']['stamp'],base['stamp'])
        self.assertEqual(self.photo['candidates'][0]['landing'],[3.,2.])
        processing.replace_base(self.doc,new,ctx=ctx,allow_reset=True)
        self.assertEqual(self.doc['base']['stamp'],new['stamp'])
        self.assertEqual(self.photo['candidates'][0]['state'],1)
        self.assertNotIn('landing',self.photo['candidates'][0])

    def test_read_official_package_with_stitch_review(self):
        import project_transfer
        from test_project8 import Context
        from meteorcraft_ui.application import project_package
        from meteorcraft_ui.backend.project import ProjectBackend

        rgb=self.root/'official-original.tif'
        tifffile.imwrite(rgb,np.ones((30,32,3),dtype=np.uint16),photometric='rgb')
        signed=stamp(rgb)
        polygon=[[1,1],[10,1],[10,10],[1,10]]
        edited=[[1,2],[10,2],[10,10],[1,10]]
        review=[dict(id='m1',source=polygon,outline=edited,decision='accepted'),
                dict(id='m2',source=polygon,decision='rejected'),
                dict(id='manual:0',source=polygon,decision='pending')]
        document=dict(schema_version=1,name='正式版审阅验证',
                      sources=[dict(id='original',path=str(rgb),usage='meteor',
                                    binding=['relative-homography-v1',signed,signed],
                                    stitch_alignment=dict(camera=dict(size=[32,30]),candidates=review))],
                      meteorcraft_ui={})
        assets=self.root/'official-files'
        assets.mkdir()
        package=self.root/'official.mcproj'
        with project_package.stage_package(package,document,assets) as staged:
            staged.replace(package)
        if processing.is_portable_project(package):self.fail('错误识别旧项目为 1.4')
        context=Context(self.root,'import')
        imported=fresh()
        api=ProjectBackend(Path(os.environ['PROJECT8_ENGINE']))
        baseline=digest(package)
        project_transfer.import_copy(imported,api,context,package)
        records=imported['photos'][0]['candidates']
        self.assertEqual(imported['photos'][0]['legacy_id'],'original')
        self.assertEqual([row['state'] for row in records],[1,2,0])
        self.assertEqual(records[0]['polygon'],edited)
        self.assertEqual(records[0]['original_polygon'],polygon)
        self.assertTrue(records[-1]['manual'])
        self.assertEqual(digest(package),baseline)

    def _legacy_geometry_and_sky_attachment(self, local, recipe=False):
        import project_transfer
        from test_project8 import Context
        import processing_worker
        from meteorcraft_ui.application import project_package
        from meteorcraft_ui.backend.project import ProjectBackend
        from meteor_align import desktop_framing,desktop_stitch,stitch_meteor,target_sky
        import json

        assets=self.root/'formal-assets'
        assets.mkdir()
        rgb=np.ones((30,32,3),dtype=np.uint16)
        preview=assets/'overview.tif'
        tifffile.imwrite(preview,rgb,photometric='rgb')
        originals=[self.root/f'strip-{i}.tif' for i in range(2)]
        for path in originals:tifffile.imwrite(path,rgb,photometric='rgb')
        pto=assets/'geometry.pto'
        content=b'p f2 w32 h30 v90\n'
        for path in originals:content+=f'i w32 h30 v52 n"{path.as_posix()}"\n'.encode('utf-8')
        content+=b'c n0 N1 x10 y9 X12 Y9 t0\n'
        content+=desktop_stitch._COMPOSITION_INFO+json.dumps(dict(bounds=[[0,0],[31,29]],
            layers=[[32,30],[32,30]],wrap=False)).encode('ascii')+b'\n'
        pto.write_bytes(content)
        record=dict(image=str(preview),flavor='desktop_stitch',size=[32,30],native_size=[64,60],
                    image_signature=stamp(preview),
                    stitch_geometry=dict(sources=[stamp(path) for path in originals],pto=stamp(pto)))
        origin=record
        meteor=self.root/'meteor-legacy.tif'
        tifffile.imwrite(meteor,rgb,photometric='rgb')
        if local:
            edges=np.array([[1.,1.],[29.,2.],[30.,28.],[2.,27.]])
            values=dict(desktop_framing.DEFAULT,yaw=7.,roll=5.,zoom=1.1)
            spec=desktop_framing.make_spec(content,[64,60],edges,values)
            composed=assets/'local.pto'
            composed.write_bytes(desktop_framing.pack(content,spec))
            w,h=spec['target']['size']
            local_image=assets/'local.tif'
            tifffile.imwrite(local_image,np.ones((h,w,3),dtype=np.uint16),photometric='rgb')
            record=dict(record,image=str(local_image),image_signature=stamp(local_image),
                        size=[w,h],native_size=spec['native'],local_framing=values,
                        local_origin=origin,stitch_geometry=dict(record['stitch_geometry'],pto=stamp(composed)))
        else:
            w,h=32,30
        chart,_,deps=stitch_meteor.geometry(record)
        model=dict(chart=chart,camera=dict(size=[32,30],kind='rectilinear',focal=28.,
                                          orientation=np.eye(3).tolist(),params=[0.]*8))
        stars=[[8.,9.],[11.,12.],[17.,10.],[14.,16.],[20.,20.],[22.,15.]]
        predicted=stitch_meteor.forward(stars,model).tolist()
        model.update(base_identity=stitch_meteor.base_identity(record,chart,deps),geometry_signature=deps[0],
                     holdout=[dict(source=a,target=b,predicted=b) for a,b in zip(stars,predicted)])
        polygon=[[10.,9.],[17.,10.],[17.,13.],[10.,12.]]
        positions=stitch_meteor.forward(polygon,model)
        model['candidates']=[dict(id='verified-track',source=polygon,target=positions.tolist(),decision='accepted')]
        meteor_row=dict(id='legacy-meteor',path=str(meteor),usage='meteor',
                        stitch_alignment=model,binding=['relative-homography-v1',stamp(meteor),record['image_signature']],
                        metrics=dict(holdout_stars=len(stars),holdout_p95_px=0.),calibration=dict(mode='stitch_spherical'))
        pixels=np.zeros((h,w),dtype=np.uint8)
        pixels[:9,:]=255
        mask=target_sky.reviewed_mask(record,target_sky.png_bytes(pixels))
        document=dict(schema_version=1,reference=record['image'],name='附件验证',
                      sources=[*[dict(id=f'original-{i}',path=str(path),usage='base') for i,path in enumerate(originals)],
                               meteor_row],
                      meteorcraft_ui=dict(selected_reference=record,target_sky_mask=mask))
        if recipe:
            from meteor_align import ha_adoption,ha_recipe
            from meteor_align.reuse_cache import fingerprint

            narrow=self.root/'adopted-narrow.tif'
            nw,nh=record['native_size']
            tifffile.imwrite(narrow,np.full((nh,nw),24000,dtype=np.uint16),photometric='minisblack')
            source=stamp(narrow)
            settings=dict(strength=70,protection=0,overlap='max',region=None,mask_path=None,
                          project_mask=True,suppress_background=False)
            hrow=dict(path=str(narrow),signature=source[1:],mode='identity',model={'kind':'identity'},
                      include=True,separation=50,background_samples=[],status='ready')
            draft=fingerprint([[[hrow[k] for k in ('signature','mode','model','background_samples')]],
                               dict(settings,mask_digest=mask['digest'])])
            def grid(size):
                pitch,offset=target_sky.coordinates(Path(record['stitch_geometry']['pto'][0]).read_bytes(),size)
                return [pitch,offset.tolist()]
            effect=dict(kind='panorama_recipe_v1',panorama=record,reference=ha_adoption.reference_binding(record),
                        layers=[dict(source=source,model={'kind':'identity'},separation=50,background_samples=[])],
                        sky_mask=mask,size=record['native_size'],grid=grid(record['native_size']),
                        preview_grid=grid(record['size']),settings=settings,mask_signature=None,draft=draft)
            with ha_recipe.sampling(effect,lambda: False) as sampler:
                expected=sampler.paint(sampler.preview_pixels,(0,0),(0,0,w,h),effect['preview_grid'])
            self.assertTrue(np.any(expected[...,0]>1))
            document['sources'].append(dict(id='legacy-ha',path=str(narrow),usage='ha'))
            document['meteorcraft_ui'].update(ha=dict(layers=[hrow],settings=settings),ha_adoption=effect)
        package=self.root/'formal-geometry.mcproj'
        with project_package.stage_package(package,document,assets) as staged:
            staged.replace(package)
        context=Context(self.runs,'legacy')
        context.describe=processing_worker.describe
        context.cancelled=lambda: False
        def thumbnail(api,path):
            with patch.object(processing_worker,'out',context.out):
                return processing_worker.thumbnail(api,path)
        context.thumbnail=thumbnail
        imported=fresh()
        api=ProjectBackend(Path(os.environ['PROJECT8_ENGINE']))
        project_transfer.import_copy(imported,api,context,package)
        self.assertEqual(imported['base']['origin'],'pano')
        self.assertTrue(imported['base']['adopted_preview'])
        self.assertEqual(imported['pano']['native'],record['native_size'])
        located=next(row for row in imported['photos'] if row['role']=='meteor')
        self.assertEqual(located['alignment']['method'],'sphere',imported['issues'])
        self.assertAlmostEqual(located['alignment']['p95'],0.)
        self.assertEqual(located['candidates'][0]['state'],1)
        self.assertTrue(np.allclose(stitch_meteor.forward(polygon,located['alignment']['model']),positions,
                                    atol=1e-8,rtol=0))
        if local:
            saved=imported['pano']['frame_origin']
            self.assertEqual(digest(saved['geometry']),digest(pto))
            self.assertEqual(digest(saved['path']),digest(preview))
        self.assertTrue(imported['sky']['confirmed'])
        self.assertTrue(np.array_equal(tifffile.imread(imported['sky']['tiff']['path']),pixels))
        if recipe:
            self.assertIsNotNone(imported['ha'],imported['issues'])
            self.assertEqual(imported['ha']['legacy_adoption']['kind'],'panorama_recipe')
            self.assertTrue(ha_registration.adopted_current(imported))
            self.assertTrue(np.array_equal(tifffile.imread(imported['ha']['path']),expected))
        with ProjectLock(self.target) as guard:save(imported,path=self.target,guard=guard)
        self.runs.rename(self.root/'archived-runs')
        loaded=processing.restore(self.target)
        self.assertEqual(digest(loaded['pano']['geometry']),digest(composed if local else pto))
        self.assertTrue(np.array_equal(tifffile.imread(loaded['sky']['tiff']['path']),pixels))
        if recipe:
            self.assertTrue(ha_registration.adopted_current(loaded))
            self.assertTrue(np.array_equal(tifffile.imread(loaded['ha']['path']),expected))

    def test_legacy_geometry_and_sky_attachment(self):
        self._legacy_geometry_and_sky_attachment(False)

    def test_legacy_local_framing_preserves_signed_sphere_location(self):
        self._legacy_geometry_and_sky_attachment(True)

    def test_legacy_ha_panorama_recipe_uses_frozen_native_grid(self):
        self._legacy_geometry_and_sky_attachment(False,recipe=True)

    def test_legacy_adopted_gain_pixels_survive_portable_save(self):
        import project_transfer
        from test_project8 import Context
        import processing_worker
        from meteorcraft_ui.application import project_package
        from meteorcraft_ui.backend.project import ProjectBackend
        from meteor_align import ha_adoption

        assets=self.root/'gain-assets'
        assets.mkdir()
        rgb=np.arange(30*32*3,dtype=np.uint16).reshape(30,32,3)+10000
        base=self.root/'gain-base.tif'
        tifffile.imwrite(base,rgb,photometric='rgb')
        plane=assets/'adopted.tif'
        tifffile.imwrite(plane,np.tile(np.arange(32,dtype=np.uint16)*1800,(30,1)),photometric='minisblack')
        adopted=dict(image=str(base),image_signature=stamp(base),size=[32,30],flavor='external')
        effect=dict(plane=stamp(plane),size=[32,30],grid=[1.,[0.,0.]],
                    reference=ha_adoption.reference_binding(adopted))
        expected=ha_adoption.enhanced(rgb,effect,(0,0,32,30))
        document=dict(schema_version=1,reference=str(base),name='采用 Hα',
                      sources=[],meteorcraft_ui=dict(selected_reference=adopted,ha_adoption=effect))
        package=self.root/'formal-gain.mcproj'
        with project_package.stage_package(package,document,assets) as staged:
            staged.replace(package)
        context=Context(self.runs,'gain')
        context.describe=processing_worker.describe
        context.cancelled=lambda:False
        def thumbnail(api,path):
            with patch.object(processing_worker,'out',context.out):
                return processing_worker.thumbnail(api,path)
        context.thumbnail=thumbnail
        imported=fresh()
        api=ProjectBackend(Path(os.environ['PROJECT8_ENGINE']))
        package_digest=digest(package)
        project_transfer.import_copy(imported,api,context,package)
        self.assertIsNotNone(imported['ha'],imported['issues'])
        self.assertEqual(imported['ha']['legacy_adoption']['kind'],'gain_plane')
        self.assertTrue(np.array_equal(tifffile.imread(imported['ha']['path']),expected))
        self.assertEqual(digest(package),package_digest)
        with ProjectLock(self.target) as guard:save(imported,path=self.target,guard=guard)
        self.runs.rename(self.root/'archived-gain-runs')
        loaded=processing.restore(self.target)
        self.assertTrue(np.array_equal(tifffile.imread(loaded['ha']['path']),expected))
        plane_after=loaded['ha']['legacy_adoption']['effect']['plane']
        self.assertEqual(stamp(plane_after[0]),plane_after)
        import delivery
        dimensions=loaded['base']['width'],loaded['base']['height']
        self.assertEqual(delivery._legacy(loaded,context,dimensions,False,[])['kind'],'gain_plane')
        for size,channel in ((dimensions,True),((dimensions[0]+1,dimensions[1]),False)):
            with self.assertRaisesRegex(ValueError,'增益平面'):
                delivery._legacy(loaded,context,size,channel,[])

    def test_recovery_snapshot_retired_only_after_save(self):
        home=self.root/'recovery'
        path=home/(uuid4().hex+'.json')
        host=SimpleNamespace(doc=self.doc,saved_doc=fresh(),preferences={'recovery':True},closing=False,
                             recovery_record=None,recovery_lock=None,recovery_origin=None,recovery_path=path,
                             recovery_source=None,recovery_writer=project_session.RecoveryWriter(),notice=self.fail)
        with patch.object(project_session,'HOME',home):
            project_session.snapshot(host)
            self.assertTrue(host.recovery_writer.result.result(timeout=5)[1])
            self.assertTrue(path.is_file())
            recovered=processing.restore(path,recovery=True)
            restored,=recovered['photos']
            self.assertEqual(restored['path'],self.photo['path'])
            self.assertEqual(restored['stamp'],self.photo['stamp'])
            self.assertEqual(restored['sha256'],digest(self.source))
            self.assertEqual(Path(restored['thumb']).read_bytes(),self.thumb.read_bytes())
            with self.assertRaisesRegex(ValueError,'另一个窗口'):ProjectLock(path)
            self.assertTrue(path.is_file())
            project_session.retire(host)
        self.assertFalse(path.exists())
        with ProjectLock(path):self.assertFalse(path.exists())

    def test_hugin_path_rebind_changes_no_camera_parameters(self):
        old=stamp(self.source)
        relocated=self.root/'moved.tif'
        relocated.write_bytes(self.source.read_bytes())
        new=stamp(relocated)
        old_name=self.source.as_posix().encode('utf-8')
        new_name=relocated.as_posix().encode('utf-8')
        data=b'p f2 w12 h12 v360\ni w12 h12 v85 n"'+old_name+b'"\n# comment'
        self.assertEqual(_rebind_geometry(data,[old],{tuple(old):new}),data.replace(old_name,new_name))

    def test_resampling_keeps_nominal_coordinates_and_review(self):
        old=self.row(self.source,'base')
        old.update(origin='pano',adopted_pano={'sources':['a','b']})
        self.doc['base']=old
        pairs=[dict(source=[3,4],target=[3,4])]
        self.photo.update(pairs=pairs,alignment=dict(method='relative',manual=True,pairs=pairs,
                          source=self.photo['stamp'],target=old['stamp'],p95=1.,matrix=np.eye(3).tolist()))
        self.photo['candidates']=[dict(id='track',state=1,polygon=[[1,1],[7,1],[7,7]],landing=[1,2])]
        output=self.runs/'native.tif'
        tifffile.imwrite(output,np.zeros((24,24),dtype=np.uint16))
        new=dict(old,path=str(output),stamp=stamp(output),width=24,height=24)
        ctx=SimpleNamespace(verify=verify)
        with patch('project_geometry._geometry',return_value=b'geometry'), patch('project_geometry._grid',return_value=(2.,(.5,.5))):
            processing.replace_base(self.doc,new,ctx=ctx)
        moved=self.doc['photos'][0]
        self.assertEqual(moved['pairs'],[dict(source=[3,4],target=[6.5,8.5])])
        self.assertEqual(moved['alignment']['target'],stamp(output))
        self.assertEqual(moved['alignment']['matrix'],[[2.,0.,.5],[0.,2.,.5],[0.,0.,1.]])
        self.assertEqual(moved['candidates'][0]['landing'],[2.,4.])
        self.assertEqual(moved['candidates'][0]['state'],1)


if __name__=='__main__':
    unittest.main()
