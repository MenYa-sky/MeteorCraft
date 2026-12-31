"""Headless V2.1 regression test on a real 40-TIFF project (read-only input)."""
from pathlib import Path
import os
import sys
import time

os.environ["QT_QPA_PLATFORM"]="offscreen"
from main import application,Window,Qt
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QAbstractButton,QListWidget,QMenu,QSlider
from PyQt6.QtTest import QTest
import processing
import project_session
import task_center


def verify_blank(window, index=0):
    from PyQt6.QtCore import QPoint
    from real_source import _Reel
    w,c=window,window.canvas
    left=Qt.MouseButton.LeftButton
    reel=lambda:w.tray.findChild(_Reel)
    def select():
        QTest.mouseClick(reel().cards[index],left)
        QTest.qWait(85)
        assert w.view[1]==0 and w.pano_pin>=0 and reel().current is reel().cards[index]
    def check():
        QTest.qWait(45)
        assert w.pano_pin==w.pano_hover==-1 and not reel().current
        assert not any(card.selected for card in reel().cards)
        assert w.indices[1]==index and w.view[1]==0 and not c.last_error
    select()
    edge=QPoint(8,8)
    QTest.mouseClick(c,left,pos=c.rect().center())
    assert w.pano_pin>=0
    QTest.mousePress(c,left,pos=edge)
    QTest.mouseMove(c,QPoint(24,12))
    QTest.mouseRelease(c,left,pos=QPoint(24,12))
    assert w.pano_pin>=0
    QTest.mouseClick(c,left,pos=edge)
    check()
    select()
    x,y,z,*_=c.geometry_for('file')
    src=c.loader.source
    corner=QPoint(round(x+z*src.width*.04),round(y+z*src.height*.04))
    assert c.rect().contains(corner)
    QTest.mouseClick(c,left,pos=corner)
    check()
    select()
    r=reel()
    QTest.mouseClick(r.widget(),left,pos=QPoint(r.horizontalScrollBar().value()+4,3))
    check()


def verify_zoom(window, wait):
    """The live chart and wheel must share a camera, without clipping the surroundings."""
    from PyQt6.QtCore import QPoint,QPointF
    from PyQt6.QtGui import QWheelEvent
    from PyQt6.QtWidgets import QApplication
    import numpy as np
    canvas=window.canvas
    pano=canvas.panorama
    window.set_zoom(0)
    sliders={s.accessibleName():s for s in window.findChildren(QSlider) if s.isVisible()}
    sliders['画面旋转'].setValue(-511)
    sliders['缩放'].setValue(230)
    wait(lambda:pano.rendered_revision==pano.revision and pano.proxy)
    assert pano.proxy['surroundings'] and not pano.gpu_failed
    assert canvas.content_bounds('file')==pano.proxy['content']
    assert tuple(pano.proxy['size'])==canvas.dimensions('file')
    dpr=canvas.devicePixelRatioF()
    x,_,z,*_=canvas.geometry_for('file')
    left,right=round(x*dpr),round((x+z*pano.proxy['size'][0])*dpr)
    assert 0<left<right<canvas.width()*dpr
    full=canvas.gpu.read(True).copy()
    context=pano.proxy.pop('surroundings')
    try:
        canvas.repaint()
        output=canvas.gpu.read(True).copy()
        assert np.array_equal(full[:,left+2:right-2],output[:,left+2:right-2])
        assert np.any(full[:,:left-2]!=output[:,:left-2])
        assert np.any(full[:,right+2:]!=output[:,right+2:])
    finally:
        pano.proxy['surroundings']=context
        canvas.update()
    for step in (-1,1):
        pt=QPointF(canvas.width()*.31,canvas.height()*.61)
        before=canvas.image_point('file',pt)
        revision=pano.revision
        event=QWheelEvent(pt,pt,QPoint(),QPoint(0,step*120),Qt.MouseButton.NoButton,
                          Qt.KeyboardModifier.NoModifier,Qt.ScrollPhase.ScrollUpdate,False)
        QApplication.sendEvent(canvas,event)
        QTest.qWait(60)
        assert pano.revision==revision and not window.task
        assert np.allclose(before,canvas.image_point('file',pt),rtol=0,atol=1e-8)
        assert window.zoom_label.text()==f"{round(canvas.geometry_for('file')[2]*dpr*100)}%"
    sliders['缩放'].setValue(100)
    window.set_zoom(0)


def verify(project):
    app=application()
    window=Window()
    window.confirm_leave=lambda:True
    window.preferences.update(auto_sky=False,recovery=False)
    window.resize(1920,1080)
    window.show()
    canvas=window.canvas
    task_center.RECORDS=processing.WORK/'feedback85'/'tasks'
    project_session.HOME=processing.WORK/'feedback85'/'recovery'

    def wait(condition):
        end=time.monotonic()+90
        while not condition():
            if time.monotonic()>end:raise AssertionError((window.status,canvas.last_error))
            QTest.qWait(5)
        QTest.qWait(20)

    def button(text):
        item,=[b for b in window.findChildren(QAbstractButton) if b.isVisible() and b.text()==text]
        return item

    try:
        doc=processing.restore(project)
        paths=[str(processing.verify(row)) for row in doc['photos']]
        assert len(paths)==40
        wait(lambda:canvas.first is not None)
        for text in ('文件','编辑','视图','工作区','帮助','导入素材'):
            origin=button(text)
            origin.click()
            app.processEvents()
            popup=app.activePopupWidget()
            assert isinstance(popup,QMenu)
            QTest.keyClick(popup,Qt.Key.Key_Escape)
            app.processEvents()
            assert not origin.isDown() and not origin.underMouse()

        window.submit('scan',role='pano',paths=paths,classify_images=True)
        quick=window.task
        wait(lambda:not window.task)
        assert quick.metadata_only and len(window.rows)==40 and not window.last_error
        assert all('thumb' not in p and 'classification_suggestion' not in p for p in window.rows)
        window.choose(4)
        wait(lambda:canvas.loader.source and str(canvas.loader.source.path)==paths[4])
        # The independent classifier must yield to browsing and cancel separately.
        bg=window.classifier
        wait(lambda:(bg.job and bg.done) or bg.failure)
        assert not bg.failure and not window.task
        assert not hasattr(window,'indicator') or not window.indicator.isVisible()
        assert window.indices[0]==4
        errors=[]
        def cancel_background():
            dialog=app.activeModalWidget()
            cancel=next((b for b in dialog.findChildren(QAbstractButton) if b.text()=='取消分类'),None)
            if cancel:cancel.click()
            else:errors.append('no background cancel action')
            dialog.reject()
        QTimer.singleShot(40,cancel_background)
        window.jobs()
        assert not errors and not bg.pending and not bg.job and len(window.rows)==40
        assert any(p.get('classification_suggestion') for p in window.rows)
        # Exercise both progress views on an explicitly requested analysis.
        from copy import deepcopy
        before=deepcopy(window.doc)
        window.submit('classify',ids=[p['id'] for p in window.rows])
        button('收起').click()
        window.tasks.click()
        assert window.indicator.isVisible()
        errors=[]
        def close_center():
            dialog=app.activeModalWidget()
            if window.indicator.isVisible():errors.append('duplicate progress')
            if window.indicator.title.text() not in dialog.findChild(QListWidget).item(0).text():
                errors.append('elapsed mismatch')
            dialog.reject()
        QTimer.singleShot(0,close_center)
        button('任务中心').click()
        assert not errors,errors
        window.cancel()
        wait(lambda:not window.task)
        assert window.doc==before and not window.task

        window.replace_document(doc)
        window.go(1)
        window.panel=1
        wait(lambda:canvas.loader.source and not canvas.loader.loading)
        verify_blank(window)
        verify_zoom(window,wait)
        slider=next(b for b in window.findChildren(QSlider)
                    if b.isVisible() and b.accessibleName()=='画面旋转')
        pano=canvas.panorama
        for angle in (123,-456,789):
            slider.setValue(angle)
            QTest.qWait(550)
            assert not window.task and pano.changing
        wait(lambda:pano.rendered_revision==pano.revision)
        window.go(0)
        window.go(1)
        assert pano.changing and not window.task
        window.undo()
        wait(lambda:not pano.changing)
        window.coverage()
        QTest.qWait(80)
        assert not canvas.last_error
        print('PASS · menus, quick intake, restore, cancellation, framing and seams')
    finally:
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        window.destroyed.connect(app.quit)
        QTimer.singleShot(0,window.close)
        app.exec()
        from theme import themed_icon
        from art import _render_icon
        themed_icon.cache_clear()
        _render_icon.cache_clear()


if __name__=='__main__':
    verify(Path(sys.argv[1]).resolve(strict=True))
