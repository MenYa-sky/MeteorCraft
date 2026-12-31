"""Transient V2.1 workspace settings, reset when the active project changes."""


class Session:
    def init_state(self):
        self.page=0
        self.view=[0,0,3,1,2]
        self.panel=0
        self.currentIssue=self.filter=self.pano_pin=self.pano_hover=-1
        self.onlyIssues=self.frames=self.bearing=self.showArea=self.mask=self.wipe=False
        self.gridLines=self.holding=self.meta=self.focused=self.paint_sky=False
        self.show_left=self.show_right=self.show_tray=self.mark=self.rawMarks=self.follow=True
        self.activeNode='0'
        self.positions={}
        self.assetBin='all'
        self.query=self.tool=''
        self._thumb_override=None
        self.ha_base_visible=True
        self.ha_width=None
        self.undo_stack=[]
        self.redo_stack=[]
        self.split=.5

    def card_width(self,w,h):
        if self._thumb_override is not None:return self._thumb_override
        return 94 if w<=590 else 99 if h<=720 else max(104,min(156,round(w*.086)))

    @property
    def thumbnail_width(self):
        return self.card_width(self.width(),self.height())

    @thumbnail_width.setter
    def thumbnail_width(self,value):
        self._thumb_override=value

    def stop_tools(self):
        self.tool=''
        self.holding=self.mask=self.wipe=False
        self.split=.5
        self.canvas.clear_gesture()
        self.blink.stop()
