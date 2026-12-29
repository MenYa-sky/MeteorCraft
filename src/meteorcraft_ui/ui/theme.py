"""Visual tokens and application styling for MeteorCraft."""

from PyQt6.QtGui import QColor, QFont, QFontDatabase, QPalette


_DARK_TOKENS = {
    "bg_base": "#141414",
    "bg_home_glow": "#1d1d1d",
    "bg_nav": "#181818",
    "surface_1": "#212121",
    "surface_2": "#282828",
    "surface_3": "#323232",
    "surface_card": "#292929",
    "surface_card_hover": "#2f2f2f",
    "recessed": "#121212",
    "stage_bg": "#090909",
    # Keep image inspection and its overlays stable in both app themes.
    "canvas": "#090909",
    "canvas_checker": "#131313",
    "canvas_text_secondary": "#aaaaaa",
    "canvas_accent": "#f2b35b",
    "canvas_run": "#7cc4e8",
    "canvas_error": "#ff8f8f",
    "canvas_guide": "#aaaaaa",
    "canvas_muted": "#707070",
    "canvas_outline": "#f2f2f2",
    "home_tile": "#191919",
    "highlight_top": "rgba(255,255,255,15)",
    "highlight_strong": "rgba(255,255,255,30)",
    "control_border_width": 2,
    "button_bg": "#323232",
    "button_hover": "#2f2f2f",
    "button_press": "#282828",
    "button_border": "transparent",
    "button_border_top": "rgba(255,255,255,15)",
    "button_border_bottom": "transparent",
    "primary_border": "transparent",
    "primary_border_top": "rgba(255,255,255,30)",
    "primary_border_bottom": "transparent",
    "disabled_bg": "#282828",
    "disabled_border": "transparent",
    "disabled_border_top": "rgba(255,255,255,18)",
    "segment_hover_bg": "#282828",
    "segment_active_bg": "#323232",
    "segment_active_border": "transparent",
    "segment_active_border_top": "rgba(255,255,255,30)",
    "segment_active_border_bottom": "transparent",
    "nav_hover_bg": "#282828",
    "nav_active_bg": "#282828",
    "nav_active_border": "transparent",
    "input_bg": "#121212",
    "input_border": "transparent",
    "panel_border": "transparent",
    "panel_border_top": "rgba(255,255,255,15)",
    "badge_bg": "#282828",
    "badge_border": "transparent",
    "detail_border_width": 0,
    "text_primary": "#f2f2f2",
    "text_secondary": "#aaaaaa",
    "text_tertiary": "#707070",
    "accent": "#f2b35b",
    "accent_hover": "#f7c47c",
    "accent_press": "#d99a42",
    "accent_text": "#f2b35b",
    "accent_outline": "#f2b35b",
    "on_accent": "#2a1a04",
    "accent_subtle": "rgba(242,179,91,28)",
    "accent_selection": "rgba(242,179,91,42)",
    "st_idle": "#8e8e8e",
    "st_run": "#7cc4e8",
    "st_wait": "#f5c451",
    "st_err": "#ff8f8f",
    "st_rev": "#a5b4fc",
    "st_ok": "#6ccb8f",
    "error_button": "rgba(255,143,143,24)",
    "error_button_hover": "rgba(255,143,143,43)",
    "radius_control": 7,
    "radius_group": 10,
    "radius_panel": 12,
    "display_size": 32,
    "font_xs": 11,
    "nav_badge_height": 20,
    "font_sm": 12,
    "font_md": 13,
    "font_lg": 14,
    "font_xl": 18,
    "arrow_idle": "#5a5a5a",
    "dialog_focus": "rgba(255,255,255,90)",
    "float_shadow": "#60000000",
    "caption_hover": "#12ffffff",
    "caption_press": "#0affffff",
    "tile_shadow": "#33000000",
    "tile_shadow_active": "#99000000",
    "toolbar_height": 40,
    "action_height": 36,
    "badge_height": 22,
    "header_height": 56,
    "check_size": 16,
    "check_edge": "#44ffffff",
    "check_edge_hover": "#73ffffff",
    "material_selected": "#2b2b2b",
    "import_panel": "#232323",
    "scroll_handle": "rgba(255,255,255,40)",
    "scroll_handle_hover": "rgba(255,255,255,82)",
    "menu_border": "rgba(255,255,255,26)",
    "menu_separator": "rgba(255,255,255,18)",
    "home_tile_border": "transparent",
    "home_tile_edge": "rgba(255,255,255,10)",
    "home_tile_warm": "#26221c",
    "home_tile_warm_border": "transparent",
    "home_tile_warm_edge": "rgba(242,179,91,32)",
    "home_tile_active_border": "transparent",
    "home_tile_active_edge": "rgba(255,255,255,30)",
    "home_tile_active_end": "#202020",
    "home_tile_active_warm": "#3b3020",
    "home_tile_active_warm_border": "transparent",
    "home_tile_active_warm_edge": "rgba(242,179,91,85)",
    "home_glyph": "#222222",
    "home_arrow": "#424242",
    "control_sm": 28,
    "control_md": 32,
    "control_lg": 44,
}

_LIGHT_TOKENS = {
    **_DARK_TOKENS,
    "bg_base": "#f1f1f1",
    "bg_home_glow": "#fcfcfc",
    "bg_nav": "#e9e9e9",
    "surface_1": "#fafafa",
    "surface_2": "#eaeaea",
    "surface_3": "#dfdfdf",
    "surface_card": "#f6f6f6",
    "surface_card_hover": "#ececec",
    "recessed": "#e6e6e6",
    "stage_bg": "#dedede",
    "home_tile": "#ffffff",
    "highlight_top": "rgba(0,0,0,24)",
    "highlight_strong": "rgba(0,0,0,41)",
    "control_border_width": 1,
    "button_bg": "#ffffff",
    "button_hover": "#f4f4f4",
    "button_press": "#e9e9e9",
    "button_border": "rgba(0,0,0,28)",
    "button_border_top": "rgba(0,0,0,22)",
    "button_border_bottom": "rgba(0,0,0,46)",
    "primary_border": "rgba(126,71,10,38)",
    "primary_border_top": "rgba(255,255,255,85)",
    "primary_border_bottom": "rgba(126,71,10,66)",
    "disabled_bg": "#ececec",
    "disabled_border": "rgba(0,0,0,18)",
    "disabled_border_top": "rgba(0,0,0,18)",
    "segment_hover_bg": "rgba(0,0,0,12)",
    "segment_active_bg": "#ffffff",
    "segment_active_border": "rgba(0,0,0,26)",
    "segment_active_border_top": "rgba(0,0,0,18)",
    "segment_active_border_bottom": "rgba(0,0,0,42)",
    "nav_hover_bg": "#dfdfdf",
    "nav_active_bg": "#ffffff",
    "nav_active_border": "rgba(0,0,0,22)",
    "input_bg": "#ffffff",
    "input_border": "rgba(0,0,0,34)",
    "panel_border": "rgba(0,0,0,18)",
    "panel_border_top": "rgba(0,0,0,18)",
    "badge_bg": "#efefef",
    "badge_border": "rgba(0,0,0,20)",
    "detail_border_width": 1,
    "text_primary": "#242424",
    "text_secondary": "#515151",
    "text_tertiary": "#626262",
    "accent": "#e5a243",
    "accent_hover": "#eead52",
    "accent_press": "#cf8c2e",
    "accent_text": "#7e470a",
    "accent_outline": "#96580e",
    "on_accent": "#2a1802",
    "accent_subtle": "rgba(173,109,25,31)",
    "accent_selection": "rgba(173,109,25,43)",
    "st_idle": "#545454",
    "st_run": "#005774",
    "st_wait": "#754700",
    "st_err": "#a12630",
    "st_rev": "#503e94",
    "st_ok": "#285e38",
    "error_button": "rgba(161,38,48,18)",
    "error_button_hover": "rgba(161,38,48,34)",
    "arrow_idle": "#626262",
    "dialog_focus": "rgba(20,20,20,140)",
    "float_shadow": "#33000000",
    "caption_hover": "#14000000",
    "caption_press": "#20000000",
    "tile_shadow": "#18000000",
    "tile_shadow_active": "#38000000",
    "check_edge": "#80333333",
    "check_edge_hover": "#b3333333",
    "material_selected": "#dedede",
    "import_panel": "#f8f8f8",
    "scroll_handle": "rgba(0,0,0,49)",
    "scroll_handle_hover": "rgba(0,0,0,88)",
    "menu_border": "rgba(0,0,0,34)",
    "menu_separator": "rgba(0,0,0,24)",
    "home_tile_border": "rgba(0,0,0,22)",
    "home_tile_edge": "rgba(0,0,0,22)",
    "home_tile_warm": "#fff1dc",
    "home_tile_warm_border": "rgba(196,132,42,46)",
    "home_tile_warm_edge": "rgba(196,132,42,46)",
    "home_tile_active_border": "rgba(0,0,0,38)",
    "home_tile_active_edge": "rgba(0,0,0,38)",
    "home_tile_active_end": "#f2f2f2",
    "home_tile_active_warm": "#ffe5bf",
    "home_tile_active_warm_border": "rgba(196,132,42,88)",
    "home_tile_active_warm_edge": "rgba(196,132,42,88)",
    "home_glyph": "#eaeaea",
    "home_arrow": "#626262",
}

TOKENS = _DARK_TOKENS.copy()

STYLE = """
QWidget {{ color: {text_primary}; font-size: {font_md}px; }}
QMainWindow, QDialog, QWidget#root {{ background: {bg_base}; }}
QDialog {{ background: {surface_1}; }}
QLabel {{ background: transparent; }}
QLabel[role="muted"], QLabel[role="caption"] {{ color: {text_secondary}; }}
QLabel[role="caption"] {{ font-size: {font_sm}px; }}
QLabel[role="heading"] {{ font-size: {font_xl}px; font-weight: 600; }}
QLabel[role="display"] {{ font-size: {display_size}px; font-weight: 600; }}
QLabel[role="homeFoot"] {{ color: {text_tertiary}; font-size: {font_xs}px; }}
QLabel[role="error"] {{ color: {st_err}; }}
QLabel[role="dirty"] {{ color: {accent_text}; }}
QLabel[role="badge"] {{
    color: {text_secondary}; background: {badge_bg}; border: {detail_border_width}px solid {badge_border};
    border-radius: 12px; padding: 4px 10px;
}}
QLabel[canvasCaption="true"] {{ color: {canvas_text_secondary}; }}
QFrame#sidebar, QFrame#taskBar {{ background: {bg_nav}; }}
QFrame#panel, QFrame#errorBanner, QFrame#errorToast, QFrame#group, QFrame#importMaterialsPanel {{
    border: {detail_border_width}px solid {panel_border}; border-top: 1px solid {panel_border_top};
}}
QFrame#panel, QFrame#errorBanner {{
    background: {surface_1};
    border-radius: {radius_panel}px;
}}
QFrame#stage, QFrame#emptyCanvas {{ background: {stage_bg}; border-radius: {radius_panel}px; }}
QFrame#group {{
    border: 0; border-top: 1px solid {panel_border_top};
    background: {surface_card};
    border-radius: {radius_group}px;
}}
QPushButton, QToolButton {{
    border: {control_border_width}px solid {button_border};
    border-top-color: {button_border_top}; border-bottom-color: {button_border_bottom};
    border-radius: {radius_control}px;
    background: {button_bg}; min-height: {sm_content}px; padding: 0 12px;
}}
QPushButton:hover, QToolButton:hover {{ background: {button_hover}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {button_press}; }}
QPushButton[role="primary"], QPushButton#emptyImportButton {{
    background: {accent}; color: {on_accent}; font-size: {font_md}px; font-weight: 600;
    border-color: {primary_border}; border-top-color: {primary_border_top};
    border-bottom-color: {primary_border_bottom};
}}
QPushButton[role="primary"]:hover, QPushButton#emptyImportButton:hover {{ background: {accent_hover}; }}
QPushButton[role="primary"]:pressed, QPushButton#emptyImportButton:pressed {{ background: {accent_press}; }}
QDialog#importMaterialsDialog {{ background: transparent; }}
QFrame#importMaterialsPanel {{ background: {import_panel}; border-radius: {radius_panel}px; }}
QPushButton#importClose {{ min-height: 0; padding: 0; background: transparent; border: 0; font-size: {font_xl}px; }}
QPushButton#importClose:hover {{ background: {surface_2}; }}
QLabel#materialStepNumber {{ background: {surface_2}; border-radius: 11px; color: {text_secondary}; font-family: Consolas; }}
QPushButton[role="headerAction"] {{ padding: 0 14px; }}
QPushButton[role="headerAction"][compact="true"] {{ padding: 0 6px; }}
QPushButton[role="headerAction"][historyIcon="true"] {{ padding: 0; }}
QFrame#errorToast {{ background: {surface_1}; border-radius: 10px; }}
QWidget#errorStripe {{ background: {st_err}; }}
QPushButton#emptyImportButton {{
    border-radius: 8px;
    padding: 0 28px;
}}
QPushButton[workspaceAction="true"] {{ min-height: {action_content}px; }}
QPushButton:disabled, QPushButton[role="primary"]:disabled, QPushButton#emptyImportButton:disabled {{
    background: {disabled_bg}; color: {text_secondary}; border-color: {disabled_border};
    border-top: 1px solid {disabled_border_top};
}}
QPushButton#emptyImportButton[keyboardFocus="true"]:focus {{ border: 2px solid {accent_outline}; }}
QPushButton[role="subtle"], QToolButton[role="subtle"] {{
    background: transparent; border-color: transparent;
}}
QPushButton[role="subtle"]:hover, QToolButton[role="subtle"]:hover {{ background: {surface_2}; }}
QToolButton[role="progressStop"] {{
    background: transparent; border: 1px solid transparent; border-radius: {radius_control}px;
    min-height: 0; padding: 0; font-size: 18px; color: {text_secondary};
}}
QToolButton[role="progressStop"]:hover {{ background: {button_hover}; color: {text_primary}; }}
QToolButton[role="progressStop"]:pressed {{ background: {button_press}; }}
QToolButton[role="progressStop"][keyboardFocus="true"]:focus {{ border: 2px solid {accent_outline}; }}
QToolButton[role="nav"] {{
    background: transparent; color: {text_secondary}; border: {control_border_width}px solid transparent;
    text-align: left; padding: 0 12px; font-size: {font_lg}px;
}}
QLabel[role="materialCount"] {{
    background: transparent; color: {text_tertiary}; font-size: {font_sm}px;
    border: 0; padding: 0 2px; font-family: "Cascadia Mono", Consolas, monospace;
}}
QToolButton[role="nav"]:hover {{ background: {nav_hover_bg}; color: {text_primary}; }}
QToolButton[role="nav"]:checked {{
    background: {nav_active_bg}; color: {text_primary}; border-color: {nav_active_border};
}}
QToolButton[role="group"] {{
    background: transparent; border-color: transparent; text-align: left;
    min-height: 20px; padding: 0;
}}
QToolButton[role="group"]:hover {{ background: {surface_card_hover}; }}
QLabel[role="groupTitle"] {{ font-size: {font_lg}px; font-weight: 600; }}
QLabel[role="groupHint"] {{ color: {text_tertiary}; font-size: {font_xs}px; }}
QLabel[role="groupArrow"] {{ color: {text_secondary}; font-size: {font_lg}px; }}
QLineEdit {{
    min-height: {sm_content}px; padding: 0 9px;
    border-radius: {radius_control}px; border: {control_border_width}px solid {input_border};
    background: {input_bg}; selection-background-color: {accent}; selection-color: {on_accent};
}}
QPushButton[keyboardFocus="true"]:focus, QToolButton[keyboardFocus="true"]:focus,
QLineEdit[keyboardFocus="true"]:focus {{ border: 2px solid {accent_outline}; }}
QToolButton[role="nav"][keyboardFocus="true"]:focus {{ border: 2px solid {accent_outline}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: {scroll_handle}; min-height: 20px; border-radius: 4px; }}
QScrollBar::handle:vertical:hover {{ background: {scroll_handle_hover}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QFrame#homeTileSurface {{
    background: {home_tile}; border: {control_border_width}px solid {home_tile_border};
    border-top-color: {home_tile_edge}; border-radius: {radius_panel}px;
}}
QFrame#homeTileSurface[primary="true"] {{
    background: qradialgradient(cx:0.12, cy:0.16, fx:0.12, fy:0.16, radius:0.58,
                                stop:0 {home_tile_warm}, stop:1 {home_tile});
    border-color: {home_tile_warm_border}; border-top-color: {home_tile_warm_edge};
}}
QFrame#homeTileSurface[active="true"] {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {surface_2}, stop:1 {home_tile_active_end});
    border-color: {home_tile_active_border}; border-top-color: {home_tile_active_edge};
}}
QFrame#homeTileSurface[primary="true"][active="true"] {{
    background: qradialgradient(cx:0.12, cy:0.16, fx:0.12, fy:0.16, radius:0.64,
                                stop:0 {home_tile_active_warm}, stop:1 {home_tile_active_end});
    border-color: {home_tile_active_warm_border}; border-top-color: {home_tile_active_warm_edge};
}}
QFrame#homeTileSurface[focused="true"] {{ border: 2px solid {accent_outline}; }}
QLabel[role="homeGlyph"] {{ background: {home_glyph}; border-radius: 8px; }}
QLabel[role="homeGlyph"][primary="true"] {{ background: {accent}; }}
QLabel[role="homeArrow"] {{ color: {home_arrow}; font-size: {font_lg}px; }}
QLabel[role="homeArrow"][active="true"] {{ color: {text_primary}; }}
QLabel[role="homeArrow"][primary="true"][active="true"] {{ color: {accent_text}; }}
QLabel[role="tileTitle"] {{ font-size: {font_lg}px; font-weight: 600; }}
QPushButton[role="materialFilter"] {{
    background: transparent; color: {text_secondary}; padding: 0 8px;
    min-height: 26px; border-color: transparent;
}}
QPushButton[role="materialFilter"]:hover {{
    background: {surface_2}; color: {text_primary};
}}
QPushButton[role="materialFilter"]:checked {{
    background: {segment_active_bg}; color: {text_primary}; border-color: {segment_active_border};
}}
QPushButton[role="materialFilter"][keyboardFocus="true"]:focus {{ border: 2px solid {accent_outline}; }}
QComboBoxPrivateContainer {{ background: transparent; border: 0; }}
QMenu, QComboBox QAbstractItemView {{
    font-family: "Microsoft YaHei UI", "Segoe UI Variable Text", "Segoe UI";
    font-size: {font_md}px; font-weight: normal;
    background: {surface_1}; border: 1px solid {menu_border}; padding: 4px; border-radius: 8px;
}}
QComboBox QAbstractItemView {{
    outline: none; selection-background-color: {accent_selection}; selection-color: {accent_text};
}}
QComboBox QAbstractItemView::item {{
    border: 0; outline: none;
    min-height: 30px; padding: 4px 10px; border-radius: 5px; color: {text_primary};
}}
QMenu::item {{
    min-height: 28px; padding: 4px 14px; border-radius: 5px; color: {text_primary};
}}
QComboBox QAbstractItemView::item:hover, QComboBox QAbstractItemView::item:selected,
QMenu::item:selected {{
    background: {accent_selection}; color: {accent_text};
}}
QComboBox QAbstractItemView::item:disabled, QMenu::item:disabled {{
    color: {text_tertiary}; background: transparent;
}}
QMenu::separator {{
    height: 1px; background: {menu_separator}; margin: 4px 8px;
}}
QComboBox[currentStep="true"] {{ border: 2px solid {accent_outline}; }}
QComboBox[keyboardFocus="true"]:focus, QTableView#materialsTable[keyboardFocus="true"]:focus {{
    border: 2px solid {accent_outline};
}}
QComboBox {{
    combobox-popup: 0;
    min-height: {sm_content}px; padding: 0 8px; border-radius: {radius_control}px;
    border: {control_border_width}px solid {input_border}; background: {input_bg};
}}
QComboBox:disabled {{ color: {text_tertiary}; }}
QComboBox::drop-down {{ border: 0; width: 22px; }}
QTableView#materialsTable {{
    background: {surface_1}; alternate-background-color: {surface_2};
    border: {control_border_width}px solid {panel_border}; border-radius: {radius_panel}px;
    selection-background-color: {surface_3}; selection-color: {text_primary};
}}
QTableView#materialsTable {{ background: {bg_base}; }}
QTableView#materialsTable::item:alternate {{ background: {surface_2}; }}
QTableView#materialsTable::item:selected {{ background: {material_selected}; }}
QTableView#materialsTable::item {{ background: {surface_1}; padding: 0 5px; }}
QTableView#materialsTable QHeaderView {{ background: {surface_2}; }}
QTableView#materialsTable QHeaderView::section {{
    background: {surface_2}; color: {text_secondary}; border: 0;
    border-bottom: 1px solid {panel_border}; padding: 6px;
}}
QFrame#materialsDropOverlay {{
    background: {accent_subtle}; border: 2px dashed {accent_outline}; border-radius: {radius_panel}px;
}}
QLabel#materialsDropCaption {{
    background: {surface_1}; color: {text_primary}; border: 1px solid {accent_outline};
    border-radius: {radius_control}px; padding: 8px 14px; font-weight: 600;
}}
QLabel#materialPreview {{
    background: {canvas}; color: {canvas_text_secondary}; border-radius: {radius_group}px;
}}
QFrame#panoramaMode, QFrame#meteorViewModes, QFrame#materialPurposeBar {{
    background: {recessed}; border-radius: {radius_control}px;
}}
QPushButton[role="themeChoice"] {{
    background: transparent; color: {text_secondary}; border: 1px solid transparent;
    min-height: 28px; padding: 0 10px;
}}
QPushButton[role="themeChoice"]:hover {{ background: {surface_card_hover}; color: {text_primary}; }}
QPushButton[role="themeChoice"]:checked {{
    background: {accent_subtle}; border-color: {accent_outline}; color: {accent_text}; font-weight: 600;
}}
QFrame#panoramaMode[currentStep="true"] {{ border: 2px solid {accent_outline}; }}
QPushButton[role="panoramaMode"], QPushButton[role="materialPurpose"] {{
    background: transparent; color: {text_secondary}; padding: 0 6px;
    border: {control_border_width}px solid transparent;
}}
QPushButton[role="materialPurpose"] {{ padding: 0 16px; }}
QPushButton[role="panoramaMode"]:hover, QPushButton[role="materialPurpose"]:hover {{
    background: {segment_hover_bg}; color: {text_primary};
}}
QPushButton[role="panoramaMode"]:checked, QPushButton[role="materialPurpose"]:checked {{
    background: {segment_active_bg}; color: {text_primary}; border-color: {segment_active_border};
    border-top-color: {segment_active_border_top}; border-bottom-color: {segment_active_border_bottom};
}}
QPushButton[role="materialPurpose"]:checked {{ font-weight: 600; }}
QFrame#motionSegmentSurface {{
    background: {segment_active_bg}; border: {control_border_width}px solid {segment_active_border};
    border-top-color: {segment_active_border_top}; border-bottom-color: {segment_active_border_bottom};
    border-radius: {radius_control}px;
}}
QFrame#motionSegmentSurface[themeChoice="true"] {{
    background: {accent_subtle}; border: 1px solid {accent_outline};
}}
QPushButton[motionSliding="true"]:checked {{
    background: transparent; border-color: transparent;
}}
QPushButton[role="panoramaMode"]:disabled {{ color: {text_tertiary}; }}
QPushButton[role="step"] {{
    background: transparent; padding: 0; border-color: transparent; color: {text_tertiary};
}}
QLabel[role="activeStep"] {{ color: {text_primary}; font-weight: 600; }}
QLabel[role="activeStepNumber"], QLabel[role="doneStepNumber"], QLabel[role="stepNumber"] {{
    background: {surface_2}; border-radius: 11px; font-size: {font_xs}px;
    color: {text_tertiary}; font-family: "Cascadia Mono", Consolas;
}}
QLabel[role="activeStepNumber"] {{ background: {accent}; color: {on_accent}; }}
QLabel[role="doneStepNumber"] {{ border: 1px solid {st_ok}; color: {st_ok}; }}
QFrame#stepConnector {{ border-top: 1px dashed {text_tertiary}; }}
QFrame#stepConnector[complete="true"] {{ border-top: 1px solid {st_ok}; }}
QGraphicsView#panoramaImage, QGraphicsView#meteorImage {{ background: {canvas}; border: 0; }}
QFrame#panoramaStageTop, QFrame#panoramaStageBottom {{
    background: {bg_nav}; border: 0; border-radius: {radius_control}px;
}}
QPushButton[role="canvasTool"] {{
    background: transparent; border: 1px solid transparent; padding: 0 8px;
    min-height: 24px; color: {text_secondary};
}}
QPushButton[role="canvasTool"]:hover, QPushButton[role="canvasTool"]:checked {{
    background: {surface_2}; color: {text_primary};
}}
QPushButton[role="canvasTool"]:disabled {{ color: {text_tertiary}; }}
QPushButton[role="canvasTool"][keyboardFocus="true"]:focus {{ border: 2px solid {accent_outline}; }}
QPushButton[role="step"]:enabled {{ color: {text_primary}; }}
QPushButton[role="step"]:enabled:hover {{ background: {surface_2}; }}
QDoubleSpinBox[role="panoramaValue"] {{
    font-family: "Cascadia Mono", Consolas; background: {input_bg};
    border-radius: {radius_control}px; border: {control_border_width}px solid {input_border}; padding: 2px 6px;
}}
QDoubleSpinBox[role="panoramaValue"][keyboardFocus="true"]:focus {{
    border: 2px solid {accent_outline}; padding: 0 4px;
}}
QSlider[role="panoramaParameter"][keyboardFocus="true"]:focus {{
    border: 2px solid {accent_outline}; border-radius: {radius_control}px;
}}
QSlider[role="panoramaParameter"]::groove:horizontal {{
    background: {recessed}; height: 5px; border-radius: 2px;
}}
QSlider[role="panoramaParameter"]::sub-page:horizontal,
QSlider[role="panoramaParameter"]::add-page:horizontal {{ background: transparent; }}
QSlider[role="panoramaParameter"]::handle:horizontal {{
    background: {accent}; border: 1px solid {accent_outline};
    width: 11px; margin: -4px 0; border-radius: 6px;
}}
QGraphicsView#meteorImage[keyboardFocus="true"]:focus,
QTreeWidget#meteorTree[keyboardFocus="true"]:focus,
QTreeWidget#recoveryTree[keyboardFocus="true"]:focus,
QSpinBox#meteorValue[keyboardFocus="true"]:focus {{ border: 2px solid {accent_outline}; }}
QTreeWidget#meteorTree, QTreeWidget#recoveryTree {{
    border: {control_border_width}px solid {panel_border}; border-radius: {radius_control}px;
    background: {surface_1}; selection-background-color: {surface_3};
    selection-color: {text_primary};
}}
QTreeWidget#meteorTree::item, QTreeWidget#recoveryTree::item {{ min-height: 27px; padding: 0 3px; }}
QTreeWidget#meteorTree::item:hover, QTreeWidget#recoveryTree::item:hover {{ background: {surface_2}; }}
QSpinBox#meteorValue {{
    font-family: "Cascadia Mono", Consolas; background: {input_bg};
    border: {control_border_width}px solid {input_border}; border-radius: {radius_control}px;
    padding: 2px; min-height: 22px;
}}
QLabel[role="meteorBadge"], QLabel[role="exportBadge"], QLabel[role="taskBadge"] {{
    color: {st_idle}; background: {badge_bg}; border: {detail_border_width}px solid {badge_border};
    border-radius: 10px; padding: 3px 6px;
}}
QLabel[role="meteorBadge"][tone="st_rev"] {{ color: {st_rev}; }}
QLabel[role="meteorBadge"][tone="st_err"] {{ color: {st_err}; }}
QLabel[role="meteorBadge"][tone="st_ok"] {{ color: {st_ok}; }}
QPushButton[role="exportLink"] {{
    background: transparent; border-color: transparent; color: {st_run};
    font-size: {font_sm}px; min-height: 22px; padding: 0 4px;
}}
QPushButton[role="exportLink"]:hover {{ background: {surface_2}; }}
QPushButton[role="exportLink"]:disabled {{ color: {text_tertiary}; }}
QLabel[role="exportBadge"][tone="st_run"] {{ color: {st_run}; }}
QLabel[role="exportBadge"][tone="st_wait"] {{ color: {st_wait}; }}
QLabel[role="exportBadge"][tone="st_err"] {{ color: {st_err}; }}
QLabel[role="exportBadge"][tone="st_ok"] {{ color: {st_ok}; }}

QDoubleSpinBox[role="numeric"] {{ color: {text_primary}; }}
QSpinBox[role="numeric"], QDoubleSpinBox[role="numeric"], QLabel[role="numeric"] {{
    font-family: "Cascadia Mono", Consolas;
}}
QScrollBar:horizontal {{ background: transparent; height: 8px; }}
QScrollBar::handle:horizontal {{ background: {scroll_handle}; min-width: 20px; border-radius: 4px; }}
QScrollBar::handle:horizontal:hover {{ background: {scroll_handle_hover}; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: transparent; }}
QTableWidget#taskHistory {{
    background: {surface_1}; border: {control_border_width}px solid {panel_border};
    border-radius: {radius_panel}px;
}}
QTableWidget#taskHistory QHeaderView, QTreeWidget#recoveryTree QHeaderView {{ background: {surface_1}; }}
QTableWidget#taskHistory QHeaderView::section, QTreeWidget#recoveryTree QHeaderView::section {{
    border: 0; background: {surface_2}; color: {text_secondary}; padding: 7px 6px;
}}
QTableWidget#taskHistory, QFrame#historyPanel {{ background: {bg_base}; }}
QTableWidget#taskHistory::item {{ background: {surface_1}; padding-left: 6px; }}
QTableWidget#taskHistory[keyboardFocus="true"]:focus {{ border: 2px solid {accent_outline}; }}
QLabel[role="taskBadge"] {{ border-radius: 9px; }}
QLabel[role="taskBadge"][tone="st_run"] {{ color: {st_run}; }}
QLabel[role="taskBadge"][tone="st_wait"] {{ color: {st_wait}; }}
QLabel[role="taskBadge"][tone="st_err"] {{ color: {st_err}; }}
QLabel[role="taskBadge"][tone="st_ok"] {{ color: {st_ok}; }}
QLabel[role="taskBadge"][tone="st_rev"] {{ color: {st_rev}; }}
QPushButton[role="taskAction"] {{ min-height: 24px; padding: 0 7px; }}
QPushButton[role="taskLink"] {{
    background: transparent; border-color: transparent; color: {st_run};
    font-size: {font_sm}px; min-height: 22px; padding: 0 5px;
}}
QPushButton[role="taskLink"]:hover {{ background: {surface_2}; }}
QPushButton[role="taskStop"] {{
    background: {error_button}; color: {st_err};
    border-color: transparent; min-height: 22px; padding: 0 8px;
}}
QPushButton[role="taskStop"]:enabled:hover {{ background: {error_button_hover}; }}
QPushButton[role="taskStop"]:disabled {{ color: {text_secondary}; background: {surface_2}; }}
QPushButton[headerSecondary="true"] {{ background: transparent; color: {text_secondary}; border-color: transparent; }}
QPushButton[headerSecondary="true"]:enabled:hover {{ background: {surface_2}; color: {text_primary}; }}
QPushButton[headerSecondary="true"]:disabled {{ color: {text_tertiary}; }}
QPushButton[headerSecondary="true"][keyboardFocus="true"]:focus {{ border: 2px solid {accent_outline}; }}
QPushButton[role="materialRemove"] {{ margin: 7px 3px; padding: 0 3px; min-height: 0; background: transparent; border-color: transparent; color: {text_secondary}; }}
QPushButton[role="materialRemove"]:hover {{ background: {surface_3}; }}
QPushButton[role="materialRemove"][keyboardFocus="true"]:focus {{ border: 2px solid {accent_outline}; }}
QPushButton[role="headerAction"] {{ min-height: {medium_content}px; max-height: {medium_content}px; }}
QToolButton[role="nav"] {{ min-height: {nav_content}px; max-height: {nav_content}px; }}
QComboBox[panoramaChoice="true"] {{ padding-right: 24px; }}
QComboBox[panoramaChoice="true"]::down-arrow {{ width: 0; height: 0; }}
QDialog#importMaterialsDialog QFrame#homeTileSurface[focused="true"] {{ border-color: {dialog_focus}; }}
QDialog#importMaterialsDialog QLabel[role="homeArrow"] {{ color: {arrow_idle}; }}
QDialog#importMaterialsDialog QLabel[role="homeArrow"][active="true"] {{ color: {text_primary}; }}
QFrame#meteorViewModes QPushButton {{ padding: 0 16px; }}
QListWidget#haStrip {{ background: {surface_1}; border: 0; border-radius: {radius_group}px; padding: 0; }}
QFrame#meteorZoomBar {{
    background: {surface_1}; border: {control_border_width}px solid {panel_border}; border-radius: 8px;
}}
QLabel[uncheckedRange="true"] {{ color: {text_tertiary}; }}
QToolTip {{
    background: {surface_1}; color: {text_primary}; border: 1px solid {menu_border};
    border-radius: 6px; padding: 6px 8px;
}}
QCheckBox {{ border: 2px solid transparent; border-radius: {radius_control}px; }}
QPlainTextEdit {{
    background: {input_bg}; border: {control_border_width}px solid {input_border}; border-radius: {radius_control}px;
}}
QCheckBox[keyboardFocus="true"]:focus, QPlainTextEdit[keyboardFocus="true"]:focus,
QPushButton[role="materialPurpose"][keyboardFocus="true"]:focus,
QPushButton[role="panoramaMode"][keyboardFocus="true"]:focus {{ border: 2px solid {accent_outline}; }}
"""


def apply_theme(app, mode="dark"):
    """Apply the selected palette and stylesheet to the QApplication."""
    from .control_motion import ControlMotionInstaller
    from .focus import KeyboardFocusFilter, KeyboardFocusStyle
    from .item_hover import install_item_hover

    mode = "light" if mode == "light" else "dark"
    TOKENS.update(_LIGHT_TOKENS if mode == "light" else _DARK_TOKENS)
    app.setProperty("meteorcraftTheme", mode)

    if not hasattr(app, "_meteorcraft_focus_filter"):
        app.setStyle(KeyboardFocusStyle())
        app._meteorcraft_focus_filter = KeyboardFocusFilter(app)
        app.installEventFilter(app._meteorcraft_focus_filter)
        app._meteorcraft_motion_filter = ControlMotionInstaller(app)
        app.installEventFilter(app._meteorcraft_motion_filter)
        install_item_hover(app)
        families = QFontDatabase.families()
        for family in ("Microsoft YaHei UI", "Segoe UI Variable Text", "Segoe UI"):
            if family in families:
                app.setFont(QFont(family))
                break

    palette = app.palette()
    for role, token in (
        (QPalette.ColorRole.Window, "bg_base"),
        (QPalette.ColorRole.Base, "input_bg"),
        (QPalette.ColorRole.AlternateBase, "surface_2"),
        (QPalette.ColorRole.Button, "button_bg"),
        (QPalette.ColorRole.WindowText, "text_primary"),
        (QPalette.ColorRole.Text, "text_primary"),
        (QPalette.ColorRole.ButtonText, "text_primary"),
        (QPalette.ColorRole.Highlight, "accent"),
        (QPalette.ColorRole.HighlightedText, "on_accent"),
        (QPalette.ColorRole.ToolTipBase, "surface_1"),
        (QPalette.ColorRole.ToolTipText, "text_primary"),
        (QPalette.ColorRole.PlaceholderText, "text_tertiary"),
        (QPalette.ColorRole.Link, "st_run"),
        (QPalette.ColorRole.LinkVisited, "st_rev"),
    ):
        palette.setColor(role, QColor(TOKENS[token]))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(TOKENS["text_tertiary"]))
    app.setPalette(palette)
    app.setStyleSheet(STYLE.format(
        purpose_content=TOKENS["toolbar_height"] - 8, nav_content=TOKENS["toolbar_height"] - 4,
        medium_content=TOKENS["control_md"] - 4,
        sm_content=TOKENS["control_sm"] - 4,
        action_content=TOKENS["action_height"] - 2 * TOKENS["control_border_width"], **TOKENS,
    ))
