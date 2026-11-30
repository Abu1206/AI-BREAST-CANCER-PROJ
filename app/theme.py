APP_QSS = r"""
* { font-family: 'Segoe UI'; }
QWidget { color: #dce5ec; background: #0d141b; font-size: 13px; }
QMainWindow { background: #0d141b; }
QFrame#Sidebar { background: #101922; border-right: 1px solid #1d2b36; }
QLabel#BrandMark { color: #f2f6f8; font-size: 19px; font-weight: 700; }
QLabel#BrandSub { color: #758793; font-size: 10px; letter-spacing: 2px; }
QPushButton#NavButton { text-align: left; padding: 12px 14px; color: #91a2ae; border: 0; border-radius: 8px; background: transparent; font-weight: 600; }
QPushButton#NavButton:hover { color: #eaf3f7; background: #17232d; }
QPushButton#NavButton[active="true"] { color: #effdfa; background: #16342f; border-left: 3px solid #45d2ad; }
QLabel#Eyebrow { color: #62d7b7; font-size: 10px; font-weight: 700; letter-spacing: 2px; }
QLabel#PageTitle { color: #f3f6f8; font-size: 28px; font-weight: 700; }
QLabel#PageSubtitle { color: #8798a4; font-size: 13px; }
QFrame[card="true"] { background: #121c25; border: 1px solid #21313d; border-radius: 13px; }
QLabel#CardTitle { color: #dce5eb; font-size: 14px; font-weight: 650; }
QLabel#Muted { color: #81919c; }
QLabel#MetricValue { color: #eef5f7; font-size: 28px; font-weight: 700; }
QLabel#MetricCaption { color: #82939d; font-size: 11px; }
QPushButton#Primary { color: #06261f; background: #54d6b4; border: 0; border-radius: 8px; padding: 11px 18px; font-weight: 700; }
QPushButton#Primary:hover { background: #71e4c4; }
QPushButton#Secondary { color: #c5d2d9; background: #17232d; border: 1px solid #2a3b47; border-radius: 8px; padding: 10px 16px; font-weight: 600; }
QPushButton#Secondary:hover { background: #1c2d38; border-color: #3c5966; }
QPushButton:disabled { color: #66747c; background: #19232b; }
QLabel#StatusPill { color: #d9bd7d; background: #332d1e; border: 1px solid #514526; border-radius: 10px; padding: 5px 9px; font-size: 11px; font-weight: 600; }
QLabel#GoodPill { color: #67d8b6; background: #17332e; border: 1px solid #25534a; border-radius: 10px; padding: 5px 9px; font-size: 11px; font-weight: 600; }
QLabel#DropZone { color: #9fb0ba; background: #101a22; border: 1px dashed #3c5662; border-radius: 12px; padding: 24px; }
QScrollArea { border: 0; background: transparent; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 4px 0; }
QScrollBar::handle:vertical { background: #344650; border-radius: 4px; min-height: 26px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QProgressBar { background: #1d2b35; border: 0; border-radius: 4px; height: 8px; text-align: center; }
QProgressBar::chunk { background: #53d5b3; border-radius: 4px; }
"""
