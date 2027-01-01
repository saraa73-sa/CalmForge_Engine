from dataclasses import dataclass

@dataclass(frozen=True)
class Palette:
    PINE_GREEN: str = "#3A5344"      # الأخضر الصنوبري
    WARM_CLAY: str = "#C88267"       # الطيني الدافئ
    SOFT_CREAM: str = "#F6F2EA"      # الكريمي الناعم
    MUTED_CREAM: str = "#E5DEC9"     # الكريمي المطفأ
    DARK_PINE_SCALE: float = 0.48  # نص الخلفيات الفاتحة
    NIGHT_PINE_SCALE: float = 0.22 # مشتق ليلي داكن جداً

@dataclass(frozen=True)
class Specs:
    WIDTH_LONG: int = 1920
    HEIGHT_LONG: int = 1080
    WIDTH_SHORT: int = 1080
    HEIGHT_SHORT: int = 1920
    FPS: int = 30
    
    CHAPTER_SEC: int = 45 * 60       # 45 دقيقة
    CORE_SEC: int = 3 * 3600         # 3 ساعات
    CROSSFADE_SEC: int = 15          # 15 ثانية ذوبان بين الفصول
    DAWN_BRIDGE_SEC: int = 120       # دقيقتان جسر الفجر
    SLEEP_SEC: int = 8 * 3600        # 8 ساعات لنسخة النوم
    SLEEP_MAX_BRIGHTNESS: float = 0.15
