# Layout of the Flux disk image (used by dmgbuild).
import os

app = os.path.abspath("Flux.app")
files = [app]
symlinks = {"Applications": "/Applications"}
icon = os.path.abspath("Resources/AppIcon.icns")
background = os.path.abspath("packaging/background.png")
format = "UDZO"
window_rect = ((240, 180), (640, 448))
default_view = "icon-view"
show_status_bar = False
show_toolbar = False
show_pathbar = False
show_sidebar = False
icon_size = 112
text_size = 13
icon_locations = {"Flux.app": (160, 190), "Applications": (480, 190)}
