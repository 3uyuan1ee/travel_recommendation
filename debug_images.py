# debug_images.py
import image_fetch as IF

IF.clear_cache()   # start with a clean slate
IF.init_cache()

test_cases = [
    ("Eiffel Tower",                  "Paris",   "France"),
    ("Great Wall of China (Badaling)","Beijing", "China"),
    ("Taj Mahal",                     "Agra",    "India"),
    ("Sydney Opera House",            "Sydney",  "Australia"),
    ("Colosseum",                     "Rome",    "Italy"),
    ("Machu Picchu",                  "Cusco",   "Peru"),
]

for loc, city, country in test_cases:
    print(f"\n── {loc} ──")
    info = IF.fetch_location_info(loc, city, country, force=True)
    print(f"  source : {info.get('source') or '(none)'}")
    print(f"  image  : {info.get('image')}")